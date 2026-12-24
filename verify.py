"""检查平台、裁判和预测器。运行 python verify.py 不会写入比赛记录。"""
import hashlib
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np


ROOT = Path(__file__).resolve().parent
FIXED = {'run.py', 'wind.py', 'arena.py', 'experiments.py', 'check_submit.py', 'verify.py',
         'estimator.py', 'config/map.json', 'config/official.npz', 'weights/teacher.npz'}


def verify_platform():
    """与教师端核对同一组原始文件。仅检查固定部分，学生设计和训练文件不受限制。"""
    try:
        files = json.loads((ROOT/'platform.json').read_text(encoding='utf-8-sig'))
        if not isinstance(files, dict) or set(files) != FIXED:
            raise ValueError
    except (OSError, ValueError):
        raise SystemExit('缺少或损坏 platform.json，请从第 15 版发放包恢复该文件。')
    changed = []
    for name, expected in files.items():
        try:
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected:
                continue
        except OSError:
            pass
        changed.append(name)
    if changed:
        raise SystemExit('固定文件缺失或已改变（包括换行格式）　' + '、'.join(changed)
                         + '。从原发放包恢复所列文件，保留自己的代码。若运行时用过改动版，请重跑相应实验。')
    print(f'通过  {len(files)} 个固定文件与第 15 版发放包一致')


if __name__ == '__main__':
    verify_platform()

DT = .004  # 裁判试验采用的预期物理步长


def require(ok, context):
    if not ok:
        raise RuntimeError(f'核验失败 / {context}')


def event(result, expected, gate, when):
    require(result is not None and result[0] == expected and result[2] == gate,
            f'G{gate+1} 期望 {expected}，实际 {result}')
    require(abs(result[1]-when) < 1e-8, f'G{gate+1} 计时 {result[1]} 应为 {when}')


def coordinates(g):
    # 直接由公开地图的偏航和仰角推算，独立核对裁判内部的坐标系。
    yaw, pitch = np.deg2rad(g[3:5])
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    n = np.array([cy*cp, sy*cp, sp])
    h = np.array([-sy, cy, 0.])
    v = np.array([-cy*sp, -sy*sp, cp])
    return g[:3], n, h, v


def geometry(course, judge):
    square = len(course) == 16
    for i,g in enumerate(course):
        c,n,h,v = coordinates(g)
        t = 1.0+i
        a,b = c-.01*n, c+.03*n
        event(judge.step(a,b,i,t), 'pass', i, t+DT/4)
        event(judge.step(b,a,i,t), 'wrong_way', i, t+3*DT/4)
        event(judge.step(a,b,(i+1)%len(course),t), 'out_of_order', i, t+DT/4)
        event(judge.step(a,b,i,t,True), 'collision', i, t+DT)
        require(judge.step(b,b+.1*n,i,t) is None, f'G{i+1} 同侧移动不应再次判为过门')
        # 扣除机体的碰撞半径 0.19 m。先单独检验裁判的平面内几何，接触另行实测。
        good = [.80*h+.70*v, -.80*h-.70*v] if square else [.70*h, .70*v, .49*(h+v)]
        bad = [.82*h,.72*v,-.82*h,-.72*v] if square else [.72*h,-.72*v,.51*(h+v)]
        for d in good:
            event(judge.step(a+d,b+d,i,t), 'pass', i, t+DT/4)
        for d in bad:
            require(judge.step(a+d,b+d,i,t) is None, f'G{i+1} 门外或净空不足')
    c,n,_,_ = coordinates(course[0])
    a,b = c-.01*n,c+.03*n
    event(judge.step(a,a,0,90-DT), 'timeout', 0, 90.)
    event(judge.step(a,b,0,90-DT/4), 'pass', 0, 90.)
    event(judge.step(a,b,0,90-DT/8), 'timeout', 0, 90.)
    # 同一条直线先穿 G1 再穿 G2，即使目标设为 G2 也应先报告 G1。
    end = course[1,:3] + n
    start = c-n
    event(judge.step(start,end,1,0), 'out_of_order', 0, DT/((end-start)@n))
    print(f'通过  {len(course)} 门顺序、方向、有效净空、越界、碰撞优先级、超时与插值计时')


def contacts(course, judge, m, data):
    body_id = m.geom('body_contact').id
    require(abs(m.geom_size[body_id,0]-.19)<1e-9, '机体碰撞球半径')
    def touch(name, xyz, gate):
        mj.mj_resetData(m,data)
        data.qpos[:3] = xyz
        mj.mj_forward(m,data)
        geom = m.geom(name).id
        hit = any({int(ct.geom1),int(ct.geom2)} == {body_id,geom} for ct in data.contact)
        require(hit, f'{name} 缺少真实接触')
        event(judge.step(xyz,xyz,gate,0.,data.ncon), 'collision', gate, DT)
    touch('floor',np.array([0.,0.,.16]),0)
    edges = 4 if len(course)==16 else 48
    for i,g in enumerate(course):
        c,n,_,_ = coordinates(g)
        data.qpos[:3] = c
        mj.mj_forward(m,data)
        require(data.ncon==0,f'G{i+1} 门心净空')
        for k in range(edges):
            name=f'gate_{i+1}_{k}'
            pos = data.geom_xpos[m.geom(name).id].copy()
            touch(name,pos+.14*n,i)
    print(f'通过  MuJoCo 地面接触与全部 {edges*len(course)} 个门框碰撞几何体逐一接触')


def flights(course,judge,m,data,direction):
    # 每次从离门心 0.127 m 的独立初态出发，仅补偿重力，匀速穿过指定门心。
    # 这里是裁判试验，无学生规划器参与，不构成完整赛道成绩。
    speed = 3.5
    expected = 'pass' if direction>0 else 'wrong_way'
    for i,g in enumerate(course):
        c,n,_,_=coordinates(g)
        mj.mj_resetData(m,data)
        data.qpos[:3]=c-direction*.127*n
        data.qvel[:3]=direction*speed*n
        mj.mj_forward(m,data)
        data.xfrc_applied[1,:3] = -m.body_mass[1]*m.opt.gravity
        result=None
        for _ in range(24):
            p, t = data.qpos[:3].copy(),float(data.time)
            mj.mj_step(m,data)
            result=judge.step(p,data.qpos[:3],i,t,data.ncon)
            if result:
                break
        event(result,expected,i,.127/speed)
    print(f'通过  逐门独立试飞 {expected} × {len(course)}，预期过门时刻 {.127/speed:.9f} s')


def summaries():
    from run import statistics
    rows=[dict(name=n,status='finish',time_s=t) for n,t in zip(('T1','T2','R01','R02'),(41.,36.,50.,45.))]
    a=statistics('P2',rows)
    require(a['standard_successes']==2 and a['best_s']==36. and a['second_s']==41.,'用时记录')
    require(a['successes']==2,'完赛记录')
    require(a['pairs']==1,'配对记录')
    print('通过  批次记录统计')

def wind_and_sensing():
    from wind import Scenario, drag, DRAG
    from estimator import DisturbanceNet, FilteredResidual, HISTORY
    v = np.array([4., 0., 0.])
    for w, factor in [(0., -16.), (2., -4.), (-2., -36.), (4., 0.), (6., 4.)]:
        require(np.allclose(drag([w,0.,0.], v), [factor*DRAG,0.,0.]), '相对气流方向')
    a = Scenario(173, 'trial', 12.)
    b = Scenario(173, 'calm', 12.)
    c = Scenario(173, 'trial', 12.)
    fast = Scenario(173, 'fast', 12.)
    require(np.allclose(fast.wind, Scenario(173, 'trial', 24.).wind[::2]), '快变风场时钟')
    require(np.array_equal(a.wind, c.wind) and not np.any(b.wind), '风场复现')
    for name in ('initial','position_noise','acc_noise'):
        for other in (b, fast):
            require(np.array_equal(getattr(a, name), getattr(other, name), equal_nan=True), name+' 复现')
    require(np.isnan(a.position_noise[1::2]).all() and np.isnan(a.acc_noise[0]).all(), '采样时序')
    for case, cap in [('A', 7.6), ('B', 12.5), ('C', 11.), ('trial', 8.8), ('fast', 8.8)]:
        v = Scenario(173, case, 12.).wind
        require(np.max(np.linalg.norm(v, axis=1)) <= cap+1e-10, case+' 风速上限')
    model = DisturbanceNet(ROOT/'weights/teacher.npz')
    baseline = FilteredResidual()
    require(model.width == 8 and model.horizon == 5 and HISTORY == 15, '教师基准网络参数')
    zero = np.zeros(3)
    for i in range(20):
        args = (zero, None, None) if not i else (None, a.acc_noise[i], zero)
        filt = baseline.predict(*args)
        pred = model.predict(*args)
        require(np.isfinite(pred).all() and np.allclose(pred, filt + model.correction), '预测输出')
        require(model.active == (i > HISTORY), '历史窗口')
        if i <= HISTORY:
            require(np.allclose(pred, filt), '窗口填充')
    print('通过  相对气流、风场与量测复现、滤波和网络预测时序')
    if (ROOT/'training/metrics.json').exists() or any((ROOT/'weights').glob('student*.npz')):
        from run import trained_models
        info = trained_models()
        print(f"通过  {len(info['models'])} 个自训网络，当前参赛隐藏层配置 {info['selected_width']}")


def main():
    from arena import DT as actual_dt, Judge, model_xml
    path=Path(__file__).resolve().parent/'config'/'map.json'
    course=np.asarray(json.loads(path.read_text(encoding='utf-8-sig')),dtype=float)
    require(course.shape == (16,5) and np.isfinite(course).all(),'地图维度与数值')
    with np.load(ROOT/'config/official.npz', allow_pickle=False) as cfg:
        require(cfg['maps'].shape == (13,16,5) and cfg['seeds'].shape == (13,), '正式配置')
    judge=Judge(course)
    m=mj.MjModel.from_xml_string(model_xml(course))
    require(abs(m.opt.timestep-DT)<1e-12 and abs(DT-actual_dt)<1e-12,'物理步长 4 ms')
    data=mj.MjData(m)
    geometry(course,judge)
    contacts(course,judge,m,data)
    flights(course,judge,m,data,1)
    flights(course,judge,m,data,-1)
    summaries()
    wind_and_sensing()
    print('平台自检完成。完成训练、对照和正式赛后，运行 python check_submit.py。')


if __name__ == '__main__':
    try:
        main()
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise SystemExit('自检未通过。'+str(exc))
