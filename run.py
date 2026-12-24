"""预测补偿竞速。python run.py practice 或 python run.py official。"""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import mujoco as mj

from arena import ROOT, DT, TS, START, Judge, attitude, model_xml
from wind import Scenario, STRIDE, physics
from estimator import DisturbanceNet, FilteredResidual, BASE_WIDTH, HISTORY, parameter_count, parse_width
from src.pilot import Pilot

VERSION = 'predict-13'
NAMES = ['T1', 'T2', 'T3'] + [f'R{i:02}' for i in range(1, 11)]
CONFIG = ROOT / 'config'


def read(path):
    return Path(path).read_text(encoding='utf-8-sig')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def manifest(src):
    paths = [src, CONFIG/'map.json', CONFIG/'parameters.yaml', ROOT/'training/metrics.json']
    paths += [ROOT/f for f in ('arena.py', 'wind.py', 'run.py', 'experiments.py',
                               'check_submit.py', 'verify.py', 'estimator.py', 'train.py', 'train_data.py')]
    paths += sorted((ROOT/'src').rglob('*.py')) + sorted((ROOT/'weights').rglob('*'))
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in paths
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}


def batch_id(project, fingerprint, rows):
    records = [dict(r, id='') for r in rows]
    key = hashlib.sha256(json.dumps([fingerprint, records], sort_keys=True).encode()).hexdigest()
    return project + '-' + key[:12].upper()


def parameters():
    p = json.loads(read(CONFIG/'parameters.yaml'))
    if p.get('project') != 'P2' or 'noise' in p:
        raise ValueError('请保留项目编号 P2，不得在参数中另设传感器噪声。')
    return p


def checked_width(value):
    # 单层用正整数，多层用如 32x16 的规范字符串。构造权重路径前先核对。
    if type(value) not in (int, str) or parse_width(str(value)) != value:
        raise ValueError('请核对隐藏层配置，例如 32 或 32x16。')
    return value


def trained_models(require_scale=False):
    path = ROOT/'training/metrics.json'
    if not path.is_file():
        raise ValueError('需要自训模型。请先运行 python train.py，或用 --widths 自定规模。')
    info = json.loads(read(path))
    if info.get('version') != VERSION:
        raise ValueError('请使用第 15 版训练程序重新训练。')
    horizon = info.get('horizon')
    if type(horizon) is not int or not 1 <= horizon <= 10:
        raise ValueError('各自训网络须使用相同的预测步数（1 至 10）。')
    models = info['models']
    widths = [checked_width(x['width']) for x in models]
    if not widths or len(set(widths)) != len(widths):
        raise ValueError('请提供非空、不重复的网络结构。')
    if require_scale and len({parameter_count(k) for k in widths}) < 2:
        raise ValueError('当前仅有一种参数量。请把不同规模的网络放在同一批训练并重跑对照，再参加正式赛。')
    teacher = digest(ROOT/'weights/teacher.npz')
    for item in models:
        k = item['width']
        f = ROOT/'weights'/f'student_{k}.npz'
        if not f.is_file() or item['weights_sha256'] == teacher or item['weights_sha256'] != digest(f):
            raise ValueError(f'请核实网络 {k} 的自训权重及训练记录。')
        count = parameter_count(k)
        if type(item.get('parameters')) is not int or item['parameters'] != count:
            raise ValueError(f'网络 {k} 应有 {count} 个可训练参数。')
        net = DisturbanceNet(f)
        if net.role != 'student' or net.width != k or net.horizon != horizon:
            raise ValueError(f'请核对网络 {k} 的隐藏层配置和预测步数。')
    selected = checked_width(info['selected_width'])
    if selected not in widths or not (digest(ROOT/'weights/student.npz') ==
            info['weights_sha256'] == models[widths.index(selected)]['weights_sha256']):
        raise ValueError('选用模型与训练记录不一致。请用 train.py --select 重新选择。')
    return info


def load_net(role, width=None):
    if role == 'none':
        return None, '', 0
    if role == 'filter':
        return FilteredResidual(), '', 0
    if role not in ('student', 'teacher'):
        raise ValueError('未知模型来源')
    # 完整批次开始前已核对全部权重。每场只载入实际使用的一套。
    name = f'student_{checked_width(width)}' if role == 'student' and width is not None else role
    path = ROOT/'weights'/(name+'.npz')
    net = DisturbanceNet(path)
    if role == 'student' and (net.role != role or (width is not None and width != net.width)):
        raise ValueError('自训权重的来源或网络结构不符。')
    if role == 'teacher' and (net.role != role or net.width != BASE_WIDTH or net.horizon != 5):
        raise ValueError('请从第 15 版发放包恢复教师网络。')
    net.prepare()
    return net, digest(path), net.width


def rmse(delta):
    """有效时刻的三轴误差向量模长的均方根。"""
    delta = delta[np.isfinite(delta).all(axis=1)]
    return round(float(np.sqrt(np.mean(np.sum(delta**2, axis=1)))), 7) if len(delta) else None


def stat_sample(obj, attr, shape=(3,)):
    try:
        a = np.asarray(getattr(obj, attr, None), float)
        if attr == 'x' and a.shape in ((6,), (6, 1)):
            a = a.reshape(2, 3)
        if a.shape == shape and np.isfinite(a).all():
            return a.copy()
    except (TypeError, ValueError):
        pass
    hint = '，依次为位置和速度，也可用 (6,) 或 (6, 1)' if attr == 'x' else ''
    raise ValueError(f'请将 self.{attr} 记录为形状 {shape} 的有限数值数组{hint}。')


def prediction_rmse(d_hat, d_true, horizon):
    # d_true[k] 对应刚结束的区间。由第 k 拍预测第 k+horizon 行的真值。
    if not horizon or len(d_true) <= HISTORY + 1 + horizon:
        return None
    first = HISTORY + 1
    return rmse(d_hat[first:-horizon] - d_true[first+horizon:])


def simulate(name, seed, gates, params, dest, condition, model_role,
             *, width=None, trial=None, duration=90., debug=False):
    """全赛道和短试验共用的动力学、观测与控制时序。"""
    is_trial = trial is not None
    course = np.empty((0, 5)) if is_trial else gates
    m = mj.MjModel.from_xml_string(model_xml(course))
    d = mj.MjData(m)
    scenario = Scenario(seed, condition, duration)
    d.qpos[:3] = START
    if not is_trial:
        d.qpos[:3] += scenario.initial[0]
        d.qvel[:3] = scenario.initial[1]
    mj.mj_forward(m, d)
    judge = None if is_trial else Judge(gates)
    pilot = Pilot(gates.copy(), dict(params))
    net, sha, size = load_net(model_role, width)
    horizon = int(net.horizon) if net is not None else 0
    kmax = round(duration / DT)
    last_v = d.qvel[:3].copy()
    j = calls = 0
    previous = None
    acc_aero = np.zeros(3)
    passed, points = [], []
    status, end = ('elapsed' if is_trial else 'timeout'), float(duration)
    fields = 'time qpos velocity target xhat ref y acc control applied wind d_true d_hat comp correction active'
    data = {k: [] for k in fields.split()}
    missing = np.full(3, np.nan)
    for k in range(kmax):
        i = k // STRIDE
        if k % STRIDE == 0:
            t = k * DT
            # 记录刚结束的控制区间。首拍没有上一区间，真值和实测加速度留空。
            y = d.qpos[:3] + scenario.position_noise[i]
            acc = (d.qvel[:3] - last_v) / TS + scenario.acc_noise[i]
            last_v = d.qvel[:3].copy()
            true = acc_aero / STRIDE if k else missing
            acc_aero.fill(0.)
            pos_in = y.copy() if np.isfinite(y).all() else None
            acc_in = acc.copy() if i else None
            # 网络和控制器都没有风速、实际气动力或真实位姿输入。
            estimate = None
            correction, active = np.zeros(3), False
            if net is not None:
                estimate = np.asarray(net.predict(pos_in, acc_in, previous), float).copy()
                correction = np.asarray(net.correction, float).copy()
                active = bool(net.active)
                if (estimate.shape != (3,) or not np.isfinite(estimate).all()
                        or correction.shape != (3,) or not np.isfinite(correction).all()):
                    raise ValueError('扰动输出与网络修正均应为三维有限数')
                if model_role in ('student', 'teacher'):
                    calls += 1
            if is_trial:
                reference = trial(t)
                pilot.trial = tuple(x.copy() for x in reference)
            u = np.asarray(pilot.step(t, j, pos_in, acc_in,
                                      None if estimate is None else estimate.copy()), float).copy()
            if u.shape != (3,) or not np.isfinite(u).all():
                raise ValueError('Pilot.step 应返回三个有限数，形状为 (3,)')
            previous = u.copy()
            cmd = attitude(d, u)
            # 与 arena.attitude 的限幅一致，applied 不是机身实测加速度。
            applied = np.clip(u, [-7, -7, -5], [7, 7, 7])
            ref = stat_sample(pilot, 'ref')
            if is_trial and not np.allclose(ref, reference[0], atol=1e-6, rtol=1e-6):
                raise ValueError('短试验请使用 self.trial，并将平台参考位置记录到 self.ref。')
            values = (t, d.qpos.copy(), last_v, j, stat_sample(pilot, 'x', (2, 3)),
                      reference[0] if is_trial else ref, y, acc, u, applied, scenario.wind[k],
                      true, missing if estimate is None else estimate, stat_sample(pilot, 'comp'),
                      correction, active)
            for key, value in zip(data, values):
                data[key].append(value)
        prev = d.qpos[:3].copy()
        acc_aero += physics(m, d, cmd, scenario.wind[k])
        if is_trial:
            if d.ncon:
                status, end = 'collision', (k+1)*DT
                break
            continue
        event = judge.step(prev, d.qpos[:3], j, k*DT, d.ncon)
        if event:
            status, end, _ = event
            if status != 'pass':
                break
            alpha = (end - k*DT) / DT
            points.append(prev + alpha*(d.qpos[:3]-prev))
            passed.append(round(end, 6))
            j += 1
            if debug:
                print(f'G{j}  {end:.3f} s', flush=True)
            if j == len(gates):
                status = 'finish'
                break
            if k + 1 == kmax:
                status, end = 'timeout', float(duration)
    log = {key: np.asarray(seq) for key, seq in data.items()}
    row = dict(name=name, status=status, passed=j, time_s=round(float(end), 6), id='',
               model_role=model_role, model_sha256=sha, width=size, net_calls=calls,
               inference_device=getattr(net, 'device', '-'),
               condition=condition, horizon=horizon, active_steps=int(log['active'].sum()),
               du_rms=rmse(np.diff(log['control'], axis=0)), comp_rms=rmse(log['comp']),
               correction_rms=rmse(log['correction']),
               dist_rmse=prediction_rmse(log['d_hat'], log['d_true'], horizon),
               tracking_rmse=rmse(log['qpos'][:, :3]-log['ref']))
    if dest is not None:
        dest = Path(dest)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest/(name+'.npz')
        np.savez_compressed(path, **log, gates=course, passes=np.array(passed),
                            pass_xyz=np.asarray(points).reshape(-1, 3), final_qpos=d.qpos,
                            model_role=model_role, model_sha256=sha, width=size, version=VERSION,
                            status=status, time_s=end, condition=condition, horizon=horizon)
        row['trajectory_sha256'] = digest(path)
    return row


def fly(name, seed, gates, nominal, params, dest=None, hook=None, debug=False,
        condition='A', model_role='student'):
    """比赛始终公开本场准确门表。保留 nominal 形参兼容旧版教师入口。"""
    return simulate(name, seed, gates, params, dest, condition, model_role, debug=debug)


def statistics(project, rows):
    if project != 'P2':
        raise ValueError('无效的项目编号')
    finishes = {r['name']: r['time_s'] for r in rows if r['status'] == 'finish'}
    times = sorted(finishes[n] for n in NAMES[:3] if n in finishes)
    wins = [n in finishes for n in NAMES[3:]]
    return dict(best_s=times[0] if times else None, second_s=times[1] if len(times)>1 else None,
                standard_successes=len(times), successes=sum(wins),
                pairs=sum(a and b for a, b in zip(wins[::2], wins[1::2])))


def write_results(folder, summary):
    rows = summary['runs']
    with (folder/'runs.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (folder/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                   allow_nan=False), encoding='utf-8')


def publish(tmp, out, rows):
    """完整批次通过检查后才更新同名记录，最后更新汇总。"""
    (out/'trajectories').mkdir(exist_ok=True, parents=True)
    for row in rows:
        f = 'trajectories/'+row['name']+'.npz'
        (tmp/f).replace(out/f)
    for name in ('runs.csv', 'summary.json'):
        (tmp/name).replace(out/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', choices=['practice', 'official'], nargs='?', default='practice')
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()
    official = args.batch == 'official'
    params = parameters()
    role = 'student' if official else 'teacher'
    if official:
        trained_models(require_scale=True)
    src = CONFIG/(args.batch+'.npz')
    if not src.exists():
        raise ValueError('请从学生发放包恢复 config 目录。')
    fingerprint = manifest(src)
    out = ROOT/('results' if official else 'practice')
    rows = []
    with np.load(src, allow_pickle=False) as cfg, TemporaryDirectory(dir=ROOT) as work:
        tmp = Path(work)
        if official and (cfg['names'].tolist() != NAMES or cfg['maps'].shape != (13,16,5)
                         or cfg['seeds'].shape != (13,)):
            raise ValueError('正式配置应包含 13 场十六门赛道')
        for name, seed, gates in zip(cfg['names'], cfg['seeds'], cfg['maps']):
            row = fly(str(name), int(seed), gates, None, params, tmp/'trajectories',
                      debug=args.debug, model_role=role)
            rows.append(row)
            print(f"{name}  {row['status']}  {row['passed']}/16  {row['time_s']:.3f} s", flush=True)
        if fingerprint != manifest(src):
            raise ValueError('运行期间文件变动，请重跑整批。')
        rid = batch_id('P2', fingerprint, rows)
        for r in rows:
            r['id'] = rid + '-' + r['name']
        summary = dict(project='P2', version=VERSION, batch=args.batch, run_id=rid, model_role=role,
                       model_sha256=rows[0]['model_sha256'], width=rows[0]['width'],
                       horizon=rows[0]['horizon'], runs=rows,
                       files=fingerprint, **statistics('P2', rows))
        write_results(tmp, summary)
        publish(tmp, out, rows)
    if official:
        st = summary['standard_successes']
        vr = summary['successes']
        best = '未完赛' if summary['best_s'] is None else f"{summary['best_s']:.3f} s"
        print(f'{rid}  标准赛 {st}/3  变化赛 {vr}/10  合计 {st+vr}/13  标准赛最快 {best}')
    else:
        print(rid, '练习记录已保存至 practice/。')
    if not any(r['comp_rms'] for r in rows):
        print('提示：补偿增量始终为零。请检查 src/pilot.py 中的补偿设计及 self.comp 记录。')


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(str(e))

