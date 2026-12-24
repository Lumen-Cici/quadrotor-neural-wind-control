"""核对原始平台、完整对照和正式赛记录。补偿设计和报告内容仍需人工检查。"""
import csv
import json
from zipfile import BadZipFile
import numpy as np
from verify import verify_platform

if __name__ == '__main__':
    verify_platform()

from arena import axes, TS
from experiments import CONDITIONS, DURATION, SEED, reference, student_models
from wind import Scenario, STRIDE
from run import (ROOT, CONFIG, VERSION, NAMES, batch_id, digest, manifest, parameters, read, rmse,
                 statistics, trained_models)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def compare_csv(folder, rows):
    with (folder/'runs.csv').open(encoding='utf-8-sig') as f:
        lines = list(csv.DictReader(f))
    check(len(lines) == len(rows), 'CSV 行数不符')
    for r, record in zip(rows, lines):
        check({k: '' if v is None else str(v) for k, v in r.items()} == record, r['name']+' 的 CSV 不符')


def verify_log(folder, row, gates=None, *, samples=None, wind=None):
    path = folder/'trajectories'/(row['name']+'.npz')
    label = row['name']+' '
    check(digest(path) == row['trajectory_sha256'], label+'轨迹文件与批次不符')
    with np.load(path, allow_pickle=False) as f:
        tr = dict(f)
    check(tr['version'].item() == VERSION, label+'工程版本')
    for k in ('model_role', 'model_sha256', 'width', 'status', 'condition', 'horizon'):
        check(type(row[k]) is type(tr[k].item()) and row[k] == tr[k].item(), label+k)
    t = tr['time']
    n = len(t)
    check(n > 0 and t.shape == (n,) and np.allclose(t, TS*np.arange(n)), label+'采样时间')
    check(-1e-6 <= row['time_s']-t[-1] <= TS+1e-6 and
          abs(float(tr['time_s'])-row['time_s']) <= 1.e-6, label+'终止时间')
    check(tr['qpos'].shape == (n, 7) and np.isfinite(tr['qpos']).all(), label+'位姿')
    check(tr['xhat'].shape == (n, 2, 3) and np.isfinite(tr['xhat']).all(), label+'状态估计 self.x')
    for k in ('control', 'applied', 'ref', 'wind', 'comp', 'correction'):
        check(tr[k].shape == (n, 3) and np.isfinite(tr[k]).all(), label+k+' 应为每拍三个有限数')
    for k in ('acc', 'y', 'd_true', 'd_hat'):
        check(tr[k].shape == (n, 3), label+k+' 数据形状')
    u, comp, corr = tr['control'], tr['comp'], tr['correction']
    check(np.array_equal(tr['applied'], np.clip(u, [-7,-7,-5], [7,7,7])), label+'指令限幅')
    truth, pred = tr['d_true'], tr['d_hat']
    check(np.isnan(truth[0]).all() and np.isfinite(truth[1:]).all(), label+'气动真值时间轴')
    net = row['model_role'] in ('teacher', 'student')
    active = (np.arange(n) >= 16) & net
    check(row['net_calls'] == (n if net else 0), label+'推理调用数')
    check(np.array_equal(active, tr['active']) and row['active_steps'] == active.sum(), label+'预测启用时刻')
    check(not np.any(corr[~active]), label+'未启用网络时的修正量应为零')
    h = row['horizon']
    if h:
        check(np.isfinite(pred).all() and not np.any(pred[0]), label+'扰动预测记录')
    else:
        check(np.isnan(pred).all() and not np.any(comp), label+'A 组应关闭补偿')
    # 日志中 d_true[k] 是刚结束的区间，预测目标位于 k+h。前 16 拍不计入误差。
    # 短试验只取同工况的共同样本，预测及其目标都要落在该区间内。
    count = n if samples is None else samples
    check(0 < count <= n, label+'共同样本数')
    dist = rmse(pred[16:count-h] - truth[16+h:count]) if h and count > 16+h else None
    err = tr['qpos'][:count, :3] - tr['ref'][:count]
    metrics = dict(dist_rmse=dist, tracking_rmse=rmse(err), du_rms=rmse(np.diff(u[:count], axis=0)),
                   comp_rms=rmse(comp), correction_rms=rmse(corr))
    for k, value in metrics.items():
        check(row[k] == value, label+k+' 与轨迹不符')
    if gates is None:
        check(tr['gates'].shape == (0, 5) and
              ((row['status']=='elapsed' and row['time_s']==DURATION and n==round(DURATION/TS)) or
               (row['status']=='collision' and 0 < row['time_s'] <= DURATION)), label+'短试验时长或状态')
        check(np.allclose(tr['ref'], np.stack([reference(s)[0] for s in t])), label+'统一参考轨迹')
        check(np.allclose(tr['wind'], wind[:n], atol=1e-9, rtol=1e-9), label+'风场与种子不符')
        peak = np.linalg.norm(err, axis=1).max()
        check(round(float(peak), 7) == row['peak_m'], label+'峰值误差')
        return u[:count]
    check(np.array_equal(tr['gates'], gates), label+'准确门表')
    count = row['passed']
    check(row['status'] in ('finish','wrong_way','out_of_order','collision','timeout')
          and 0 <= count <= 16 and (row['status']=='finish') == (count == 16), label+'过门状态')
    check(0 < row['time_s'] <= 90 and (row['status']!='timeout' or row['time_s']==90), label+'时限')
    xyz, times = tr['pass_xyz'], tr['passes']
    check(xyz.shape == (count,3) and np.isfinite(xyz).all() and len(times)==count
          and np.all(np.diff(times)>0), label+'过门记录')
    if count:
        check(times[0] > 0 and times[-1] <= row['time_s'], label+'穿越时间')
        delta = xyz - gates[:count,:3]
        for direction, limit in zip(axes(gates[:count]), (0., .81, .71)):
            check(np.all(abs((delta*direction).sum(axis=1)) <= limit+1.e-7), label+'穿越净空')
    if count == 16:
        check(times[-1] == row['time_s'], label+'终点计时')


def flag_compensation(rows, title):
    net = [r for r in rows if r['model_role']=='student']
    for key, reason in [('active_steps','未进入预测阶段'), ('correction_rms','网络修正量始终为零'),
                        ('comp_rms','记录的补偿增量始终为零')]:
        if not any(r[key] for r in net):
            print(f'【需复核】{title}{reason}。检查自训网络是否实际参与控制。')
            break


def verify_official():
    parameters()
    out = ROOT/'results'
    check((out/'summary.json').is_file(), '请先运行 python run.py official。')
    m = json.loads(read(out/'summary.json'))
    check((m['project'],m['version'],m['batch']) == ('P2',VERSION,'official'), '请使用第 15 版工程重新运行正式赛。')
    metrics = trained_models()
    rows = m['runs']
    check(type(m['width']) is type(metrics['selected_width']), '正式赛网络配置格式不符')
    check([r['name'] for r in rows]==NAMES, '应保留全部 13 场，含未完赛记录。')
    src = CONFIG/'official.npz'
    actual = manifest(src)
    check(actual==m['files'], '代码、参数、模型或训练记录已变化，请重新运行正式赛。')
    check(m['run_id'] == batch_id('P2',actual,rows), '正式批次编号错误')
    check(all(m[k]==v for k,v in statistics('P2',rows).items()), '赛果统计不符')
    compare_csv(out, rows)
    with np.load(src, allow_pickle=False) as config:
        for row, gates in zip(rows, config['maps']):
            check(row['id'] == m['run_id']+'-'+row['name'] and row['condition']=='A', '场次编号或工况不符')
            check(row['model_role']==m['model_role']=='student' and row['width']==m['width']==metrics['selected_width']
                  and row['horizon']==m['horizon']==metrics['horizon']
                  and row['model_sha256']==m['model_sha256']==metrics['weights_sha256'], '正式比赛模型不符')
            verify_log(out, row, gates)
    finished = m['standard_successes'] + m['successes']
    print(m['run_id'], f"已核对正式赛记录，完赛 {finished}/13，参赛隐藏层配置 {m['width']}，预测 {m['horizon']} 拍。")
    flag_compensation(rows, '正式赛')
    return metrics


def verify_trials(info, seed=SEED):
    out = ROOT/'experiments' if seed == SEED else ROOT/'experiments_test'/str(seed)
    command = 'python experiments.py' + ('' if seed == SEED else f' --test-seed {seed}')
    check((out/'summary.json').is_file(), f'缺少完整对照，请运行 {command}。')
    m = json.loads(read(out/'summary.json'))
    check((m['project'],m['version'],m['batch'])==('P2',VERSION,'experiments') and
          not m['control_only'] and m['duration_s']==DURATION and m['seed']==seed, '请检查短试验种子及批次是否完整。')
    rows = m['runs']
    models_used = student_models(info)
    check(m['models'] == models_used, '对照网络的配置、参数量或权重与训练记录不符。')
    student_groups = [f'D{i}' for i in range(1, len(models_used)+1)]
    groups = ['A', 'B', 'C', *student_groups]
    names = [c+'_'+k for c in CONDITIONS for k in groups]
    check([r['name'] for r in rows] == names, f'须保留三种风况下全部 {len(names)} 次短试验。')
    check(m['run_id']==batch_id('EXP',m['files'],rows), '短试验批次错误')
    # 仅切换参赛模型时更新这两个文件。其余文件的增、删、改都应重跑对照。
    def fixed(files):
        return {k:v for k,v in files.items() if k not in ('weights/student.npz','training/metrics.json')}
    check(fixed(manifest(CONFIG/'map.json'))==fixed(m['files']), f'程序、参数或模型已变化，请重跑 {command}。')
    models = [('none',0,'',0), ('filter',0,'',1), ('teacher',8,digest(ROOT/'weights/teacher.npz'),5)]
    models += [('student',r['width'],r['weights_sha256'],info['horizon']) for r in info['models']]
    compare_csv(out, rows)
    common = {c: min(r['time_s'] for r in rows if r['condition']==c) for c in CONDITIONS}
    times = TS*np.arange(round(DURATION/TS))
    samples = {c: int(np.sum(times < end-1e-8)) for c, end in common.items()}
    check(m['common_end_s']==common and m['common_samples']==samples, '共同有效区间与记录不符')
    winds = {c: Scenario(seed, c, DURATION).wind[::STRIDE] for c in CONDITIONS}
    commands = {}
    for r, model in zip(rows, models*len(CONDITIONS)):
        check(r['seed']==seed, r['name']+' 的种子与批次不符')
        check((r['model_role'],r['width'],r['model_sha256'],r['horizon'])==model, '对照使用的模型不符')
        check(r['name']==r['condition']+'_'+r['group'] and r['id']==m['run_id']+'-'+r['name'], '对照组别不符')
        c = r['condition']
        commands[r['name']] = verify_log(out, r, samples=samples[c], wind=winds[c])
    print(f'已核对种子 {seed} 的 3 种风况、{len(rows)} 次短试验记录。')
    flag_compensation(rows, '短试验')
    if all(np.array_equal(commands[c+'_B'],commands[c+'_'+g]) for c in CONDITIONS for g in student_groups):
        print('【需复核】三种风况下，自训网络与传统滤波的控制指令完全相同。请核实预测修正是否生效。')


def verify_generalization(info):
    folder = ROOT/'experiments_test'
    runs = sorted(p for p in folder.glob('*') if p.is_dir() and not p.name.startswith('.'))
    used = set(info['train_seeds']) | set(info['val_seeds'])
    if not runs:
        if SEED in used:
            print('【需复核】默认试验种子已用于训练或验证，请用独立新种子复测。')
        else:
            print('【提示】若曾用变风或快变风结果选模型或调参，请用 --test-seed 新种子复测并附上 experiments_test。')
    for path in runs:
        name = path.name
        check(name.isdecimal() and str(int(name))==name and int(name)>0,
              f'请把复测记录放在 experiments_test/正整数种子/，检查 {name}。')
        seed = int(name)
        check(seed != SEED and seed not in used, f'复测种子 {seed} 与默认对照、训练或验证种子重复。')
        verify_trials(info, seed)


if __name__ == '__main__':
    errors = (ValueError, OSError, KeyError, TypeError, IndexError, EOFError, BadZipFile)
    try:
        info = trained_models(require_scale=True)
        train, val = info['train_seeds'], info['val_seeds']
        check(train and val and not set(train).intersection(val), '训练与验证须分别记录独立的风场种子。')
        if all(type(r['width']) is int for r in info['models']):
            print('【需复核】当前只比较了单隐藏层宽度。请补充对层数或各层宽度分配的考察。')
    except errors as e:
        raise SystemExit('训练记录未通过核对。'+str(e))
    missing = False
    for title, job in [('对照试验',lambda: verify_trials(info)),
                       ('新风场复测',lambda: verify_generalization(info)), ('正式赛',verify_official)]:
        try:
            job()
        except errors as e:
            missing = True
            print(f'【未通过】{title}　{e}')
    if missing:
        raise SystemExit('仿真记录未通过完整核对。请处理以上提示后再运行 python check_submit.py。')
    print('记录核对通过。请同步复核补偿效果、实验数据与可视化结果。')
