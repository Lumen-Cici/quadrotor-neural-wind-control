"""在同一短航段上比较控制与网络。每种风况运行 A、B、C 和全部自训网络，--control-only 可在训练前跑 9 次。"""
from run import (ROOT, CONFIG, VERSION, read, manifest, trained_models, batch_id, parameters,
                 simulate, publish, write_results, rmse, prediction_rmse)
import argparse
import json
from tempfile import TemporaryDirectory
import numpy as np

SEED = 56601
DURATION = 12.
CONDITIONS = ('calm', 'trial', 'fast')


def reference(t):
    """一条连续加速、转弯和升降的闭合曲线，解析给出参考位置、速度及加速度。"""
    a = 2*np.pi/DURATION
    q = a*t
    s, c = np.sin(q), np.cos(q)
    s2, c2 = np.sin(2*q), np.cos(2*q)
    r = np.array([6*(c-1), 3.6*(s-.5*s2), 1.5+.6*(1-c2)])
    v = a*np.array([-6*s, 3.6*(c-c2), 1.2*s2])
    acc = a*a*np.array([-6*c, 3.6*(2*s2-s), 2.4*c2])
    return r, v, acc


def student_models(info):
    return [{k: record[k] for k in ('width', 'parameters', 'weights_sha256')}
            for record in info['models']]


def comparison_metrics(trace, horizon, end_s):
    """共同区间为 [0, end_s)，预测和对应真值均须落在区间内。"""
    n = int(np.count_nonzero(trace['time'] < end_s - 1e-8))
    if not n:
        raise ValueError('缺少共同有效采样点，请检查短试验记录。')
    err = trace['qpos'][:n, :3] - trace['ref'][:n]
    return n, dict(
        tracking_rmse=rmse(err),
        peak_m=round(float(np.max(np.linalg.norm(err, axis=1))), 7),
        du_rms=rmse(np.diff(trace['control'][:n], axis=0)),
        dist_rmse=prediction_rmse(trace['d_hat'][:n], trace['d_true'][:n], horizon),
    )


def compare_condition(folder, runs):
    """保留每组实际终止时刻和状态，只统一四项对照指标的统计区间。"""
    end_s = min(r['time_s'] for r in runs)
    count = None
    for row in runs:
        with np.load(folder/(row['name']+'.npz'), allow_pickle=False) as trace:
            n, metrics = comparison_metrics(trace, row['horizon'], end_s)
        if count is not None and n != count:
            raise ValueError('同一风况的共同区间内采样点数不同，请检查短试验记录。')
        count = n
        row.update(metrics)
    return end_s, count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--test-seed', type=int, help='用新的正整数种子检验泛化，另存 experiments_test/种子/')
    mode.add_argument('--control-only', action='store_true', help='仅对比 A、B、C，无需自训权重')
    args = p.parse_args()
    params = parameters()
    groups = [('A', 'none', None), ('B', 'filter', None), ('C', 'teacher', None)]
    seed = SEED
    models = []
    if not args.control_only:
        info = trained_models()
        if args.test_seed is not None:
            seed = args.test_seed
            if seed <= 0 or seed == SEED or seed in info['train_seeds'] or seed in info['val_seeds']:
                p.error('请使用正整数新种子，须与训练集、验证集和默认对照种子不同。')
        models = student_models(info)
        if len({m['parameters'] for m in models}) < 2:
            print('本次用于探索。正式赛前请用同一批数据比较至少两种参数量。')
        for i, record in enumerate(models, 1):
            groups.append((f'D{i}', 'student', record['width']))
    gates = np.asarray(json.loads(read(CONFIG/'map.json')), float)
    fingerprint = manifest(CONFIG/'map.json')
    rows = []
    common, samples = {}, {}
    out = ROOT/('experiments_control' if args.control_only else 'experiments')
    if args.test_seed is not None:
        out = ROOT/'experiments_test'/str(seed)
    with TemporaryDirectory(dir=ROOT) as work:
        tmp = ROOT/work
        for condition in CONDITIONS:
            runs = []
            for code, role, size in groups:
                name = f'{condition}_{code}'
                r = simulate(name, seed, gates, params, tmp/'trajectories', condition,
                             role, width=size, trial=reference, duration=DURATION)
                r.update(group=code, seed=seed)
                runs.append(r)
            common[condition], samples[condition] = compare_condition(tmp/'trajectories', runs)
            rows.extend(runs)
            print(f"{condition}  共同区间 [0, {common[condition]:.3f}) s，{samples[condition]} 拍")
            for r in runs:
                change = '—' if r['du_rms'] is None else str(r['du_rms'])
                print(f"{r['name']:8s}  {r['status']}  {r['time_s']:.3f} s  "
                      f"跟踪 RMSE {r['tracking_rmse']} m  峰值 {r['peak_m']} m  "
                      f"指令变化 RMS {change} m/s²", flush=True)
        if manifest(CONFIG/'map.json') != fingerprint:
            raise ValueError('文件在运行期间发生变化，请重跑试验。')
        rid = batch_id('EXP', fingerprint, rows)
        for row in rows:
            row['id'] = rid+'-'+row['name']
        summary = dict(project='P2', version=VERSION, run_id=rid, batch='experiments',
                       control_only=args.control_only, models=models, duration_s=DURATION,
                       seed=seed, common_end_s=common, common_samples=samples,
                       runs=rows, files=fingerprint)
        write_results(tmp, summary)
        publish(tmp, out, rows)
    print(f'已保存 {len(rows)} 次试验至 {out.relative_to(ROOT).as_posix()}/。四项对照指标已按同一风况的共同区间统计。')
    if not any(r['comp_rms'] for r in rows):
        print('提示：全部试验补偿量为零。请在 src/pilot.py 中设计补偿，并记录 self.comp。')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(str(e))

