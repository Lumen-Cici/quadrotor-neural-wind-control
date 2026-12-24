"""多规模扰动预测网络训练：两轮 DAgger + D4 群等变增强 + 阵风加权 Huber + 集成蒸馏。"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from estimator import (INPUT_SIZE, VERSION, HISTORY, MAX_HORIZON, forward,
                       parse_width, layer_sizes, parameter_count)
from train_data import (collect, collect_dagger, TRAIN_SEEDS, VAL_SEEDS,
                        SECONDS, TRAIN_CONDITIONS)

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / 'weights'
REPORT = ROOT / 'training' / 'metrics.json'


def rmse(pred, truth):
    """三维误差模长的均方根，单位 m/s²。"""
    return float(np.sqrt(np.mean(np.sum((pred - truth)**2, axis=1))))


def batched_rmse(x, y, weights, batch):
    pred = np.empty_like(y)
    for start in range(0, len(x), batch):
        sl = slice(start, start + batch)
        pred[sl] = forward(x[sl], weights)[0]
    return rmse(pred, y)


def symmetric_stats(x):
    """按 D4 水平对称性约束标准化参数：9 组向量的水平均值置零且 x/y 标准差相等。"""
    mean = x.mean(axis=0)
    std = np.maximum(x.std(axis=0), 1e-6)
    for g in range(9):
        ix, iy = 3 * g, 3 * g + 1
        mean[ix] = 0.0
        mean[iy] = 0.0
        sxy = max(float(np.sqrt(0.5 * (np.mean(x[:, ix]**2) + np.mean(x[:, iy]**2)))), 1e-6)
        std[ix] = sxy
        std[iy] = sxy
    return mean, std


def augment_d4(xb, yb, rng, y_soft=None):
    """在线施加严格 8 阶二面体群 D4（90° 水平旋转 × 水平镜像）等变变换。"""
    n = len(xb)
    ang = rng.integers(0, 4, size=n) * (0.5 * np.pi)
    c, s = np.cos(ang), np.sin(ang)
    flip = rng.choice([-1.0, 1.0], size=n)

    x3 = xb.reshape(n, 9, 3).copy()
    vx = x3[:, :, 0].copy()
    vy = x3[:, :, 1] * flip[:, None]
    x3[:, :, 0] = c[:, None] * vx - s[:, None] * vy
    x3[:, :, 1] = s[:, None] * vx + c[:, None] * vy
    xb_out = x3.reshape(n, 27)

    yb_out = yb.copy()
    yx, yy = yb[:, 0], yb[:, 1] * flip
    yb_out[:, 0] = c * yx - s * yy
    yb_out[:, 1] = s * yx + c * yy

    ys_out = None
    if y_soft is not None:
        ys_out = y_soft.copy()
        sx, sy = y_soft[:, 0], y_soft[:, 1] * flip
        ys_out[:, 0] = c * sx - s * sy
        ys_out[:, 1] = s * sx + c * sy
    return xb_out, yb_out, ys_out


def predict_d4_tta(x_norm, weights, batch=512):
    """8 折 D4 测试时等变平均，生成低方差去噪软标签供知识蒸馏使用。"""
    n = len(x_norm)
    acc = np.zeros((n, 3))
    x3 = x_norm.reshape(n, 9, 3)
    for k_rot in range(4):
        ang = k_rot * 0.5 * np.pi
        c, s = np.cos(ang), np.sin(ang)
        for flip in (1.0, -1.0):
            xt = x3.copy()
            vx = xt[:, :, 0].copy()
            vy = xt[:, :, 1] * flip
            xt[:, :, 0] = c * vx - s * vy
            xt[:, :, 1] = s * vx + c * vy
            xf = xt.reshape(n, 27)
            pred = np.empty((n, 3))
            for st in range(0, n, batch):
                sl = slice(st, st + batch)
                pred[sl] = forward(xf[sl], weights)[0]
            px, py = pred[:, 0].copy(), pred[:, 1].copy()
            pred[:, 0] = c * px + s * py
            pred[:, 1] = (-s * px + c * py) * flip
            acc += pred
    return acc / 8.0


def initialize(width, seed):
    sizes = layer_sizes(width)
    rng = np.random.default_rng([seed, *sizes[1:-1]])
    w = {}
    for i, (n, m) in enumerate(zip(sizes, sizes[1:]), 1):
        scale = .15 if i == 1 else np.sqrt(2 / (n + m))
        if i == len(sizes) - 1:
            scale = min(.1, .8 / np.sqrt(n))
        w[f'W{i}'] = rng.normal(0, scale, (n, m))
        w[f'b{i}'] = np.zeros(m)
    return w


def fit_one(x, y, xv, yv, width, *, epochs, lr, wd, batch, seed,
            huber_delta=0.55, gust_beta=0.20, noise_std=0.015, ema_decay=0.996,
            y_soft=None, kd_alpha=0.0, verbose=True):
    started = time.perf_counter()
    rng = np.random.default_rng([seed, 0])
    w = initialize(width, seed)
    w_ema = {k: v.copy() for k, v in w.items()}
    m = {k: np.zeros_like(v) for k, v in w.items()}
    v = {k: np.zeros_like(a) for k, a in w.items()}
    history = []
    step = 0

    for epoch in range(epochs):
        lr_t = lr * (0.04 + 0.96 * 0.5 * (1.0 + np.cos(np.pi * epoch / epochs)))
        indices = rng.permutation(len(y))
        for start in range(0, len(indices), batch):
            ix = indices[start:start + batch]
            xb, yb = x[ix], y[ix]
            ysb = y_soft[ix] if y_soft is not None else None
            xb, yb, ysb = augment_d4(xb, yb, rng, ysb)
            if noise_std > 0.0:
                xb = xb + rng.normal(0.0, noise_std, xb.shape)

            pred, hidden = forward(xb, w)
            inputs = [xb, *hidden]

            diff = pred - yb
            if huber_delta > 0.0:
                err_n = np.sqrt(np.sum(diff**2, axis=1, keepdims=True) + 1e-12)
                g_gt = (2.0 * np.minimum(1.0, huber_delta / err_n)) * diff
            else:
                g_gt = 2.0 * diff

            if gust_beta > 0.0:
                yn = np.linalg.norm(yb, axis=1, keepdims=True)
                wt = 1.0 + gust_beta * np.minimum(yn, 2.0)
                g_gt = g_gt * (wt / np.mean(wt))

            if ysb is not None and kd_alpha > 0.0:
                delta = ((1.0 - kd_alpha) * g_gt + kd_alpha * 2.0 * (pred - ysb)) / yb.size
            else:
                delta = g_gt / yb.size

            grad = {}
            for i in range(len(inputs), 0, -1):
                a = inputs[i - 1]
                grad[f'W{i}'] = a.T @ delta
                grad[f'b{i}'] = delta.sum(axis=0)
                if i > 1:
                    delta = (delta @ w[f'W{i}'].T) * (1.0 - a * a)

            step += 1
            for key in w:
                m[key] = .9 * m[key] + .1 * grad[key]
                v[key] = .999 * v[key] + .001 * grad[key]**2
                mean = m[key] / (1.0 - .9**step)
                var = v[key] / (1.0 - .999**step)
                if wd > 0 and key.startswith('W'):
                    w[key] *= (1.0 - lr_t * wd)
                w[key] -= lr_t * mean / (np.sqrt(var) + 1e-8)
                w_ema[key] = ema_decay * w_ema[key] + (1.0 - ema_decay) * w[key]

        val = batched_rmse(xv, yv, w_ema, 256)
        history.append(val)

    train_r = batched_rmse(x, y, w_ema, 256)
    if not np.isfinite([train_r, *history]).all():
        raise ValueError('训练数值异常，请检查训练参数')
    info = dict(width=width, parameters=sum(a.size for a in w_ema.values()),
                train_rmse=train_r, val_rmse=val, val_curve=history,
                fit_s=round(time.perf_counter() - started, 3))
    if verbose:
        print(f'隐藏层 {width!s:>5}  参数 {info["parameters"]:5}  末轮训练 RMSE {train_r:.4f}  '
              f'末轮验证 RMSE {val:.4f} m/s²  ({info["fit_s"]:.1f}s)', flush=True)
    return w_ema, info


def prepare(train_seeds, val_seeds, args):
    """两轮闭环 DAgger 采集 + 固定独立验证集 + 5 模型 D4-TTA 集成软标签。"""
    if set(train_seeds) & set(val_seeds):
        raise ValueError('训练与验证须使用不同风场。')

    print('生成独立验证样本（原版固定验证集）', flush=True)
    xv, yv = collect(val_seeds, args.horizon)

    half = len(train_seeds) // 2
    print(f'第一轮闭环采样（{half} 条，滤波补偿 + 混合轨迹与快变风）', flush=True)
    x1, y1 = collect_dagger(train_seeds[:half], args.horizon, guide='filter')
    m1, s1 = symmetric_stats(x1)
    print('训练第一轮闭环引导网络 (64)', flush=True)
    w_guide, _ = fit_one((x1 - m1) / s1, y1, (xv - m1) / s1, yv, 64,
                         epochs=40, lr=args.lr, wd=args.wd, batch=args.batch,
                         seed=args.seed + 100, huber_delta=0.55, gust_beta=0.20,
                         noise_std=0.015, ema_decay=0.995, verbose=True)
    guide = dict(w_guide, mean=m1, std=s1)

    print(f'第二轮闭环 DAgger 采样（{len(train_seeds) - half} 条，在线引导策略）', flush=True)
    x2, y2 = collect_dagger(train_seeds[half:], args.horizon, guide=guide)

    x = np.vstack([x1, x2])
    y = np.vstack([y1, y2])
    mean, std = symmetric_stats(x)
    xn, xvn = (x - mean) / std, (xv - mean) / std

    y_soft = None
    ens_val_rmse = None
    if args.ensemble > 0 and args.kd_alpha > 0.0:
        print(f'训练 {args.ensemble} 模型集成教师 ({args.teacher_width}) 并生成 8 折 D4-TTA 软标签', flush=True)
        ens_tr = np.zeros_like(y)
        ens_va = np.zeros_like(yv)
        for k in range(args.ensemble):
            wt, inf_t = fit_one(xn, y, xvn, yv, args.teacher_width,
                                epochs=args.teacher_epochs, lr=0.0035, wd=args.wd,
                                batch=args.batch, seed=args.seed + 1000 + k,
                                huber_delta=0.55, gust_beta=0.20, noise_std=0.015,
                                ema_decay=0.996, verbose=False)
            ens_tr += predict_d4_tta(xn, wt)
            ens_va += predict_d4_tta(xvn, wt)
            print(f'  集成成员 {k + 1}/{args.ensemble} ({args.teacher_width}) 验证 RMSE {inf_t["val_rmse"]:.4f} m/s²',
                  flush=True)
        y_soft = ens_tr / args.ensemble
        ens_val_rmse = rmse(ens_va / args.ensemble, yv)
        print(f'  集成 + D4-TTA 验证 RMSE {ens_val_rmse:.4f} m/s²', flush=True)

    data = (xn, y, xvn, yv, y_soft)
    report = dict(version=VERSION, seed=args.seed, epochs=args.epochs, lr=args.lr, wd=args.wd,
                  batch=args.batch, symmetry='D4', dagger_rounds=2, ensemble=args.ensemble,
                  teacher_width=args.teacher_width, kd_alpha=args.kd_alpha,
                  ensemble_val_rmse=ens_val_rmse,
                  train_seeds=train_seeds, val_seeds=val_seeds, conditions=TRAIN_CONDITIONS,
                  flights=len(train_seeds), horizon=args.horizon, history=HISTORY,
                  duration_s=SECONDS, n_train=len(y), n_val=len(yv), n_features=INPUT_SIZE,
                  val_zero_rmse=rmse(0, yv), models=[])
    return data, mean, std, report


def select(report, width):
    if report.get('version') != VERSION:
        raise ValueError('训练记录版本过旧，请重新训练。')
    item = next((r for r in report['models'] if r['width'] == width), None)
    if item is None:
        raise ValueError('只能选择本次已训练的模型，请查看 training/metrics.json')
    data = (WEIGHTS / f'student_{width}.npz').read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != item['weights_sha256']:
        raise ValueError('权重与训练记录不一致，请恢复同次训练的文件')
    (WEIGHTS / 'student.npz').write_bytes(data)
    report.update(selected_width=width, weights_sha256=digest)
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(f'已选用隐藏层 {width}，预测范围 {report["horizon"]} 拍。正式赛请重新运行整批。')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--widths', type=parse_width, nargs='+',
                       default=[16, 32, '20x18', 64, '40x20', '80x40'],
                       help='各网络用空格分开，层间用小写 x，如 16 64 80x40。')
    group.add_argument('--select', type=parse_width, help='切换已训练的模型，不修改训练条件')
    parser.add_argument('--flights', type=int, default=200, help='训练轨迹条数')
    parser.add_argument('--horizon', type=int, default=5, choices=range(1, MAX_HORIZON + 1), help='预测前移拍数')
    parser.add_argument('--epochs', type=int, default=80, help='学生网络训练轮数')
    parser.add_argument('--teacher-epochs', type=int, default=65, help='集成教师单成员训练轮数')
    parser.add_argument('--teacher-width', type=parse_width, default='80x40', help='集成教师隐藏层结构')
    parser.add_argument('--ensemble', type=int, default=5, help='集成教师成员数量')
    parser.add_argument('--kd-alpha', type=float, default=0.50, help='知识蒸馏软标签权重')
    parser.add_argument('--lr', type=float, default=0.0038, help='初始学习率')
    parser.add_argument('--wd', type=float, default=0.0006, help='权重矩阵 L2 衰减系数')
    parser.add_argument('--batch', type=int, default=128, help='小批量样本数')
    parser.add_argument('--seed', type=int, default=2026, help='初始化与洗牌种子')
    args = parser.parse_args()

    if args.select is not None:
        if not REPORT.is_file():
            parser.error('请先运行 python train.py')
        select(json.loads(REPORT.read_text('utf-8')), args.select)
        return

    widths = args.widths
    if len(widths) != len(set(widths)):
        parser.error('请勿重复填写相同的网络结构。')
    if min(args.flights, args.epochs, args.batch) < 1 or args.seed < 0 or not 0 < args.lr < 1:
        parser.error('训练轨迹数、轮数和批量为正数，种子非负，学习率在 (0, 1) 内。')

    print('隐藏层与可训练参数量', [(h, parameter_count(h)) for h in widths], flush=True)
    started = time.perf_counter()
    seeds = tuple(s for s in range(TRAIN_SEEDS[0], TRAIN_SEEDS[0] + args.flights + len(VAL_SEEDS) + 2)
                  if s not in VAL_SEEDS and s not in (56601, 61001))[:args.flights]
    (xn, y, xvn, yv, y_soft), mean, std, report = prepare(seeds, VAL_SEEDS, args)

    WEIGHTS.mkdir(exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)
    for width in widths:
        w, info = fit_one(xn, y, xvn, yv, width,
                          epochs=args.epochs, lr=args.lr, wd=args.wd, batch=args.batch,
                          seed=args.seed, huber_delta=0.55, gust_beta=0.20,
                          noise_std=0.015, ema_decay=0.996,
                          y_soft=y_soft, kd_alpha=args.kd_alpha, verbose=True)
        path = WEIGHTS / f'student_{width}.npz'
        np.savez(path, version=VERSION, role='student', horizon=args.horizon, mean=mean, std=std, **w)
        info['weights_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        report['models'].append(info)
    report['training_s'] = round(time.perf_counter() - started, 2)
    best = min(report['models'], key=lambda r: r['val_rmse'])
    select(report, best['width'])


if __name__ == '__main__':
    try:
        main()
    except MemoryError:
        raise SystemExit('内存不足。可先减小 --batch 后重试。')
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc))
