"""离线采样模块：保留固定验证集，并扩展多机动轨迹、快变风与闭环 DAgger 训练集。"""
import json
from pathlib import Path
import mujoco as mj
import numpy as np

from arena import DT, TS, attitude, model_xml
from estimator import Features, HISTORY, MAX_HORIZON, features27, forward
from wind import Scenario, physics, wind_series

SECONDS = 10
TRAIN_SEEDS = tuple(range(43000, 43032))
VAL_SEEDS = tuple(range(53000, 53008))
CONDITIONS = ('calm', 'A', 'B', 'C', 'A', 'B', 'C', 'A')
TRAIN_CONDITIONS = ('calm', 'A', 'B', 'C', 'A', 'B', 'C', 'B', 'C', 'fastA', 'fastB', 'fastC')

ROOT = Path(__file__).resolve().parent


def trajectory(seed):
    """原版多频余弦往复轨迹，用于固定独立验证集及部分基础训练样本。"""
    rng = np.random.default_rng([seed, 913])
    t = TS * np.arange(round(SECONDS / TS))[:, None]
    omega = rng.uniform([.50, .55, .90], [1.15, 1.25, 1.65])
    radius = rng.uniform([2., 2., .5], [5.5, 5., 1.6]) * rng.choice([-1., 1.], 3)
    r = radius * np.cos(t * omega)
    v = -radius * omega * np.sin(t * omega)
    a = -r * omega**2
    return r + [0., 0., 5.], v, a


def trajectory_loop(seed):
    """双频闭合 8 字环线，覆盖短试验弯道与升降频谱并随机化偏航和尺度。"""
    rng = np.random.default_rng([seed, 1913])
    t = TS * np.arange(round(SECONDS / TS))
    a = 2.0 * np.pi / rng.uniform(7.5, 13.5)
    phi = rng.uniform(0.0, 2.0 * np.pi)
    yaw = rng.uniform(-np.pi, np.pi)
    q = a * t + phi
    s, c = np.sin(q), np.cos(q)
    s2, c2 = np.sin(2.0 * q), np.cos(2.0 * q)
    ax, ay, az = rng.uniform(3.5, 7.2), rng.uniform(2.5, 5.0), rng.uniform(0.4, 1.3)
    h2 = rng.uniform(0.3, 0.7)
    rx, ry, rz = ax * c, ay * (s - h2 * s2), 4.5 + az * (1.0 - c2)
    vx, vy, vz = -ax * a * s, ay * a * (c - 2.0 * h2 * c2), 2.0 * az * a * s2
    accx = -ax * a * a * c
    accy = ay * a * a * (-s + 4.0 * h2 * s2)
    accz = 4.0 * az * a * a * c2
    cy, sy = np.cos(yaw), np.sin(yaw)
    r = np.column_stack([cy * rx - sy * ry, sy * rx + cy * ry, rz])
    v = np.column_stack([cy * vx - sy * vy, sy * vx + cy * vy, vz])
    acc = np.column_stack([cy * accx - sy * accy, sy * accx + cy * accy, accz])
    return r, v, acc


def trajectory_agile(seed):
    """高机动双谐波折返轨迹，覆盖竞速段高速加减速与大倾角动态。"""
    rng = np.random.default_rng([seed, 2913])
    t = TS * np.arange(round(SECONDS / TS))[:, None]
    w1 = rng.uniform([0.75, 0.80, 1.05], [1.45, 1.55, 1.85])
    w2 = rng.uniform([1.40, 1.45, 1.70], [2.25, 2.30, 2.50])
    p1 = rng.uniform(0.0, 2.0 * np.pi, 3)
    p2 = rng.uniform(0.0, 2.0 * np.pi, 3)
    a1 = rng.uniform([2.8, 2.6, 0.5], [5.2, 4.8, 1.2])
    a2 = rng.uniform([0.4, 0.4, 0.15], [1.1, 1.0, 0.45])
    r = a1 * np.cos(t * w1 + p1) + a2 * np.cos(t * w2 + p2)
    v = -a1 * w1 * np.sin(t * w1 + p1) - a2 * w2 * np.sin(t * w2 + p2)
    a = -a1 * (w1**2) * np.cos(t * w1 + p1) - a2 * (w2**2) * np.cos(t * w2 + p2)
    peak = float(np.max(np.abs(a[:, :2])))
    if peak > 4.6:
        sc = 4.6 / peak
        r[:, :2] *= sc
        v[:, :2] *= sc
        a[:, :2] *= sc
    r[:, 2] += 5.0
    return r, v, a


def make_scenario(seed, condition):
    if condition.startswith('fast'):
        base = condition[4:]
        sc = Scenario(seed, base, SECONDS)
        t_arr = np.arange(round(SECONDS / DT)) * DT
        rate = 1.85 if (seed % 2 == 0) else 2.0
        sc.wind = wind_series(seed, base, rate * t_arr)
        return sc
    return Scenario(seed, condition, SECONDS)


def _load_pilot_params():
    path = ROOT / 'config' / 'parameters.yaml'
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sample(model, seed, condition, traj_mode=0, guide=None, pilot_params=None):
    field = make_scenario(seed, condition)
    body = mj.MjData(model)
    if traj_mode == 1:
        r, rv, ra = trajectory_loop(seed)
    elif traj_mode == 2:
        r, rv, ra = trajectory_agile(seed)
    else:
        r, rv, ra = trajectory(seed)
    body.qpos[:3] = r[0]
    mj.mj_forward(model, body)

    features = Features()
    feat_hist = []
    use_pilot = guide is not None
    pilot = None
    if use_pilot:
        from src.pilot import Pilot
        pilot = Pilot(np.empty((0, 5)), pilot_params or _load_pilot_params())

    n = round(TS / DT)
    prev_v = body.qvel[:3].copy()
    u_prev = None
    for k in range(len(r)):
        y = body.qpos[:3] + field.position_noise[k]
        if not np.isfinite(y).all():
            y = None
        acc = (body.qvel[:3] - prev_v) / TS + field.acc_noise[k] if k else None
        prev_v = body.qvel[:3].copy()
        x = features.update(y, acc, u_prev)
        if k:
            yield x, label
        if k == len(r) - 1:
            break

        if use_pilot:
            if x is None:
                d_hat = np.zeros(3)
            else:
                feat_hist.append(x)
                s = x[-3:]
                if guide == 'filter':
                    d_hat = s.copy()
                elif len(feat_hist) <= HISTORY:
                    d_hat = s.copy()
                else:
                    z = features27(x, feat_hist[-6], feat_hist[-16])
                    zn = (z - guide['mean']) / guide['std']
                    d_hat = s + forward(zn, guide)[0]
            pilot.trial = (r[k], rv[k], ra[k])
            u_prev = pilot.step(k * TS, 0, y, acc, d_hat)
        else:
            u_prev = ra[k] + 3. * (r[k] - features.position) + 2.8 * (rv[k] - features.velocity)

        cmd = attitude(body, u_prev)
        label = np.zeros(3)
        for j in range(n):
            label += physics(model, body, cmd, field.wind[k * n + j])
            if body.ncon:
                raise RuntimeError(f'采样场景 {seed} 发生接触，请检查参考轨迹。')
        label /= n


def collect(seeds, horizon=5):
    """原版采集接口，固定用于独立验证集评估以保证跨版本公平可比。"""
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError('预测范围须为 1 至 10 拍。')
    model = mj.MjModel.from_xml_string(model_xml(np.empty((0, 5))))
    inputs, targets = [], []
    for i, seed in enumerate(seeds):
        condition = CONDITIONS[i % len(CONDITIONS)]
        f, d = map(np.asarray, zip(*sample(model, seed, condition)))
        begin, end = HISTORY, len(f) - MAX_HORIZON
        now = f[begin:end]
        x = features27(now, f[begin - 5:end - 5], f[begin - 15:end - 15])
        y = d[begin + horizon:end + horizon] - now[:, -3:]
        inputs.append(x)
        targets.append(y)
        if (i + 1) % 8 == 0 or i + 1 == len(seeds):
            print(f'  采样 {i + 1}/{len(seeds)} 条轨迹', flush=True)
    return np.vstack(inputs), np.vstack(targets)


def collect_dagger(seeds, horizon=5, guide='filter'):
    """多机动轨迹 + 快变风 + 闭环 DAgger 采集（40% 余弦、30% 环线、30% 高机动）。"""
    if not 1 <= horizon <= MAX_HORIZON:
        raise ValueError('预测范围须为 1 至 10 拍。')
    model = mj.MjModel.from_xml_string(model_xml(np.empty((0, 5))))
    p_params = _load_pilot_params()
    inputs, targets = [], []
    for i, seed in enumerate(seeds):
        condition = TRAIN_CONDITIONS[i % len(TRAIN_CONDITIONS)]
        r_mod = i % 10
        if r_mod < 4:
            traj_mode = 0
            cur_guide = None if r_mod < 2 else guide
        elif r_mod < 7:
            traj_mode = 1
            cur_guide = guide
        else:
            traj_mode = 2
            cur_guide = guide
        f, d = map(np.asarray, zip(*sample(model, seed, condition, traj_mode, cur_guide, p_params)))
        begin, end = HISTORY, len(f) - MAX_HORIZON
        now = f[begin:end]
        x = features27(now, f[begin - 5:end - 5], f[begin - 15:end - 15])
        y = d[begin + horizon:end + horizon] - now[:, -3:]
        inputs.append(x)
        targets.append(y)
        if (i + 1) % 20 == 0 or i + 1 == len(seeds):
            print(f'  闭环采样 {i + 1}/{len(seeds)} 条轨迹', flush=True)
    return np.vstack(inputs), np.vstack(targets)
