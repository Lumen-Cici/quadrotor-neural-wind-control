"""统一风场和传感器。风速、力与速度均用世界坐标，角度以弧度计。"""
import numpy as np
from arena import DT, TS, mj

DRAG = 0.035       # kg/m
STRIDE = round(TS / DT)


def drag(w, v):
    """空气相对机体运动，包含静风前飞的阻力。返回力，单位 N。"""
    r = np.asarray(w) - v
    return DRAG * np.sqrt(r @ r) * r


def physics(m, d, cmd, w):
    """一个 4 ms 物理步。气动加速度返回给仿真记录器，不能在线传给控制器。"""
    rot = d.xmat[1].reshape(3, 3)
    force = drag(w, d.qvel[:3])
    d.xfrc_applied[1, :3] = rot[:, 2] * cmd[0] + force
    d.xfrc_applied[1, 3:] = rot @ cmd[1:]
    mj.mj_step(m, d)
    return force / m.body_mass[1]


def wind_series(seed, condition, t):
    """按物理时钟生成连续变化的背景风和有限时长的阵风，截取时不改变前缀。"""
    if condition == 'fast':
        # 仅压缩短试验的风场时间轴。物理步、传感器和飞行参考保持原样。
        return wind_series(seed, 'trial', 2 * np.asarray(t))
    if condition == 'calm':
        return np.zeros((len(t), 3))
    if condition not in ('A', 'B', 'C', 'trial'):
        raise ValueError('未知风况')
    bg, burst = [np.random.default_rng(s) for s in
                 np.random.SeedSequence([int(seed), 94103]).spawn(2)]
    span = {'A': 3.6, 'B': 3.6, 'C': 2.4, 'trial': 3.1}[condition]
    index = np.floor(t / span).astype(int)
    n = int(index[-1]) + 2
    draws = bg.random((n, 3))
    yaw = (draws[:, 0] * 2 - 1) * np.pi
    if condition == 'C':
        yaw = yaw[0] + np.arange(n) * np.pi + (draws[:, 0] - .5) * 1.4
    speed = 1.1 + 2 * draws[:, 1]
    height = (draws[:, 2] - .5) * (2.6 if condition == 'C' else 1.2)
    vectors = np.column_stack([speed * np.cos(yaw), speed * np.sin(yaw), height])
    s = (t / span - index)[:, None]
    a = s * s * (3 - 2 * s)
    w = (1 - a) * vectors[index] + a * vectors[index + 1]
    # 光滑阵风。统一试验在相同位置附近复现风向变化。
    if condition == 'trial':
        pulses = [(3.0, 1.8, [0., 3.1, .35]), (7.0, 2.0, [-2.4, -2.1, -.7])]
    else:
        pulses = []
        start = burst.uniform(1., 3.)
        while start <= t[-1]:
            angle = burst.uniform(-np.pi, np.pi)
            mag = burst.uniform(1., 1.8) * (1.85 if condition == 'B' else 1.)
            pulses.append((start, burst.uniform(1.1, 2.4),
                           [mag*np.cos(angle), mag*np.sin(angle), burst.uniform(-.55, .55)]))
            start += burst.uniform(4., 7.)
    for start, duration, vector in pulses:
        sl = slice(*np.searchsorted(t, [start, start + duration]))
        w[sl] += np.sin(np.pi * (t[sl] - start) / duration)[:, None]**2 * vector
    cap = {'A': 3.8, 'B': 5.0, 'C': 4.4, 'trial': 4.4}[condition]
    # 先对原始合成风限幅，再整体缩放。方向、风向切换时刻和阵风形状不变。
    factor = {'A': 2., 'B': 2.5, 'C': 2.5, 'trial': 2.}[condition]
    return (w / np.maximum(1., np.linalg.norm(w, axis=1, keepdims=True) / cap)) * factor


class Scenario:
    """相同种子共享噪声、丢测和初态，改变控制方法不会消耗随机数。"""
    def __init__(self, seed, condition='A', duration=90.):
        n = round(duration / DT)
        m = (n + STRIDE - 1) // STRIDE
        pos, lost, imu, start = [np.random.default_rng(s) for s in
                                 np.random.SeedSequence([int(seed), 202608]).spawn(4)]
        self.initial = start.uniform(-.12, .12, (2, 3))
        self.position_noise = pos.normal(0., .04, (m, 3))
        missing = (np.arange(m) % 2 != 0) | (lost.random(m) < .1)
        missing[0] = False
        self.position_noise[missing] = np.nan
        self.acc_noise = imu.normal(0., .18, (m, 3))
        self.acc_noise[0] = np.nan
        self.wind = wind_series(seed, condition, np.arange(n) * DT)

