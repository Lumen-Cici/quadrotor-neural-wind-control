"""气动加速度估计器。离线采样和在线推理共用同一个因果特征提取器。"""
import os
import re
from collections import deque
import numpy as np
from arena import TS

VERSION = 'predict-13'
HISTORY = 15
MAX_HORIZON = 10
INPUT_SIZE = 27
BASE_WIDTH = 8
GRAVITY = np.array([0., 0., 9.81])


class Features:
    """每场重置。仅使用位置与加速度量测、以往控制指令。"""

    def __init__(self):
        self.position = self.velocity = None
        self.tilt = np.zeros(2)
        self.rate = np.zeros(2)
        self.smooth = None

    def nominal_acceleration(self, u):
        """用内环的近似二阶响应描述历史指令的作用，不读取飞机真实姿态。"""
        f = u + GRAVITY
        tilt = np.arctan(f[:2]/f[2])
        # 惯量、姿态比例和角速度反馈系数取自 arena.py，按小角度模型递推。
        alpha = (.85*(tilt - self.tilt) - .18*self.rate)/.013
        step = TS*self.rate + .5*TS**2*alpha
        axis = np.r_[np.tan(self.tilt + .5*step), 1.]
        self.tilt += step
        self.rate += TS*alpha
        return axis*((f @ axis)/(axis @ axis)) - GRAVITY

    def update(self, y, acc, u_prev):
        if self.position is None:   # 首拍有位置量测，尚无完整的上一区间
            self.position = np.asarray(y, float).copy()
            self.velocity = np.zeros(3)
            return None
        # 由加速度积分，收到位置量测时修正。这里的估计只用于网络输入。
        self.position += TS*self.velocity + .5*TS**2*acc
        self.velocity += TS*acc
        if y is not None:
            error = y - self.position
            self.position += .18*error
            self.velocity += .39*error

        u = np.clip(u_prev, [-7, -7, -5], [7, 7, 7])
        nominal = self.nominal_acceleration(u)
        residual = acc - nominal    # 同时含内环模型误差和量测噪声
        self.smooth = residual.copy() if self.smooth is None else .72*self.smooth + .28*residual
        return np.concatenate((self.velocity, u, nominal, residual, self.smooth))


def features27(current, past5, past15):
    """每组 3 维。当前 5 组，加两段历史的滤波残差差值与速度差值，共 9 组。"""
    parts = [current]
    for past in (past5, past15):
        parts.extend((current[..., -3:] - past[..., -3:], current[..., :3] - past[..., :3]))
    return np.concatenate(parts, axis=-1)


def parse_width(value):
    """单隐藏层用正整数，多隐藏层按顺序写成 64x32 等。"""
    if type(value) is int and value > 0:
        return value
    if not isinstance(value, str) or not re.fullmatch(r'[1-9][0-9]*(?:x[1-9][0-9]*)*', value):
        raise ValueError('隐藏层宽度用正整数，层间用小写 x，如 64x32。')
    return value if 'x' in value else int(value)


def layer_sizes(width):
    """各层节点数，包括固定的输入与输出维数。"""
    return (INPUT_SIZE, *map(int, str(parse_width(width)).split('x')), 3)


def parameter_count(width):
    """相邻两层间有 n×m 个权重和 m 个偏置。"""
    sizes = layer_sizes(width)
    return sum((n + 1)*m for n, m in zip(sizes, sizes[1:]))


def forward(x, weights):
    """逐层计算隐藏层输出，最后线性映射为三轴修正。保留中间结果供训练反传。"""
    hidden = []
    i = 1
    while f'W{i+1}' in weights:
        x = np.tanh(x @ weights[f'W{i}'] + weights[f'b{i}'])
        hidden.append(x)
        i += 1
    return x @ weights[f'W{i}'] + weights[f'b{i}'], hidden


class FilteredResidual:
    """传统补偿基准，用当前滤波残差 q(k) 估计待执行区间的扰动。"""
    width, horizon, role = 0, 1, 'filter'

    def __init__(self):
        self.features = Features()
        self.active = False
        self.correction = np.zeros(3)

    def predict(self, y, acc, u_prev):
        x = self.features.update(y, acc, u_prev)
        return np.zeros(3) if x is None else x[-3:].copy()


class DisturbanceNet(FilteredResidual):
    """第 k 拍预测 d(k+h−1)，h 为相对最近已结束区间的前移拍数。"""

    def __init__(self, path):
        super().__init__()
        self.history = deque(maxlen=HISTORY+1)
        with np.load(path, allow_pickle=False) as f:
            if 'version' not in f or f['version'].item() != VERSION:
                raise ValueError('需使用本版预测网络，请重新训练或恢复随包教师权重。')
            self.horizon = f['horizon'].item()
            self.role = f['role'].item()
            # 逐层读取 W1、b1、W2、b2……，由权重本身识别结构。
            keys = [k for k in f.files if re.fullmatch(r'[Wb][0-9]+', k)]
            depth = len(keys)//2
            layers = [f'{p}{i}' for i in range(1, depth+1) for p in ('W', 'b')]
            if depth < 2 or sorted(keys) != sorted(layers):
                raise ValueError('网络需要至少一个隐藏层和一个输出层，权重和偏置须连续编号。')
            self.w = {name: f[name] for name in ('mean', 'std', *layers)}
        if type(self.horizon) is not int or not 1 <= self.horizon <= MAX_HORIZON:
            raise ValueError('预测范围须为 1 至 10 拍。')
        if self.role not in ('student', 'teacher'):
            raise ValueError('网络来源标记错误。')
        self.width = parse_width('x'.join(str(self.w[f'b{i}'].size) for i in range(1, depth)))
        sizes = layer_sizes(self.width)
        shapes = dict(mean=(INPUT_SIZE,), std=(INPUT_SIZE,))
        for i, (n, m) in enumerate(zip(sizes, sizes[1:]), 1):
            shapes[f'W{i}'], shapes[f'b{i}'] = (n, m), (m,)
        if (any(p.shape != shapes[name] or p.dtype.kind not in 'fiu' or not np.isfinite(p).all()
                for name, p in self.w.items()) or (self.w['std'] <= 0).any()):
            raise ValueError('网络权重或标准化参数不正确。')
        self.device = 'cpu / NumPy'
        self._predict = None

    def prepare(self):
        # 仅在需要推理时初始化设备。文件校验不占用加速器。
        device = os.getenv('P2_DEVICE', 'cpu').strip().lower() or 'cpu'
        if device == 'cpu':
            self._predict = lambda z: forward(z, self.w)[0]
        else:
            from src.accelerator import create
            self.device, self._predict = create(device, self.w)
            if not isinstance(self.device, str) or not self.device.strip() or not callable(self._predict):
                raise ValueError('请核对 src/accelerator.py 的设备名称和推理函数。')

    def predict(self, y, acc, u_prev):
        x = self.features.update(y, acc, u_prev)
        if x is None:                     # k = 0
            return np.zeros(3)
        self.history.append(x)
        s = x[-3:]
        if len(self.history) <= HISTORY:  # k = 1,…,15
            return s.copy()
        z = features27(x, self.history[-6], self.history[-16])
        if self._predict is None:
            self.prepare()
        self.correction = np.asarray(self._predict((z - self.w['mean']) / self.w['std']), float)
        if self.correction.shape != (3,) or not np.isfinite(self.correction).all():
            raise ValueError('网络应返回三个有限数，形状为 (3,)。')
        self.active = True
        return s + self.correction
