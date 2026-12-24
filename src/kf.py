"""6 维离散卡尔曼状态估计器（50 Hz 加速度预测 + 25 Hz 位置更新）。"""

import numpy as np


def build_ab(ts=0.02):
    eye = np.eye(3)
    zero = np.zeros((3, 3))
    A = np.block([[eye, ts * eye], [zero, eye]])
    B = np.block([[0.5 * ts * ts * eye], [ts * eye]])
    H = np.block([eye, zero])
    return A, B, H


class StateKalmanFilter:
    """用实测净加速度做时间更新、带噪位置做 Joseph 形式量测更新。"""

    def __init__(self, ts=0.02, sigma_a=0.22, sigma_y=0.04, start_pos=None):
        self.ts = float(ts)
        self.A, self.B, self.H = build_ab(self.ts)
        self.I6 = np.eye(6)

        s2 = float(sigma_a) ** 2
        eye = np.eye(3)
        self.Q = np.block([
            [0.25 * (ts**4) * s2 * eye, 0.5 * (ts**3) * s2 * eye],
            [0.5 * (ts**3) * s2 * eye, (ts**2) * s2 * eye],
        ])
        self.R = (float(sigma_y) ** 2) * eye

        p0 = np.array([0.0, 0.0, 1.5]) if start_pos is None else np.asarray(start_pos, float).copy()
        self.x = np.concatenate([p0, np.zeros(3)])
        self.P = np.diag([0.05**2] * 3 + [0.15**2] * 3)
        self.step_count = 0

    def update(self, y, acc, u_prev=None):
        if self.step_count == 0:
            self.step_count += 1
            if y is not None:
                self.x[:3] = np.asarray(y, float)
                self.x[3:] = 0.0
                self.P = np.diag([0.04**2] * 3 + [0.12**2] * 3)
            return self.x[:3].copy(), self.x[3:].copy()

        self.step_count += 1
        if acc is not None:
            a_in = np.asarray(acc, float)
        elif u_prev is not None:
            a_in = np.clip(np.asarray(u_prev, float), [-7.0, -7.0, -5.0], [7.0, 7.0, 7.0])
        else:
            a_in = np.zeros(3)

        x_pred = self.A @ self.x + self.B @ a_in
        P_pred = self.A @ self.P @ self.A.T + self.Q

        if y is not None:
            innov = np.asarray(y, float) - self.H @ x_pred
            S = self.H @ P_pred @ self.H.T + self.R
            K = np.linalg.solve(S, self.H @ P_pred).T
            self.x = x_pred + K @ innov
            IKH = self.I6 - K @ self.H
            P_post = IKH @ P_pred @ IKH.T + K @ self.R @ K.T
            self.P = 0.5 * (P_post + P_post.T)
        else:
            self.x = x_pred
            self.P = 0.5 * (P_pred + P_pred.T)

        return self.x[:3].copy(), self.x[3:].copy()
