"""离散 LQR 基础跟踪控制器与横竖轴相位解耦气动扰动补偿律。"""

import numpy as np


def ab_1d(ts=0.02):
    A = np.array([[1.0, ts], [0.0, 1.0]])
    B = np.array([[0.5 * ts * ts], [ts]])
    return A, B


def solve_dlqr_1d(ts, q_p, q_v, r_u, max_iter=4000, tol=1e-12):
    A, B = ab_1d(ts)
    Q = np.diag([float(q_p), float(q_v)])
    R = np.array([[float(r_u)]])
    P = Q.copy()
    K = np.zeros((1, 2))
    for _ in range(max_iter):
        S = R + B.T @ P @ B
        K = np.linalg.solve(S, B.T @ P @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        P_next = 0.5 * (P_next + P_next.T)
        if float(np.max(np.abs(P_next - P))) < tol:
            P = P_next
            break
        P = P_next
    eigs = np.linalg.eigvals(A - B @ K)
    return K, P, eigs


def coupled_inner_stability_1d(ts, kp, kv, wn=8.086, zeta=0.8562):
    """将二阶姿态内环计入单轴闭环，按 5 步 RK4 构造 4 维转移阵并计算谱半径。"""
    substeps = 5
    dt = ts / substeps

    def step_4d(x):
        u = -kp * x[0] - kv * x[1]
        st = x.copy()
        for _ in range(substeps):
            def f(s):
                return np.array([
                    s[1],
                    s[2],
                    s[3],
                    (wn**2) * (u - s[2]) - 2.0 * zeta * wn * s[3],
                ])
            k1 = f(st)
            k2 = f(st + 0.5 * dt * k1)
            k3 = f(st + 0.5 * dt * k2)
            k4 = f(st + dt * k3)
            st = st + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return st

    Phi = np.zeros((4, 4))
    for i in range(4):
        e = np.zeros(4)
        e[i] = 1.0
        Phi[:, i] = step_4d(e)
    eigs = np.linalg.eigvals(Phi)
    return eigs, float(np.max(np.abs(eigs)))


class TrackCompController:
    """外环离散 LQR + 水平内环逆动力学前馈 + 横竖轴相位解耦扰动补偿。"""

    def __init__(
        self,
        ts=0.02,
        q_pos_xy=120.0,
        q_vel_xy=17.0,
        r_xy=1.0,
        q_pos_z=200.0,
        q_vel_z=22.0,
        r_z=1.0,
        use_inner_ff=True,
        ff_jerk_gain=0.19,
        ff_snap_gain=0.012,
        comp_gain_xy=1.0,
        comp_gain_z=1.0,
        comp_alpha_xy=1.0,
        comp_alpha_z=0.45,
        comp_lead_xy=0.12,
        comp_clip_xy=6.5,
        comp_clip_z=5.5,
    ):
        self.ts = float(ts)
        self.use_inner_ff = bool(use_inner_ff)
        self.ff_jerk_gain = float(ff_jerk_gain)
        self.ff_snap_gain = float(ff_snap_gain)
        self.comp_gain = np.array([comp_gain_xy, comp_gain_xy, comp_gain_z], float)
        self.comp_alpha_xy = float(comp_alpha_xy)
        self.comp_alpha_z = float(comp_alpha_z)
        self.comp_lead_xy = float(comp_lead_xy)
        self.comp_clip = np.array([comp_clip_xy, comp_clip_xy, comp_clip_z], float)

        K_xy, _, eigs_xy = solve_dlqr_1d(ts, q_pos_xy, q_vel_xy, r_xy)
        K_z, _, eigs_z = solve_dlqr_1d(ts, q_pos_z, q_vel_z, r_z)
        self.kp = np.array([K_xy[0, 0], K_xy[0, 0], K_z[0, 0]])
        self.kv = np.array([K_xy[0, 1], K_xy[0, 1], K_z[0, 1]])
        self.eigs_xy = eigs_xy
        self.eigs_z = eigs_z

        self._d_filt = np.zeros(3)
        self._d_prev_xy = np.zeros(2)
        self._has_d = False

    def base_command(self, p_hat, v_hat, p_ref, v_ref, a_ref, j_ref=None, s_ref=None):
        u_ff = np.asarray(a_ref, float).copy()
        if self.use_inner_ff and j_ref is not None:
            u_ff[:2] += self.ff_jerk_gain * np.asarray(j_ref[:2], float)
            if s_ref is not None:
                u_ff[:2] += self.ff_snap_gain * np.asarray(s_ref[:2], float)
        u_fb = -self.kp * (p_hat - p_ref) - self.kv * (v_hat - v_ref)
        return u_ff + u_fb

    def compensation(self, d_hat):
        if d_hat is None:
            return np.zeros(3)
        d_vec = np.asarray(d_hat, float)
        if not self._has_d:
            self._d_filt = d_vec.copy()
            self._d_prev_xy = d_vec[:2].copy()
            self._has_d = True
            d_eff = d_vec.copy()
        else:
            # 水平轴存在二阶姿态内环滞后，保留全额前馈并叠加轻量一阶超前项；
            # 竖直轴推力直达无姿态滞后，经一阶低通对齐超前相位并滤除高频量测噪声。
            self._d_filt[:2] = self.comp_alpha_xy * d_vec[:2] + (1.0 - self.comp_alpha_xy) * self._d_filt[:2]
            self._d_filt[2] = self.comp_alpha_z * d_vec[2] + (1.0 - self.comp_alpha_z) * self._d_filt[2]
            d_eff = self._d_filt.copy()
            if self.comp_lead_xy != 0.0:
                d_eff[:2] += self.comp_lead_xy * (d_vec[:2] - self._d_prev_xy)
            self._d_prev_xy = d_vec[:2].copy()
        raw = -self.comp_gain * d_eff
        return np.clip(raw, -self.comp_clip, self.comp_clip)
