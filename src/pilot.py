"""学生算法入口：状态估计、十六门轨迹规划、抗饱和参考时间缩放与解耦扰动补偿。"""

import numpy as np

from src.kf import StateKalmanFilter
from src.planner import plan_race_trajectory
from src.tracker import TrackCompController


class Pilot:
    def __init__(self, gates, params):
        self.gates = np.asarray(gates, float).copy()
        self.params = dict(params)
        self.ts = 0.02
        self.trial = None

        p = self.params
        self.kf = StateKalmanFilter(
            ts=self.ts,
            sigma_a=float(p.get("kf_sigma_a", 0.22)),
            sigma_y=float(p.get("kf_sigma_y", 0.04)),
        )
        self.ctrl = TrackCompController(
            ts=self.ts,
            q_pos_xy=float(p.get("q_pos_xy", 120.0)),
            q_vel_xy=float(p.get("q_vel_xy", 17.0)),
            r_xy=float(p.get("r_xy", 1.0)),
            q_pos_z=float(p.get("q_pos_z", 200.0)),
            q_vel_z=float(p.get("q_vel_z", 22.0)),
            r_z=float(p.get("r_z", 1.0)),
            use_inner_ff=bool(p.get("use_inner_ff", True)),
            ff_jerk_gain=float(p.get("ff_jerk_gain", 0.19)),
            ff_snap_gain=float(p.get("ff_snap_gain", 0.012)),
            comp_gain_xy=float(p.get("comp_gain_xy", 1.0)),
            comp_gain_z=float(p.get("comp_gain_z", 1.0)),
            comp_alpha_xy=float(p.get("comp_alpha_xy", 1.0)),
            comp_alpha_z=float(p.get("comp_alpha_z", 0.45)),
            comp_lead_xy=float(p.get("comp_lead_xy", 0.12)),
            comp_clip_xy=float(p.get("comp_clip_xy", 6.5)),
            comp_clip_z=float(p.get("comp_clip_z", 5.5)),
        )

        self.use_time_scale = bool(p.get("use_time_scale", True))
        self.ts_k_sat = float(p.get("ts_k_sat", 0.25))
        self.ts_k_lag = float(p.get("ts_k_lag", 0.65))
        self.ts_lag_th = float(p.get("ts_lag_th", 0.30))
        self.ts_min = float(p.get("ts_min", 0.45))

        self.traj = None
        self.u_prev = np.zeros(3)
        self._ra_hist = []
        self._t_ref = 0.0
        self._tau_dot = 1.0
        self._has_race_ref = False

        self.x = np.array([[0.0, 0.0, 1.5], [0.0, 0.0, 0.0]])
        self.ref = self.x[0].copy()
        self.comp = np.zeros(3)

    def _init_race_traj(self):
        p = self.params
        self.traj = plan_race_trajectory(
            self.gates,
            max_offset=float(p.get("max_offset", 0.14)),
            ext_dist=float(p.get("ext_dist", 2.8)),
            v_max_lim=float(p.get("v_max_lim", 7.5)),
            acc_xy_lim=float(p.get("acc_xy_lim", 5.2)),
            acc_z_up_lim=float(p.get("acc_z_up_lim", 5.0)),
            acc_z_dn_lim=float(p.get("acc_z_dn_lim", 3.8)),
            jerk_lim=float(p.get("jerk_lim", 18.5)),
            tau_lead_budget=float(p.get("tau_lead_budget", 0.15)),
            eff_xy_lim=float(p.get("eff_xy_lim", 5.8)),
            eff_z_up_lim=float(p.get("eff_z_up_lim", 5.6)),
            eff_z_dn_lim=float(p.get("eff_z_dn_lim", 4.3)),
            use_coord_opt=bool(p.get("use_coord_opt", True)),
        )

    def _causal_ref_derivs(self, ra):
        """短试验中用平台参考加速度的历史值做因果差分，估算加加速度和加加加速度。"""
        ra = np.asarray(ra, float)
        if not self._ra_hist:
            j_ref = np.zeros(3)
            s_ref = np.zeros(3)
        elif len(self._ra_hist) == 1:
            j_ref = (ra - self._ra_hist[-1]) / self.ts
            s_ref = np.zeros(3)
        else:
            j_ref = (3.0 * ra - 4.0 * self._ra_hist[-1] + self._ra_hist[-2]) / (2.0 * self.ts)
            s_ref = (ra - 2.0 * self._ra_hist[-1] + self._ra_hist[-2]) / (self.ts * self.ts)
        self._ra_hist.append(ra.copy())
        if len(self._ra_hist) > 2:
            self._ra_hist.pop(0)
        return j_ref, s_ref

    def _sample_race_ref(self, t, p_hat):
        if not self.use_time_scale:
            return self.traj.sample_with_snap(float(t))
        if not self._has_race_ref:
            self._t_ref = float(t)
            self._tau_dot = 1.0
            self._has_race_ref = True
        else:
            u_clip = np.clip(self.u_prev, [-7.0, -7.0, -5.0], [7.0, 7.0, 7.0])
            sat_exc = float(np.max(np.abs(self.u_prev - u_clip)))
            pos_lag = float(np.linalg.norm(p_hat - self.ref))
            target_rate = 1.0 - self.ts_k_sat * sat_exc - self.ts_k_lag * max(0.0, pos_lag - self.ts_lag_th)
            target_rate = float(np.clip(target_rate, self.ts_min, 1.0))
            alpha = 0.45 if target_rate < self._tau_dot else 0.12
            self._tau_dot = alpha * target_rate + (1.0 - alpha) * self._tau_dot
            self._t_ref += self.ts * self._tau_dot

        r, rv, ra, j_ref, s_ref = self.traj.sample_with_snap(self._t_ref)
        td = self._tau_dot
        if td < 0.9999:
            rv = rv * td
            ra = ra * (td * td)
            j_ref = j_ref * (td**3)
            s_ref = s_ref * (td**4)
        return r, rv, ra, j_ref, s_ref

    def step(self, t, j, y, acc, d_hat):
        p_hat, v_hat = self.kf.update(y, acc, self.u_prev)
        self.x = np.vstack([p_hat, v_hat])

        if self.trial is not None:
            r, rv, ra = self.trial
            j_ref, s_ref = self._causal_ref_derivs(ra)
        else:
            if self.traj is None:
                self._init_race_traj()
            r, rv, ra, j_ref, s_ref = self._sample_race_ref(t, p_hat)

        self.ref = np.asarray(r, float).copy()
        u0 = self.ctrl.base_command(p_hat, v_hat, r, rv, ra, j_ref, s_ref)
        self.comp = self.ctrl.compensation(d_hat)
        u = u0 + self.comp
        self.u_prev = u.copy()
        return u
