"""十六门矩形赛道三维轨迹规划：全局最小加加速度 QP、三层塔门折返与矩形框避让。"""

import numpy as np

from arena import START, axes, unit

RECT_CLEAR_T = 0.81   # 横向净空半宽 1.00 - 0.19
RECT_CLEAR_U = 0.71   # 竖向净空半高 0.90 - 0.19
UAV_RADIUS = 0.19

# 矩形门 4 根边框在门局部系 (n, t, u) 中的中心坐标与半尺寸，与 arena.py 保持一致
GATE_BARS = (
    (-1.06, 0.0, 0.04, 0.06, 1.02),
    (1.06, 0.0, 0.04, 0.06, 1.02),
    (0.0, -0.96, 0.04, 1.00, 0.06),
    (0.0, 0.96, 0.04, 1.00, 0.06),
)


def eval_poly(coeffs, t):
    n_c = coeffs.shape[0]
    scalar = np.ndim(t) == 0
    ts = np.atleast_1d(np.asarray(t, float))
    m, d = len(ts), coeffs.shape[1]

    pows = np.vstack([ts**k for k in range(n_c)])
    p = pows.T @ coeffs
    v = np.zeros((m, d))
    a = np.zeros((m, d))
    j = np.zeros((m, d))
    for k in range(1, n_c):
        v += k * (ts ** (k - 1))[:, None] * coeffs[k][None, :]
    for k in range(2, n_c):
        a += k * (k - 1) * (ts ** (k - 2))[:, None] * coeffs[k][None, :]
    for k in range(3, n_c):
        j += k * (k - 1) * (k - 2) * (ts ** (k - 3))[:, None] * coeffs[k][None, :]
    if scalar:
        return p[0], v[0], a[0], j[0]
    return p, v, a, j


def rect_gate_frame_clearance(pts, center, n, t_ax, u_ax):
    """计算点集到单扇矩形门 4 根边框长方体实体的最小 3D 表面净空（已扣机体球半径）。"""
    rel = pts - center[None, :]
    dn = rel @ n
    dt = rel @ t_ax
    du = rel @ u_ax
    min_clr = np.full(len(pts), 1e9)
    for bt, bu, hn, ht, hu in GATE_BARS:
        qn = np.maximum(0.0, np.abs(dn) - hn)
        qt = np.maximum(0.0, np.abs(dt - bt) - ht)
        qu = np.maximum(0.0, np.abs(du - bu) - hu)
        dist = np.sqrt(qn * qn + qt * qt + qu * qu) - UAV_RADIUS
        min_clr = np.minimum(min_clr, dist)
    return min_clr


def rect_gate_slab_clearance(pts, center, n, t_ax, u_ax):
    """非相邻门按整个矩形门面外框实心板算净空，同时防擦框和错序误穿。"""
    rel = pts - center[None, :]
    dn = np.maximum(0.0, np.abs(rel @ n) - 0.04)
    dt = np.maximum(0.0, np.abs(rel @ t_ax) - 1.12)
    du = np.maximum(0.0, np.abs(rel @ u_ax) - 1.02)
    return np.sqrt(dn * dn + dt * dt + du * du) - UAV_RADIUS


class RaceTrajectory:
    """分段多项式参考轨迹。"""

    def __init__(self, coeffs_list, durations, waypoints, gate_wp_indices, gates):
        self.coeffs_list = [np.asarray(c, float) for c in coeffs_list]
        self.durations = np.asarray(durations, float)
        self.cum_times = np.concatenate([[0.0], np.cumsum(self.durations)])
        self.total_time = float(self.cum_times[-1])
        self.waypoints = np.asarray(waypoints, float)
        self.gate_wp_indices = list(gate_wp_indices)
        self.gates = np.asarray(gates, float)
        self.finish_gate_time = float(self.cum_times[self.gate_wp_indices[-1]])

    def sample(self, t):
        if t <= 0.0:
            return eval_poly(self.coeffs_list[0], 0.0)
        if t <= self.total_time + 1e-9:
            idx = int(np.searchsorted(self.cum_times, t, side="right") - 1)
            idx = min(max(idx, 0), len(self.coeffs_list) - 1)
            tau = min(max(float(t - self.cum_times[idx]), 0.0), float(self.durations[idx]))
            return eval_poly(self.coeffs_list[idx], tau)
        p_end, _, _, _ = eval_poly(self.coeffs_list[-1], self.durations[-1])
        z = np.zeros(3)
        return p_end, z, z, z

    def sample_with_snap(self, t):
        p, v, a, j = self.sample(t)
        if t <= 0.0 or t > self.total_time + 1e-9:
            return p, v, a, j, np.zeros(3)
        idx = int(np.searchsorted(self.cum_times, t, side="right") - 1)
        idx = min(max(idx, 0), len(self.coeffs_list) - 1)
        tau = min(max(float(t - self.cum_times[idx]), 0.0), float(self.durations[idx]))
        c = self.coeffs_list[idx]
        s = np.zeros(3)
        for k in range(4, c.shape[0]):
            s += k * (k - 1) * (k - 2) * (k - 3) * (tau ** (k - 4)) * c[k]
        return p, v, a, j, s


def _min_deriv_mats(T, order=5, deriv_obj=3):
    n_c = order + 1
    half = n_c // 2
    Q = np.zeros((n_c, n_c))
    for i in range(deriv_obj, n_c):
        ci = 1.0
        for d in range(deriv_obj):
            ci *= (i - d)
        for j in range(deriv_obj, n_c):
            cj = 1.0
            for d in range(deriv_obj):
                cj *= (j - d)
            Q[i, j] = (ci * cj) / (i + j - 2 * deriv_obj + 1)
    Q /= T ** (2 * deriv_obj - 1)

    A = np.zeros((n_c, n_c))
    for r in range(half):
        fact = 1.0
        for d in range(r):
            fact *= (r - d)
        A[r, r] = fact / (T**r)
        for i in range(r, n_c):
            coef = 1.0
            for d in range(r):
                coef *= (i - d)
            A[half + r, i] = coef / (T**r)
    return Q, A


def solve_min_jerk_qp(waypoints, durations, fixed_vel_map=None):
    wps = np.asarray(waypoints, float)
    Ts = np.asarray(durations, float)
    M = len(Ts)
    n_c, half = 6, 3
    n_nodes = M + 1
    n_total = n_nodes * half
    H = np.zeros((n_total, n_total))
    A_inv_list = []

    for m in range(M):
        Qm, Am = _min_deriv_mats(float(Ts[m]), order=5, deriv_obj=3)
        Am_inv = np.linalg.solve(Am, np.eye(n_c))
        A_inv_list.append(Am_inv)
        Rm = Am_inv.T @ Qm @ Am_inv
        idx = list(range(m * half, (m + 1) * half)) + list(range((m + 1) * half, (m + 2) * half))
        H[np.ix_(idx, idx)] += Rm
    H = 0.5 * (H + H.T)

    fixed_vel_map = {} if fixed_vel_map is None else fixed_vel_map
    fixed_idx, fixed_vals = [], []
    zero = np.zeros(3)
    for k in range(n_nodes):
        fixed_idx.append(k * half)
        fixed_vals.append(wps[k])
        if k == 0 or k == n_nodes - 1:
            fixed_idx.extend([k * half + 1, k * half + 2])
            fixed_vals.extend([zero, zero])
        elif k in fixed_vel_map:
            fixed_idx.append(k * half + 1)
            fixed_vals.append(np.asarray(fixed_vel_map[k], float))

    fixed_set = set(fixed_idx)
    free_idx = [i for i in range(n_total) if i not in fixed_set]
    d_F = np.asarray(fixed_vals, float)
    d_all = np.zeros((n_total, 3))
    d_all[fixed_idx] = d_F

    if free_idx:
        R_PP = H[np.ix_(free_idx, free_idx)]
        R_PF = H[np.ix_(free_idx, fixed_idx)]
        reg = 1e-11 * max(1.0, float(np.max(np.diag(R_PP))))
        d_all[free_idx] = np.linalg.solve(R_PP + reg * np.eye(len(free_idx)), -R_PF @ d_F)

    coeffs = []
    for m in range(M):
        idx = list(range(m * half, (m + 1) * half)) + list(range((m + 1) * half, (m + 2) * half))
        c_norm = A_inv_list[m] @ d_all[idx]
        scales = np.array([float(Ts[m]) ** k for k in range(n_c)], float)[:, None]
        coeffs.append(c_norm / scales)
    return coeffs


def _compute_pass_points(gates, max_offset=0.14):
    """在矩形门净空内部留足风扰裕度，仅沿弯道内侧做小幅切弯。"""
    centers = gates[:, :3].copy()
    normals, tangents, ups = axes(gates)
    n_g = len(gates)
    pass_pts = centers.copy()
    if max_offset <= 1e-6:
        return pass_pts

    for i in range(n_g):
        p_prev = START if i == 0 else centers[i - 1]
        p_cur = centers[i]
        d_in = unit(p_cur - p_prev)
        d_out = unit(centers[i + 1] - p_cur) if i < n_g - 1 else normals[i]
        bisect = d_out - d_in
        if i < n_g - 1 and (normals[i] @ normals[i + 1]) < -0.25:
            bisect = unit(centers[i + 1] - p_cur)
        elif i > 0 and (normals[i - 1] @ normals[i]) < -0.25:
            bisect = unit(centers[i - 1] - p_cur)

        a_proj = float(bisect @ tangents[i])
        b_proj = float(bisect @ ups[i])
        norm_ab = float(np.hypot(a_proj, b_proj))
        if norm_ab > 0.08:
            scale = min(1.0, norm_ab / 0.85) * max_offset
            alpha = np.clip((a_proj / norm_ab) * scale, -0.22, 0.22)
            beta = np.clip((b_proj / norm_ab) * scale, -0.18, 0.18)
            pt = p_cur + alpha * tangents[i] + beta * ups[i]
            if pt[2] < 1.15:
                pt = p_cur + alpha * tangents[i]
            pass_pts[i] = pt
    return pass_pts


def _insert_guides(pass_pts, gates, ext_dist=3.0):
    """为三层塔门等反向段和急转弯自动插入外侧引导点。"""
    normals, _, _ = axes(gates)
    wps = [START.copy()]
    gate_wp_idx = []

    for i in range(len(gates)):
        if i > 0:
            prev_n, cur_n = normals[i - 1], normals[i]
            chord = pass_pts[i] - pass_pts[i - 1]
            chord_dir = unit(chord)
            # 反向折返（如 G6->G7->G8 三层塔门）或大角度回头
            if (prev_n @ cur_n) < -0.25 or (prev_n @ chord_dir) < 0.15:
                out_dir = unit(prev_n - cur_n) if np.linalg.norm(prev_n - cur_n) > 1e-6 else prev_n
                mid = 0.5 * (pass_pts[i - 1] + pass_pts[i])
                guide = mid + ext_dist * out_dir
                guide[2] = max(1.1, guide[2])
                wps.append(guide)
            elif (prev_n @ cur_n) < 0.35 and np.linalg.norm(chord) > 4.0:
                # 大偏航俯冲/爬升过渡（如 G13->G14），在前后法向交汇处补一平滑过渡点
                mid = 0.5 * (pass_pts[i - 1] + pass_pts[i]) + 0.9 * (prev_n - cur_n)
                mid[2] = max(1.2, mid[2])
                wps.append(mid)
        gate_wp_idx.append(len(wps))
        wps.append(pass_pts[i].copy())

    return np.asarray(wps, float), gate_wp_idx


def _check_rect_conflicts(coeffs_list, durations, gate_wp_idx, gates, min_nonadj=0.35, min_adj=0.28):
    centers = gates[:, :3]
    normals, tangents, ups = axes(gates)
    gate_by_wp = {wi: gi for gi, wi in enumerate(gate_wp_idx)}
    conflicts = []

    for m, (c, T) in enumerate(zip(coeffs_list, durations)):
        ts = np.linspace(0.0, float(T), max(22, int(np.ceil(T / 0.02)) + 1))
        P, _, _, _ = eval_poly(c, ts)
        adj = set()
        if m in gate_by_wp:
            adj.add(gate_by_wp[m])
        if (m + 1) in gate_by_wp:
            adj.add(gate_by_wp[m + 1])

        for gi in range(len(gates)):
            if gi not in adj:
                clr = rect_gate_slab_clearance(P, centers[gi], normals[gi], tangents[gi], ups[gi])
                k_min = int(np.argmin(clr))
                if float(clr[k_min]) < min_nonadj:
                    conflicts.append((m, gi, float(clr[k_min]), P[k_min].copy()))
            else:
                clr = rect_gate_frame_clearance(P, centers[gi], normals[gi], tangents[gi], ups[gi])
                k_min = int(np.argmin(clr))
                if float(clr[k_min]) < min_adj:
                    conflicts.append((m, gi, float(clr[k_min]), P[k_min].copy()))
                dn = (P - centers[gi][None, :]) @ normals[gi]
                if int(np.sum((dn[:-1] < 0.0) != (dn[1:] < 0.0))) >= 2:
                    conflicts.append((m, gi, -0.5, P[len(P) // 2].copy()))
    return conflicts


def _safe_gate_vels(wps, gate_wp_idx, gates, Ts, strict_gates):
    normals, _, _ = axes(gates)
    vel_map = {}
    for gi, wi in enumerate(gate_wp_idx):
        n_g = normals[gi]
        if wi in strict_gates:
            spd = 3.2 if gates[gi, 2] < 1.55 else 3.8
            vel_map[wi] = spd * n_g
            continue
        v_in = (wps[wi] - wps[wi - 1]) / max(float(Ts[wi - 1]), 0.25)
        spd_in = float(np.linalg.norm(v_in))
        if wi < len(wps) - 1:
            v_out = (wps[wi + 1] - wps[wi]) / max(float(Ts[wi]), 0.25)
            spd_out = float(np.linalg.norm(v_out))
            d_in, d_out = unit(v_in), unit(v_out)
            v_dir = unit(d_in + d_out) if np.linalg.norm(d_in + d_out) > 1e-4 else n_g
            turn_cos = float(np.clip(d_in @ d_out, -1.0, 1.0))
            spd = float(np.clip(0.5 * (spd_in + spd_out) * (0.65 + 0.35 * max(0.0, turn_cos)), 2.2, 6.8))
        else:
            v_dir = unit(v_in) if spd_in > 1e-6 else n_g
            spd = float(np.clip(spd_in, 2.5, 6.8))

        cos_a = float(v_dir @ n_g)
        min_cos = float(np.cos(np.deg2rad(28.0)))
        if cos_a < min_cos:
            v_perp = v_dir - cos_a * n_g
            n_perp = float(np.linalg.norm(v_perp))
            sin_lim = float(np.sin(np.deg2rad(28.0)))
            v_dir = min_cos * n_g + sin_lim * (v_perp / n_perp) if n_perp > 1e-6 else n_g
        vel_map[wi] = spd * v_dir
    return vel_map


def plan_race_trajectory(
    gates,
    max_offset=0.10,
    ext_dist=2.8,
    v_max_lim=5.8,
    acc_xy_lim=3.9,
    acc_z_up_lim=4.2,
    acc_z_dn_lim=3.2,
    jerk_lim=15.0,
    tau_lead_budget=0.15,
    eff_xy_lim=4.6,
    eff_z_up_lim=4.8,
    eff_z_dn_lim=3.7,
    post_finish_dist=3.8,
    use_coord_opt=True,
):
    """按本场 16 门准确几何生成留有风扰控制裕度的平滑竞速轨迹。"""
    gates = np.asarray(gates, float)
    normals, _, _ = axes(gates)
    pass_pts = _compute_pass_points(gates, max_offset=max_offset)
    wps, gate_wp_idx = _insert_guides(pass_pts, gates, ext_dist=ext_dist)

    if post_finish_dist > 0.1:
        p_after = pass_pts[-1] + post_finish_dist * normals[-1]
        p_after[2] = max(1.0, p_after[2])
        wps = np.vstack([wps, p_after[None, :]])

    def solve_times(cur_wps, cur_gwi, fixed_vel, strict_vel):
        M = len(cur_wps) - 1
        seg_lens = np.linalg.norm(np.diff(cur_wps, axis=0), axis=1)
        Ts = np.maximum(0.45, seg_lens / 4.6)
        for m in range(M):
            pen = 1.0
            if m > 0:
                c1 = float(unit(cur_wps[m] - cur_wps[m - 1]) @ unit(cur_wps[m + 1] - cur_wps[m]))
                pen = max(pen, 1.0 + 0.35 * max(0.0, 1.0 - c1))
            if m < M - 1:
                c2 = float(unit(cur_wps[m + 1] - cur_wps[m]) @ unit(cur_wps[m + 2] - cur_wps[m + 1]))
                pen = max(pen, 1.0 + 0.35 * max(0.0, 1.0 - c2))
            Ts[m] *= pen
        Ts[0] = max(0.95, float(np.sqrt(2.0 * seg_lens[0] / 3.4)))

        coeffs = None
        for it in range(18):
            fvel = {}
            if fixed_vel:
                all_v = _safe_gate_vels(cur_wps, cur_gwi, gates, Ts, strict_vel)
                fvel = {wi: all_v[wi] for wi in fixed_vel if wi in all_v}
            coeffs = solve_min_jerk_qp(cur_wps, Ts, fixed_vel_map=fvel)
            ratios = np.ones(M)
            for m in range(M):
                ts_local = np.linspace(0.0, Ts[m], max(14, int(np.ceil(Ts[m] / 0.035)) + 1))
                _, V, A, J = eval_poly(coeffs[m], ts_local)
                U = A + tau_lead_budget * J
                ratios[m] = max(
                    (float(np.max(np.linalg.norm(V, axis=1))) / v_max_lim) ** 2.0,
                    float(np.max(np.abs(A[:, 0]))) / acc_xy_lim,
                    float(np.max(np.abs(A[:, 1]))) / acc_xy_lim,
                    max(0.0, float(np.max(A[:, 2]))) / acc_z_up_lim,
                    max(0.0, -float(np.min(A[:, 2]))) / acc_z_dn_lim,
                    (float(np.max(np.linalg.norm(J, axis=1))) / jerk_lim) ** (2.0 / 3.0),
                    float(np.max(np.abs(U[:, 0]))) / eff_xy_lim,
                    float(np.max(np.abs(U[:, 1]))) / eff_xy_lim,
                    max(0.0, float(np.max(U[:, 2]))) / eff_z_up_lim,
                    max(0.0, -float(np.min(U[:, 2]))) / eff_z_dn_lim,
                    0.35,
                )
            if it < 14:
                step_exp = 0.38 if it < 8 else 0.26
                Ts = np.maximum(0.32, Ts * np.clip(ratios**step_exp, 0.78, 1.28))
            else:
                over = np.maximum(1.0, ratios)
                if np.max(over) <= 1.005:
                    break
                Ts = Ts * (over**0.52)

        fvel = {}
        if fixed_vel:
            all_v = _safe_gate_vels(cur_wps, cur_gwi, gates, Ts, strict_vel)
            fvel = {wi: all_v[wi] for wi in fixed_vel if wi in all_v}
        coeffs = solve_min_jerk_qp(cur_wps, Ts, fixed_vel_map=fvel)
        return coeffs, Ts

    def coord_refine(cur_wps, cur_gwi, Ts_init, fixed_vel, strict_vel):
        Ts = Ts_init.copy()
        M = len(Ts)
        race_end = cur_gwi[-1]

        def eval_T(T_vec):
            fvel = {}
            if fixed_vel:
                all_v = _safe_gate_vels(cur_wps, cur_gwi, gates, T_vec, strict_vel)
                fvel = {wi: all_v[wi] for wi in fixed_vel if wi in all_v}
            c_list = solve_min_jerk_qp(cur_wps, T_vec, fixed_vel_map=fvel)
            max_ov = 0.0
            for m in range(M):
                P, V, A, J = eval_poly(c_list[m], np.linspace(0.0, float(T_vec[m]), 14))
                U = A + tau_lead_budget * J
                ov = max(
                    float(np.max(np.linalg.norm(V, axis=1))) / v_max_lim,
                    float(np.max(np.abs(A[:, 0]))) / acc_xy_lim,
                    float(np.max(np.abs(A[:, 1]))) / acc_xy_lim,
                    max(0.0, float(np.max(A[:, 2]))) / acc_z_up_lim,
                    max(0.0, -float(np.min(A[:, 2]))) / acc_z_dn_lim,
                    float(np.max(np.abs(U[:, 0]))) / eff_xy_lim,
                    float(np.max(np.abs(U[:, 1]))) / eff_xy_lim,
                    max(0.0, float(np.max(U[:, 2]))) / eff_z_up_lim,
                    max(0.0, -float(np.min(U[:, 2]))) / eff_z_dn_lim,
                    float(np.max(np.linalg.norm(J, axis=1))) / jerk_lim,
                )
                if float(np.min(P[:, 2])) < 0.72:
                    ov = max(ov, 2.0)
                if ov > max_ov:
                    max_ov = ov
            t_fin = float(np.sum(T_vec[:race_end]))
            pen = 0.0 if max_ov <= 1.0 else 50.0 * (max_ov - 1.0) ** 2 + 6.0 * (max_ov - 1.0)
            return t_fin + pen, c_list

        best_cost, best_c = eval_T(Ts)
        for frac in (0.12, 0.06, 0.03):
            for _ in range(2):
                improved = False
                cand = np.maximum(0.32, Ts * (1.0 - frac))
                val, cp = eval_T(cand)
                if val < best_cost - 5e-4:
                    Ts, best_cost, best_c = cand, val, cp
                    improved = True
                for m in range(M):
                    for mult in (1.0 - frac, 1.0 + frac):
                        cand = Ts.copy()
                        cand[m] = max(0.32, cand[m] * mult)
                        val, cp = eval_T(cand)
                        if val < best_cost - 5e-4:
                            Ts, best_cost, best_c = cand, val, cp
                            improved = True
                            break
                if not improved:
                    break
        return best_c, Ts

    cur_wps = wps.copy()
    cur_gwi = list(gate_wp_idx)
    fixed_vel = set()
    strict_vel = set()
    avoid_wp = {}

    # 俯仰斜门（如 G11、G13、G14）与低空拉平门（如 G12）提前锁定过门方向
    for gi, wi in enumerate(cur_gwi):
        if abs(float(gates[gi, 4])) >= 15.0 or float(gates[gi, 2]) <= 1.45:
            fixed_vel.add(wi)

    coeffs, Ts = solve_times(cur_wps, cur_gwi, fixed_vel, strict_vel)
    if use_coord_opt:
        coeffs, Ts = coord_refine(cur_wps, cur_gwi, Ts, fixed_vel, strict_vel)
    traj = RaceTrajectory(coeffs, Ts, cur_wps, cur_gwi, gates)

    for _repair in range(10):
        rerun = False
        for gi, wi in enumerate(cur_gwi):
            _, vg, _, _ = traj.sample(float(traj.cum_times[wi]))
            v_norm = float(np.linalg.norm(vg))
            vn = float(normals[gi] @ vg)
            if vn < 1.2 or (v_norm > 1e-6 and vn / v_norm < 0.80):
                if wi not in fixed_vel:
                    fixed_vel.add(wi)
                    rerun = True
                elif wi not in strict_vel:
                    strict_vel.add(wi)
                    rerun = True

        gate_by_wp = {wi: gi for gi, wi in enumerate(cur_gwi)}
        floor_fixed = False
        for seg_m, (cm, Tm) in enumerate(zip(coeffs, Ts)):
            Pf, _, _, _ = eval_poly(cm, np.linspace(0.0, float(Tm), max(16, int(np.ceil(Tm / 0.03)) + 1)))
            if float(np.min(Pf[:, 2])) < 0.72:
                added = False
                for cw in (seg_m, seg_m + 1):
                    if cw in gate_by_wp and cw not in strict_vel:
                        fixed_vel.add(cw)
                        strict_vel.add(cw)
                        added = True
                if not added:
                    k_low = int(np.argmin(Pf[:, 2]))
                    lift = Pf[k_low].copy()
                    lift[2] = max(1.10, float(min(cur_wps[seg_m, 2], cur_wps[seg_m + 1, 2])) - 0.02)
                    ins = seg_m + 1
                    cur_wps = np.vstack([cur_wps[:ins], lift[None, :], cur_wps[ins:]])
                    cur_gwi = [w + 1 if w >= ins else w for w in cur_gwi]
                    fixed_vel = {w + 1 if w >= ins else w for w in fixed_vel}
                    strict_vel = {w + 1 if w >= ins else w for w in strict_vel}
                    avoid_wp = {k: (v + 1 if v >= ins else v) for k, v in avoid_wp.items()}
                rerun = True
                floor_fixed = True
                break

        conflicts = [] if floor_fixed else _check_rect_conflicts(coeffs, Ts, cur_gwi, gates)
        for seg_m, gi, clr, worst_pt in conflicts:
            if gi in (gate_by_wp.get(seg_m, -1), gate_by_wp.get(seg_m + 1, -1)):
                wi = cur_gwi[gi]
                if wi not in fixed_vel:
                    fixed_vel.add(wi)
                    rerun = True
                elif wi not in strict_vel:
                    cur_wps[wi] = gates[gi, :3].copy()
                    strict_vel.add(wi)
                    rerun = True
                else:
                    pre = gates[gi, :3] - 0.95 * normals[gi]
                    pre[2] = max(0.95, pre[2])
                    if np.linalg.norm(cur_wps[wi - 1] - pre) > 0.45:
                        ins = wi
                        cur_wps = np.vstack([cur_wps[:ins], pre[None, :], cur_wps[ins:]])
                        cur_gwi = [w + 1 if w >= ins else w for w in cur_gwi]
                        fixed_vel = {w + 1 if w >= ins else w for w in fixed_vel}
                        strict_vel = {w + 1 if w >= ins else w for w in strict_vel}
                        avoid_wp = {k: (v + 1 if v >= ins else v) for k, v in avoid_wp.items()}
                        rerun = True
                if rerun:
                    break
            else:
                c_g, n_g = gates[gi, :3], normals[gi]
                rel = worst_pt - c_g
                d_par = float(rel @ n_g)
                rel_perp = rel - d_par * n_g
                r_perp = float(np.linalg.norm(rel_perp))
                push = (rel_perp / r_perp) if r_perp > 1e-4 else np.array([0.0, 0.0, 1.0])
                cand_rad = c_g + d_par * n_g + max(1.85, r_perp + 0.65) * push
                cand_rad[2] = max(1.0, cand_rad[2])
                cand_over = c_g + np.array([0.0, 0.0, 1.85])
                mid = 0.5 * (cur_wps[seg_m] + cur_wps[seg_m + 1])
                safe_pt = min([cand_rad, cand_over], key=lambda pt: float(np.linalg.norm(pt - mid)))

                if gi in avoid_wp:
                    aw = avoid_wp[gi]
                    cur_wps[aw] = 0.5 * (cur_wps[aw] + safe_pt) + 0.30 * push
                    cur_wps[aw, 2] = max(1.0, cur_wps[aw, 2])
                else:
                    ins = seg_m + 1
                    cur_wps = np.vstack([cur_wps[:ins], safe_pt[None, :], cur_wps[ins:]])
                    cur_gwi = [w + 1 if w >= ins else w for w in cur_gwi]
                    fixed_vel = {w + 1 if w >= ins else w for w in fixed_vel}
                    strict_vel = {w + 1 if w >= ins else w for w in strict_vel}
                    avoid_wp = {k: (v + 1 if v >= ins else v) for k, v in avoid_wp.items()}
                    avoid_wp[gi] = ins
                rerun = True
                break

        if not rerun:
            break
        coeffs, Ts = solve_times(cur_wps, cur_gwi, fixed_vel, strict_vel)
        if use_coord_opt and _repair <= 2:
            coeffs, Ts = coord_refine(cur_wps, cur_gwi, Ts, fixed_vel, strict_vel)
        traj = RaceTrajectory(coeffs, Ts, cur_wps, cur_gwi, gates)

    return RaceTrajectory(coeffs, Ts, cur_wps, cur_gwi, gates)
