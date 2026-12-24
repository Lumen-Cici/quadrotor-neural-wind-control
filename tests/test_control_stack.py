#!/usr/bin/env python3
"""Lightweight NumPy-only CI tests for the quadrotor control, planner, weights, and platform hashes."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.kf import StateKalmanFilter  # noqa: E402
from src.tracker import TrackCompController, coupled_inner_stability_1d  # noqa: E402

try:
    import mujoco  # noqa: F401
    from estimator import forward  # noqa: E402
    from src.pilot import Pilot  # noqa: E402
    from src.planner import plan_race_trajectory  # noqa: E402

    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False


class TestQuadrotorControlStack(unittest.TestCase):
    def test_platform_json_hashes_match(self) -> None:
        plat = json.loads((REPO_DIR / "platform.json").read_text(encoding="utf-8-sig"))
        for rel, expected in plat.items():
            actual = hashlib.sha256((REPO_DIR / rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, f"SHA-256 mismatch for {rel}")

    def test_kalman_filter_and_dropout_resilience(self) -> None:
        kf = StateKalmanFilter(ts=0.02)
        p, v = kf.update(np.array([0.0, 0.0, 1.5]), np.zeros(3))
        self.assertEqual(p.shape, (3,))
        self.assertEqual(v.shape, (3,))
        # Simulate position dropout (y=None) with nonzero acceleration
        p2, v2 = kf.update(None, np.array([1.0, 0.0, 0.0]))
        self.assertTrue(np.isfinite(p2).all() and np.isfinite(v2).all())
        self.assertGreater(v2[0], 0.0)

    def test_coupled_inner_loop_stability(self) -> None:
        params = json.loads((REPO_DIR / "config" / "parameters.yaml").read_text(encoding="utf-8-sig"))
        ctrl = TrackCompController(
            ts=0.02,
            q_pos_xy=params["q_pos_xy"],
            q_vel_xy=params["q_vel_xy"],
            r_xy=params["r_xy"],
            q_pos_z=params["q_pos_z"],
            q_vel_z=params["q_vel_z"],
            r_z=params["r_z"],
        )
        _, rho_xy = coupled_inner_stability_1d(0.02, ctrl.kp[0], ctrl.kv[0])
        self.assertLess(rho_xy, 1.0, f"Coupled XY inner-loop spectral radius unstable: {rho_xy}")

    @unittest.skipUnless(HAS_MUJOCO, "Requires mujoco package")
    def test_pretrained_student_weights_forward_pass(self) -> None:
        w = dict(np.load(REPO_DIR / "weights" / "student.npz"))
        x = np.zeros((4, 27), dtype=float)
        y, _ = forward(x, w)
        self.assertEqual(y.shape, (4, 3))
        self.assertTrue(np.isfinite(y).all())

    @unittest.skipUnless(HAS_MUJOCO, "Requires mujoco package")
    def test_16_gate_planner_and_pilot_step(self) -> None:
        map_data = json.loads((REPO_DIR / "config" / "map.json").read_text(encoding="utf-8-sig"))
        gates = np.asarray(map_data["gates"] if isinstance(map_data, dict) else map_data, dtype=float)
        self.assertEqual(gates.shape, (16, 5))
        params = json.loads((REPO_DIR / "config" / "parameters.yaml").read_text(encoding="utf-8-sig"))

        traj = plan_race_trajectory(gates, use_coord_opt=False)
        self.assertGreater(traj.finish_gate_time, 10.0)
        p, v, a, j, s = traj.sample_with_snap(1.0)
        for arr in (p, v, a, j, s):
            self.assertEqual(arr.shape, (3,))
            self.assertTrue(np.isfinite(arr).all())

        pilot = Pilot(gates, params)
        u = pilot.step(0.0, 0, np.array([0.0, 0.0, 1.5]), np.zeros(3), np.array([0.5, -0.3, 0.2]))
        self.assertEqual(u.shape, (3,))
        self.assertTrue(np.isfinite(u).all())


if __name__ == "__main__":
    unittest.main()
