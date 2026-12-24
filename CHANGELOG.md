# Changelog

## [1.0.0] - 2026-12-24
### Added
- Full MuJoCo 6-DOF neural wind-disturbance rejection and 16-gate autonomous quadrotor racing stack.
- 6 pretrained student MLP weights (`16` to `80x40`) trained with $D_4$ equivariance, 2-round DAgger, gust-weighted Huber loss, and 5-model $D_4$-TTA ensemble distillation.
- Bundled 13/13 official race trajectories (`results/trajectories/`) for out-of-the-box 3D video replay (`replay.py`).
- Lightweight NumPy-only GitHub Actions CI verifying Kalman filter, coupled inner-loop LQR stability, 16-gate planner, weights forward pass, and `platform.json` hashes.
