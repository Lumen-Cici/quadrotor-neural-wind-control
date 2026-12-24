<div align="center">

<h1>Quadrotor Neural Wind-Disturbance Rejection &amp; Autonomous Gate Racing</h1>

<p>
  <a href="https://github.com/Lumen-Cici/quadrotor-neural-wind-control/actions/workflows/ci.yml"><img src="https://github.com/Lumen-Cici/quadrotor-neural-wind-control/actions/workflows/ci.yml/badge.svg" alt="CI"/></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"/></a>
  <a href="https://mujoco.org/"><img src="https://img.shields.io/badge/Simulator-MuJoCo%204.0-EA580C" alt="MuJoCo 4.0"/></a>
  <img src="https://img.shields.io/badge/Neural%20Net-Pure%20NumPy%20%2F%20OpenCL-10B981" alt="Pure NumPy NN"/>
  <img src="https://img.shields.io/badge/Official%20Race-13%2F13%20(100%25)-22C55E" alt="13/13 Finish"/>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-F59E0B" alt="MIT License"/></a>
  <a href="https://github.com/Lumen-Cici/quadrotor-neural-wind-control/stargazers"><img src="https://img.shields.io/github/stars/Lumen-Cici/quadrotor-neural-wind-control?style=flat&color=38BDF8" alt="GitHub Stars"/></a>
</p>

<p>
  <b>English</b> · <a href="./README.md">简体中文</a> · <a href="./CHANGELOG.md">Changelog</a> · <a href="https://github.com/Lumen-Cici/quadrotor-autonomous-racing">Part 1: 9D DOB-KF Racing</a>
</p>

</div>

A **MuJoCo 6-DOF** autonomous quadrotor racing and wind-disturbance rejection stack featuring **pure-NumPy neural aerodynamic disturbance prediction**, **decoupled LQR + inverse-dynamics feedforward tracking**, **Minimum-Jerk 16-gate 3D trajectory planning**, and **anti-saturation online time-scaling**—running strictly causally from noisy multi-rate onboard measurements (25 Hz drop-prone position + 50 Hz accelerometer, no wind sensor).

### Highlights
- **13 / 13 (100%) official race completion** across 3 standard + 10 randomized wind/course trials (all 16 rectangular gates cleared).
- **26.17 s** best standard lap time (**24.42 s** fastest randomized lap).
- **63.6%–77.3% tracking RMSE reduction** under variable winds: on unseen generalization seed `61001`, tracking RMSE drops from `0.2083 m` (no compensation) to **`0.0472 m`**, and peak error drops from `0.4623 m` to **`0.0934 m`**.

![Formal Race 3D Trajectory](./figures/fig5_2_race_3d.png)

---

## Key Components

![Closed-Loop Control Architecture](./figures/fig1_1_aero_architecture.png)

1. **Multi-Rate Causal State Estimation (`src/kf.py`)**: 6-DOF discrete Kalman filter (50 Hz accelerometer prediction + 25 Hz Joseph-form position update robust to ~10% dropouts).
2. **5-Step Lookahead Neural Wind Predictor (`train.py`, `train_data.py`)**:
   - 27-D causal history features predicting 3-axis aerodynamic disturbance `h = 5` steps (100 ms) ahead.
   - Trained with **dihedral $D_4$ equivariance augmentation** (90° horizontal rotations × reflections), **2-round closed-loop DAgger** (200 flights / 94,800 samples across multi-maneuver trajectories and calm/variable/fast winds), **gust-weighted Huber loss**, EMA smoothing, and **5-model $D_4$-TTA ensemble knowledge distillation** (`kd_alpha = 0.5`).
3. **Decoupled Tracking & Wind Compensation (`src/tracker.py`)**: Discrete LQR + horizontal $SO(3)$ inner-loop inverse-dynamics feedforward (`jerk` + `snap`) + axis-decoupled compensation (horizontal lead feedforward for attitude lag; vertical first-order low-pass alignment for direct thrust).
4. **16-Gate 3D Minimum-Jerk QP Planner & Anti-Saturation Time-Scaling (`src/planner.py`, `src/pilot.py`)**: Automatic reversal guides for stacked 3-tier tower gates (G6–G8), 3D rectangular gate-frame collision checks/repairs, and online reference clock scaling $\dot{\tau} \in [0.45, 1.0]$ under strong gust saturation.

---

## Benchmark Results

### Controlled Ablation (Variable Wind & Unseen Seed `61001`)

| Group | Architecture | Params | Val RMSE ($\text{m/s}^2$) | `trial` RMSE (m) | `trial` Peak (m) | Unseen `61001` `trial` RMSE (m) | Unseen `61001` `fast` RMSE (m) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A (No Comp)** | — | 0 | — | 0.1233 | 0.2872 | 0.2083 | 0.0669 |
| **B (Filter)** | Causal (`h=1`) | 0 | — | 0.0521 | 0.0986 | 0.0540 | 0.0517 |
| **C (Teacher)** | `8` | 251 | — | 0.0488 | 0.0815 | 0.0493 | 0.0491 |
| **D1–D5** | `16`..`40x20` | 499–2,003 | 0.1817–0.1698 | 0.0456–0.0448 | 0.0805–0.0804 | 0.0474–0.0467 | 0.0483–0.0477 |
| **D6 (Selected)** | **`80x40`** | **5,603** | **0.1655** | **0.0448** | **0.0804** | **0.0472** | **0.0480** |

---

## Quick Start

```bash
git clone https://github.com/Lumen-Cici/quadrotor-neural-wind-control.git
cd quadrotor-neural-wind-control

python -m venv .venv
pip install -r requirements.txt

# 1. Verify simulator & gate geometry
python verify.py

# 2. Run 13 official races with pretrained weights/student.npz (80x40)
python run.py official

# 3. Render 3D replay video directly from bundled results/trajectories/
python replay.py --results results --run T3 --output race_T3.mp4

# 4. (Optional) Retrain all 6 models & run full ablations
python train.py --widths 16 32 20x18 64 40x20 80x40
python experiments.py
python experiments.py --test-seed 61001
```

---

## Companion Series

- **Part 1 — [quadrotor-autonomous-racing](https://github.com/Lumen-Cici/quadrotor-autonomous-racing)**: MuJoCo 3D ring racing with multi-rate 9D DOB-KF, apex-cutting Minimum-Jerk QP, and discrete LQR + inner-loop inverse-dynamics feedforward.
- **Part 2 — This Repository**: Extends to stochastic wind fields & 16-gate stacked-tower racing with $D_4$-equivariant DAgger + ensemble-distilled neural wind prediction and anti-saturation online time-scaling.

---

## License

[MIT](./LICENSE) — If you found the architecture or ablation study useful, consider giving it a ⭐!
