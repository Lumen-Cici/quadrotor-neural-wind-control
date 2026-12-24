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
  <b>简体中文</b> · <a href="./README_EN.md">English</a> · <a href="./CHANGELOG.md">更新日志</a> · <a href="https://github.com/Lumen-Cici/quadrotor-autonomous-racing">前作：9D DOB-KF 自主竞速</a>
</p>

</div>

基于 **MuJoCo 6-DOF 刚体物理引擎** 与 **纯 NumPy 神经网络** 实现的**随机风场下四旋翼无人机在线气动扰动预测、抗扰跟踪控制与十六门三维自主竞速系统**。

系统在完全不依赖机载风速计、且仅使用带噪多速率传感量测（25 Hz 含丢测位置 + 50 Hz 加速度）的严格因果条件下，实现：
- **13 / 13 正式赛 100% 完赛**（标准赛 3/3 + 随机化变化赛 10/10，全部精准穿越 16 道矩形门）；
- **标准赛最快圈速 `26.17 s`**（变化赛最快 `24.42 s`）；
- **随机变风下跟踪误差降低 `63.6%`～`77.3%`**（未见新风场种子 `61001` 下，位置 RMSE 由无补偿基线 `0.2083 m` 降至 **`0.0472 m`**，峰值误差由 `0.4623 m` 降至 **`0.0934 m`**）。

![Formal Race 3D Trajectory](./figures/fig5_2_race_3d.png)

---

## 核心方法

![Closed-Loop Control Architecture](./figures/fig1_1_aero_architecture.png)

### 1. 多速率因果状态估计（`src/kf.py`）
- 6 维离散卡尔曼滤波（位置 + 速度），50 Hz 实测净加速度时间更新 + 25 Hz 含 ~10% 丢测位置 Joseph 形式量测更新，数值对称正定、严格因果无真值泄漏。

### 2. 多步神经网络气动扰动预测（`train.py`, `train_data.py`）
- **27 维因果历史特征 → 5 步超前（`h = 5`，100 ms）三轴气动扰动加速度预测**；
- **物理等变与闭环数据增强**：
  - **8 阶二面体群 $D_4$（90° 水平旋转 × 镜像）在线等变增强** + 对称约束标准化；
  - **2 轮闭环 DAgger 采样**（覆盖多频往复、双频 8 字环线、高机动双谐波折返轨迹与静风/变风/快变风工况，200 条飞行轨迹 / 94,800 条样本）；
  - **阵风加权 Huber 损失 + EMA 权重平滑 + 5 模型 $D_4$-TTA 集成知识蒸馏**（`kd_alpha = 0.5`，教师集成验证 RMSE 低至 `0.1641 m/s²`）。

### 3. 外环 LQR + 内环逆动力学前馈 + 横竖轴相位解耦补偿（`src/tracker.py`）
- 离散 LQR 外环反馈结合水平二阶 $SO(3)$ 姿态内环逆动力学前馈（`jerk` + `snap` 补偿）；
- **横竖轴相位解耦气动补偿律**：水平轴存在二阶姿态内环滞后，保留全额预测前馈并叠加轻量一阶超前项；竖直轴推力直达无姿态滞后，经一阶低通对齐超前相位并抑制高频噪声。

![Short Trial 3D Wind Compensation](./figures/fig3_4_trial_3d.png)

### 4. 十六门三维最小加加速度轨迹规划与抗饱和时间缩放（`src/planner.py`, `src/pilot.py`）
- **全局 Minimum-Jerk QP 轨迹优化 + 坐标下降时间分配**：自动为三层叠置塔门折返段（G6–G8）与大偏航俯冲门（G11–G14）插入外侧引导点，并对全部矩形门框实体做 3D 表面净空碰撞检测与迭代修复；
- **执行器抗饱和在线参考时间缩放**：当强阵风导致期望加速度超出执行器限幅或位置滞后增大时，平滑放慢参考轨迹时钟速率 $\dot{\tau} \in [0.45, 1.0]$ 并按链式法则同步缩放速度、加速度、加加速度与加加加速度，防止积分饱和与擦框失稳。

![Tower Gate & Anti-Saturation Analysis](./figures/fig5_3_segment_and_improve.png)

---

## 核心实验结果

### 1. 六组不同规模/深度学生网络消融对照（验证集 + 12 s 变风/快变风闭环）

| 组别 | 网络结构 | 参数量 | 离线验证 RMSE ($\text{m/s}^2$) | 变风 `trial` 跟踪 RMSE (m) | 变风峰值误差 (m) | 未见新风场 `61001` 变风 RMSE (m) | 未见新风场 `61001` 快变风 RMSE (m) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **A（无补偿）** | — | 0 | — | 0.1233 | 0.2872 | 0.2083 | 0.0669 |
| **B（传统滤波）** | 因果滤波 (`h=1`) | 0 | — | 0.0521 | 0.0986 | 0.0540 | 0.0517 |
| **C（教师参考）** | `8`（单层） | 251 | — | 0.0488 | 0.0815 | 0.0493 | 0.0491 |
| **D1** | `16` | 499 | 0.1817 | 0.0454 | 0.0805 | 0.0469 | 0.0477 |
| **D2** | `32` | 995 | 0.1747 | 0.0453 | 0.0804 | 0.0467 | 0.0481 |
| **D3** | `20x18` | 995 | 0.1743 | 0.0456 | 0.0805 | 0.0474 | 0.0478 |
| **D4** | `64` | 1,987 | 0.1715 | 0.0451 | 0.0804 | 0.0471 | 0.0483 |
| **D5** | `40x20` | 2,003 | 0.1698 | **0.0448** | 0.0804 | **0.0467** | 0.0483 |
| **D6（参赛模型）** | **`80x40`** | **5,603** | **0.1655** | **0.0448** | **0.0804** | **0.0472** | **0.0480** |

### 2. 十六门随机风场正式赛成绩（13 / 13 全部完赛，16/16 过门）

| 场次类型 | 完赛率 | 最快用时 | 平均用时 | 代表跟踪 RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **标准赛（T1–T3）** | **3 / 3** | **26.166 s**（T3） | 26.997 s | 0.055 m（T3） |
| **随机化变化赛（R01–R10）** | **10 / 10**（5/5 成对） | **24.417 s**（R02） | 26.189 s | 0.054–0.065 m（多场） |

---

## 快速开始

### 环境准备

- Python 3.10+（推荐 64 位 Python 3.12 / 3.14）

```bash
git clone https://github.com/Lumen-Cici/quadrotor-neural-wind-control.git
cd quadrotor-neural-wind-control

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -r requirements.txt
```

### 1. 平台与裁判几何自检

```bash
python verify.py
```

### 2. 使用随仓预训练权重直接跑正式赛与视频回放

```bash
# 直接运行 13 场正式赛（使用已选中的 weights/student.npz，即 80x40 模型）
python run.py official

# 渲染正式赛 3D 追尾 + 俯视多视图 MP4 视频回放（直接读取 results/trajectories/）
python replay.py --results results --output demo_replay.mp4

# 仅回放单场（例如标准赛最快场次 T3）
python replay.py --results results --run T3 --output race_T3.mp4
```

### 3. 从零复现训练与消融实验

```bash
# 训练 6 组多规模网络（含 D4 增强、2 轮 DAgger 与 5 模型集成蒸馏）
python train.py --widths 16 32 20x18 64 40x20 80x40

# 运行 3 种风况 × 9 组控制器消融实验
python experiments.py

# 使用未见随机种子复测泛化性能
python experiments.py --test-seed 61001
```

### 可选：OpenCL GPU 推理加速

```bash
pip install pyopencl
# PowerShell: $env:P2_DEVICE = "gpu"
# Bash:       export P2_DEVICE=gpu
python verify.py
```

---

## 目录结构

```text
quadrotor-neural-wind-control/
├── src/
│   ├── pilot.py              # 自主飞行入口（状态估计、轨迹规划、抗饱和时间缩放、扰动补偿）
│   ├── kf.py                 # 6 维多速率离散卡尔曼滤波器
│   ├── planner.py            # 16 门三维 Minimum-Jerk QP 轨迹规划与矩形门框避让
│   ├── tracker.py            # 离散 LQR + 内环逆动力学前馈 + 相位解耦气动补偿律
│   └── accelerator.py        # 可选 OpenCL GPU 神经网络推理后端
├── train.py                  # D4 等变增强 + 2 轮 DAgger + 集成蒸馏训练脚本
├── train_data.py             # 多机动轨迹与快变风场离线/闭环采样器
├── arena.py / wind.py        # MuJoCo 赛道场景构建与随机阵风物理模型
├── estimator.py              # 27 维因果特征构造与纯 NumPy MLP 前向推理
├── run.py / experiments.py   # 正式竞速评测与多风况控制消融框架
├── replay.py                 # MuJoCo 离屏渲染赛后视频回放工具
├── verify.py / check_submit.py
├── config/                   # 赛道地图、正式赛配置与控制器参数 (parameters.yaml)
├── weights/                  # 6 组自训学生模型权重 + 教师参考权重
├── training/                 # 训练曲线与验证指标 (metrics.json)
├── experiments/              # 主消融实验汇总数据 (runs.csv, summary.json)
├── experiments_test/61001/   # 未见随机风场泛化复测数据
├── results/                  # 13 场正式赛成绩与轨迹（支持开箱直接 replay.py 回放）
└── figures/                  # 论文级 3D 渲染图与消融分析图表
```

---

## 参考文献

- O'Connell, M., Shi, G., Shi, X., Azizzadenesheli, K., Anandkumar, A., Yue, Y., & Chung, S.-J. (2022). *Neural-Fly enables rapid learning for agile flight in strong winds*. Science Robotics, 7(66), eabm6597.
- Mellinger, D., & Kumar, V. (2011). *Minimum snap trajectory generation and control for quadrotors*. IEEE ICRA.

---

## 系列项目

- **Part 1 — [quadrotor-autonomous-racing](https://github.com/Lumen-Cici/quadrotor-autonomous-racing)**：MuJoCo 三维圆环自主竞速（多速率 9D DOB-KF 状态与扰动估计 + 全局 Minimum-Jerk 切弯与 3D 环框避让 + LQR 内环逆动力学前馈）。
- **Part 2 — 本仓库（quadrotor-neural-wind-control）**：升级至复杂随机阵风与 16 道矩形门/三层叠置塔门赛道，引入 $D_4$ 群等变 DAgger + 集成蒸馏神经网络前瞻预测与执行器抗饱和在线时间缩放。

---

## License

[MIT](./LICENSE) — 觉得项目架构或实验对比有参考价值，欢迎点个 ⭐ Star！
