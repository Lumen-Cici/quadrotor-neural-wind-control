"""任务书 1.7 节的平动近似模型。运行本文件可核对单步计算，仿真器不调用本文件。"""
import numpy as np


def matrices(T=0.02):
    """状态按三轴位置、三轴速度排列。u、d 均以 m/s² 表示。"""
    I = np.eye(3)
    Z = np.zeros((3, 3))
    A = np.block([[I, T*I], [Z, I]])
    B = np.vstack((0.5*T**2*I, T*I))
    E = B.copy()  # 理想内环、周期内恒定，两者从同一加速度通道进入
    return A, B, E


if __name__ == "__main__":
    T = 0.02
    A, B, E = matrices(T)
    for name, matrix in zip("ABE", (A, B, E)):
        print(name, matrix.shape, "\n", matrix)
    # 本例给定 d 仅为离线算例。飞行中 d(k) 未知，d_hat[k] 预测 d(k+h-1)，离线对照 d_true[k+h]。
    p = np.array([0., 0., 1.5])
    v = np.array([2., 0., 0.])
    u = np.array([1., 0., 0.])
    d = np.array([-0.5, 0., 0.])
    x = np.r_[p, v]
    x_next = A @ x + B @ u + E @ d
    np.testing.assert_allclose(x_next, np.r_[p + T*v + 0.5*T**2*(u+d), v + T*(u+d)])
    print("下一拍位置 (m)", x_next[:3], "速度 (m/s)", x_next[3:])
