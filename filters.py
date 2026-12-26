"""对等距采样的观测序列逐列滤波，输入形状为 (时间点数, 状态维数)。"""
from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import savgol_filter


def savitzky_golay(data, window_length=51, polyorder=3):
    """SG 局部多项式平滑，端点由窗口内的多项式拟合。"""
    if not 0 <= polyorder < window_length <= len(data) or window_length % 2 != 1:
        raise ValueError("SG 窗口应为奇数，大于多项式次数且不超过观测点数")
    return savgol_filter(data, window_length, polyorder, axis=0, mode="interp")


def rts_smooth_column(data_col, dt, noise_std):
    """对单个分量做卡尔曼滤波，再用 RTS 后向递推修正状态估计。"""
    n_iter = len(data_col)
    Q_var = 5.0  # 过程噪声强度，越大越允许变化率快速改变
    Q = np.array([[0.25*dt**4, 0.5*dt**3], [0.5*dt**3, dt**2]]) * Q_var
    R = noise_std**2
    F = np.array([[1, dt], [0, 1]])
    H = np.array([[1, 0]])

    # 分别保存前向预测和观测更新后的状态与协方差。
    x_priors = np.zeros((n_iter, 2, 1))
    P_priors = np.zeros((n_iter, 2, 2))
    x_posteriors = np.zeros((n_iter, 2, 1))
    P_posteriors = np.zeros((n_iter, 2, 2))

    # 1. 前向滤波
    xhat = np.array([[data_col[0]], [0]])
    P = np.eye(2)
    for k in range(n_iter):
        # 预测
        x_minus = F @ xhat
        P_minus = F @ P @ F.T + Q
        x_priors[k] = x_minus
        P_priors[k] = P_minus
        # 更新
        K = P_minus @ H.T * (1 / (H @ P_minus @ H.T + R))
        xhat = x_minus + K * (data_col[k] - H @ x_minus)
        P = (np.eye(2) - K @ H) @ P_minus
        x_posteriors[k] = xhat
        P_posteriors[k] = P

    # 2. 后向平滑 (RTS)
    x_smooth = np.copy(x_posteriors)
    for k in range(n_iter - 2, -1, -1):
        C_k = P_posteriors[k] @ F.T @ np.linalg.pinv(P_priors[k+1])
        x_smooth[k] = x_posteriors[k] + C_k @ (x_smooth[k+1] - x_priors[k+1])

    return x_smooth[:, 0, 0]


def rts_smooth(data, dt):
    """用相邻观测的差分估计噪声，再逐列做前向卡尔曼滤波和后向 RTS 平滑。"""
    data = np.asarray(data, dtype=float)
    if data.ndim != 2 or len(data) < 2 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("RTS 需要形状为 (时间点数, 状态维数) 的序列、至少两个时刻和正步长")
    sigma_hat = np.std(np.diff(data, axis=0)) / np.sqrt(2)
    return np.column_stack([rts_smooth_column(col, dt, sigma_hat) for col in data.T])


def moving_average(data, window=21):
    """以当前时刻为中心的等权移动平均，边界采用反射延拓。"""
    if not 1 <= window <= len(data) or window % 2 != 1:
        raise ValueError("移动平均窗口应为正奇数，且不超过观测点数")
    return uniform_filter1d(np.asarray(data, dtype=float), window, axis=0, mode="reflect")


def gaussian_smooth(data, std=6.0):
    """高斯加权平均。std 以采样点为单位，边界采用反射延拓。"""
    if not np.isfinite(std) or std <= 0:
        raise ValueError("高斯核标准差应为有限正数")
    return gaussian_filter1d(np.asarray(data, dtype=float), std, axis=0, mode="reflect")


def make_filters(dt, *, window_length=51, polyorder=3, ma_window=21, gaussian_std=6.0):
    """绑定参数后按名称选择滤波函数。只有调用所选函数时才进行计算。"""
    return {
        "SG": partial(savitzky_golay, window_length=window_length, polyorder=polyorder),
        "RTS": partial(rts_smooth, dt=dt),
        "MA": partial(moving_average, window=ma_window),
        "Gaussian": partial(gaussian_smooth, std=gaussian_std),
    }
