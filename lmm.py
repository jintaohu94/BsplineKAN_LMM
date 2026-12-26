"""按时间从旧到新排列的线性多步公式。M 表示步数，AM-1 是梯形法。"""
import numpy as np


def coefficients(scheme="AM", M=1):
    """区间 [M-1, M] 上积分插值多项式，或在 M 处求导。"""
    if not isinstance(M, int) or not 1 <= M <= 6:
        raise ValueError("本项目支持 1 到 6 步")
    nodes = np.arange(-M, 1, dtype=float)
    alpha, beta = np.zeros(M+1), np.zeros(M+1)
    if scheme == "BDF":
        # 在最后一个节点求导，令最新状态的系数等于 1。
        moments = np.eye(M+1)[1]
        alpha = np.linalg.solve(np.vander(nodes, increasing=True).T, moments)
        beta[-1] = 1 / alpha[-1]
        alpha /= alpha[-1]
    elif scheme in ("AM", "AB"):
        alpha[-2:] = -1, 1
        n = M + int(scheme == "AM")
        j = np.arange(n)
        moments = (-1.)**j / (j + 1)
        beta[:n] = np.linalg.solve(np.vander(nodes[:n], increasing=True).T, moments)
    else:
        raise ValueError("scheme 应取 AM、AB 或 BDF")
    return alpha, beta


def mlnn_coefficients(scheme="AM", M=1):
    """按从新到旧的顺序排列系数，状态项取负，系数用 float32 表示。"""
    import torch

    alpha, beta = coefficients(scheme, M)
    return (torch.tensor(-alpha[::-1].astype(np.float32)),
            torch.tensor(beta[::-1].copy(), dtype=torch.float32))


def net_Y(X, net_F, dt, alpha, beta):
    """从最新观测向前累加，计算每个窗口的残差，输入为 (轨迹数, 采样点数, 维数)。"""
    M = len(alpha) - 1
    if X.ndim != 3 or X.shape[1] <= M or dt <= 0:
        raise ValueError("检查轨迹形状、样本数、步长和多步法步数")
    # 按滞后项分别计算向量场，从新到旧累加各项。
    newest = X[:, M:, :]
    result = alpha[0] * newest + dt * beta[0] * net_F(newest)
    for m in range(1, M + 1):
        state = X[:, M-m:-m, :]
        result = result + alpha[m] * state + dt * beta[m] * net_F(state)
    return result


def initial_targets(y, h, scheme, M):
    """用与多步格式同阶的前向差分，返回最前面若干未知向量场值的近似。"""
    count = {"AM": M, "AB": M-1, "BDF": 0}[scheme]
    if not count:
        return y[:0]
    order = M + int(scheme == "AM")
    if len(y) < count + order:
        raise ValueError("增广条件需要更多观测点")
    matrix = np.vander(np.arange(order+1, dtype=float), increasing=True).T
    mu = np.linalg.solve(matrix, np.eye(order+1)[1])
    return sum(c*y[i:i+count] for i, c in enumerate(mu)) / h


def one_step(model, states, dt, coeff, *, chunk=512, tol=None, max_iter=80):
    """每段只给 M 个已知状态。返回与 states[M:] 对齐的预测，不读取目标作初猜。"""
    import torch

    alpha, beta = coeff
    M = len(alpha) - 1
    n = len(states) - M
    if n < 1 or dt <= 0 or chunk < 1 or max_iter < 1:
        raise ValueError("检查步长、历史窗口长度、分块大小和迭代次数")
    # 保留参考状态的双精度，只将送进网络的输入转为其训练精度。
    param = next(model.parameters())
    if tol is None:
        tol = 1e-6 if param.dtype == torch.float32 else 1e-11

    def field(states):
        return model(states.to(param)).to(dtype=torch.float64, device="cpu")

    estimates = []
    solved = 0
    with torch.no_grad():
        for start in range(0, n, chunk):
            count = min(chunk, n-start)
            # 最后一行也是已知历史点，下一时刻不在本块输入中。
            x = torch.as_tensor(states[start:start+count+M-1], dtype=torch.float64)
            f = field(x)
            base = sum(dt*beta[j]*f[j:j+count] - alpha[j]*x[j:j+count]
                       for j in range(M)) / alpha[-1]
            guess = base
            if beta[-1] != 0:  # AM、BDF 需要求解隐式方程。AB 直接使用 base。
                factor = dt * beta[-1] / alpha[-1]
                for _ in range(max_iter):
                    new = base + factor * field(guess)
                    done = torch.allclose(new, guess, rtol=tol, atol=tol)
                    guess = new
                    if done:
                        break
                # 逐个检查方程。收缩条件不成立时，只对不合格的窗口求根。
                residual = guess - base - factor * field(guess)
                valid = torch.isfinite(residual) & (residual.abs() <= tol * (1 + guess.abs()))
                for j in torch.where(~valid.all(dim=1))[0].tolist():
                    from scipy.optimize import root

                    def equation(z):
                        y = torch.as_tensor(z, dtype=torch.float64)
                        return (y - base[j] - factor * field(y[None])[0]).numpy()

                    # 起点只用最近的历史状态或显式部分，不读取待预测的状态。
                    for initial in (x[j+M-1], base[j]):
                        eps = torch.finfo(param.dtype).eps
                        sol = root(equation, initial.numpy(), method="hybr",
                                   options={"xtol": tol, "eps": eps})
                        if np.isfinite(sol.x).all() and np.all(np.abs(equation(sol.x)) <= tol * (1 + np.abs(sol.x))):
                            guess[j] = torch.from_numpy(sol.x)
                            solved += 1
                            break
                    else:
                        raise RuntimeError(f"第 {start+j+M} 个时刻的一步预测未通过残差检查，请减小步长")
            if not torch.isfinite(guess).all():
                raise FloatingPointError("一步预测中存在非有限值")
            estimates.append(guess.numpy())
    if solved:
        print(f"{solved} 个窗口改用混合求根法，预测值均通过隐式方程残差检查。")
    return np.concatenate(estimates)
