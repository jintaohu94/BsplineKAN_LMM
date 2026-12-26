"""KAN 和全连接 NN 共用的训练、预测和误差计算。"""
import timeit
import numpy as np
from scipy.integrate import odeint
import torch
from torch import nn

from DNN import build_model
from lmm import initial_targets, mlnn_coefficients, net_Y


def select_device(use_gpu):
    if not isinstance(use_gpu, bool):
        raise TypeError("USE_GPU 请填写 True 或 False")
    if not use_gpu:
        print("已关闭 GPU，使用 CPU 训练。")
        return "cpu"
    if not torch.cuda.is_available():
        print("当前 PyTorch 环境无法使用 CUDA，已切换到 CPU 训练。")
        return "cpu"
    index = torch.cuda.current_device()
    gpu = torch.cuda.get_device_properties(index)
    print(f"使用 GPU 训练，{gpu.name}（cuda:{index}，显存 {gpu.total_memory / 2**30:.1f} GiB）")
    return "cuda"


def reference(field, initial, times, *, tol=None):
    """省略 tol 时使用 odeint 的默认容差。积分失败时不接受无效轨迹。"""
    options = {} if tol is None else dict(rtol=tol, atol=tol, mxstep=10000)
    y, info = odeint(field, initial, times, full_output=True, **options)
    if info["message"] != "Integration successful." or not np.isfinite(y).all():
        raise RuntimeError(info["message"])
    return y


def normalize_states(states):
    """用本次训练观测的逐分量最大绝对值缩放，保持物理零点和时间不变。"""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim not in (2, 3) or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("训练观测须为有限的非空数组，最后一维为状态分量")
    scale = np.max(np.abs(x.reshape(-1, x.shape[-1])), axis=0)
    scale[scale == 0] = 1.0  # 恒为零的分量不缩放
    return x / scale, scale


class PhysicalField(nn.Module):
    """把归一化坐标中的向量场 g 转回原单位，f(x) = scale * g((x - center) / scale)。"""
    def __init__(self, model, scale, *, center=None):
        super().__init__()
        self.model = model
        param = next(model.parameters())
        scale = torch.as_tensor(scale, dtype=param.dtype, device=param.device).detach()
        if scale.ndim != 1 or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("每个状态分量的缩放系数都必须为有限正数")
        self.register_buffer("scale", scale)
        if center is not None:
            center = torch.as_tensor(center, dtype=param.dtype, device=param.device).detach()
            if center.shape != scale.shape or not torch.isfinite(center).all():
                raise ValueError("各分量中心必须有限并与缩放系数一一对应")
        self.register_buffer("center", center)

    def forward(self, x):
        if self.center is not None:
            x = x - self.center
        return self.model(x / self.scale) * self.scale


@torch.no_grad()
def refine_output(model, states, dt, scheme, M, *, strength, damping, augmented=False):
    """固定隐藏层，在训练段用多步残差、局部导数正则项和岭项重新拟合输出层。"""
    from copy import deepcopy
    from lmm import coefficients
    from kan import SplineLayer

    x = torch.as_tensor(states, dtype=torch.float64, device="cpu")
    if x.ndim != 2 or len(x) <= M or dt <= 0 or strength <= 0 or damping < 0:
        raise ValueError("请检查训练轨迹、步长、步数与输出层正则化参数")
    # 在 CPU 上用双精度构造线性系统，保留原网络的精度和设备。
    hidden = deepcopy(nn.Sequential(*list(model.children())[:-1])).cpu().double()
    last = model[-1]
    is_kan = isinstance(last, SplineLayer)
    if is_kan:
        layer = deepcopy(last).cpu().double()
        weights = (layer.spline_weights * layer.spline_scales[..., None]).flatten(1)
        if layer.base_weights is not None:
            weights = torch.cat((layer.base_weights, weights), dim=1)
    else:
        weights = torch.cat((last.weight, last.bias[:, None]), dim=1).cpu().double()

    def features(z):
        v = hidden(z)
        if not is_kan:
            return torch.cat((v, torch.ones_like(v[:, :1])), dim=1)
        spline = layer.basis(v).flatten(1)
        if layer.base_weights is None:
            return spline
        return torch.cat((layer.activation(v), spline), dim=1)

    # 若 g(z) = H(z) W，每一个多步窗口都给出针对 W 的线性方程。
    H = features(x)
    alpha, beta = coefficients(scheme, M)
    # coefficients 按从旧到新给出状态差分，AM-1 右端为 (x[1:] - x[:-1]) / dt。
    n = len(x) - M
    A = sum(b * H[j:j+n] for j, b in enumerate(beta))
    B = sum(a * x[j:j+n] for j, a in enumerate(alpha)) / dt
    if M > 1:
        # 最前面 M-1 个区间还没有完整的多步历史，使用梯形法起步。
        A = torch.cat(((H[:M-1] + H[1:M]) / 2, A))
        B = torch.cat(((x[1:M] - x[:M-1]) / dt, B))
    if augmented:
        target = initial_targets(x, dt, scheme, M)
        A = torch.cat((A, H[:len(target)]))
        B = torch.cat((B, target))

    # 在训练路径附近弱约束 J_g ≈ -damping I。差分只作用在网络特征上。
    dim = x.shape[1]
    idx = np.linspace(0, len(x)-1, min(len(x), 801), dtype=int)
    eye = torch.eye(dim, dtype=x.dtype)
    eps = 1e-5
    nearby = (x[idx, None, :] + eps * eye).reshape(-1, dim)
    J = (features(nearby) - H[idx].repeat_interleave(dim, dim=0)) / eps
    prior = -damping * eye.repeat(len(idx), 1)
    ridge = torch.eye(H.shape[1], dtype=x.dtype)
    design = torch.cat((A, strength * J, strength * ridge))
    rhs = torch.cat((B, strength * prior, torch.zeros_like(weights.T)))
    W = torch.linalg.lstsq(design, rhs, driver="gelsd").solution
    if not torch.isfinite(W).all():
        raise FloatingPointError("输出层校正出现非有限值")

    if is_kan:
        offset = 0
        if last.base_weights is not None:
            offset = last.base_weights.shape[1]
            last.base_weights.copy_(W[:offset].T)
        # W 已含逐边缩放，写回时将缩放置为 1，避免重复相乘。
        last.spline_weights.copy_(W[offset:].T.reshape_as(last.spline_weights))
        last.spline_scales.fill_(1.)
    else:
        last.weight.copy_(W[:-1].T)
        last.bias.copy_(W[-1])
    return (A @ weights.T - B).square().mean().sqrt().item(), (A @ W - B).square().mean().sqrt().item()


def make_spline_am1_step(net, optimizer, states, h):
    """普通 AM-1 全批训练。固定观测的首层样条基只算一次，两个相邻窗口共用端点值。"""
    param = next(net.parameters())
    x = torch.as_tensor(states, dtype=param.dtype, device=param.device).detach()
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(h) or h <= 0:
        raise ValueError('需要一条至少含两个时刻的轨迹和有限正步长')
    first, *rest = net
    if any(layer.base_weights is not None for layer in net):
        raise ValueError("此处使用纯 B 样条 KAN")
    features = first.basis(x).flatten(1)
    increments = x[1:] - x[:-1]
    for layer in rest:
        layer.local_cubic = True

    def step():
        optimizer.zero_grad(set_to_none=True)
        weight = first.spline_weights * first.spline_scales.unsqueeze(-1)
        v = torch.nn.functional.linear(features, weight.flatten(1))
        for layer in rest:
            v = layer(v)
        residual = (h/2)*(v[1:] + v[:-1]) - increments
        loss = residual.square().mean()
        loss.backward()
        value = loss.item()
        if not np.isfinite(value):
            raise FloatingPointError("AM-1 训练损失不是有限值，请检查网格和学习率")
        optimizer.step()
        return value

    return step


def make_train_step(model, optimizer, states, dt, scheme, M, *, augmented=False, chunk=None):
    """一次准备观测和多步系数。返回的 train_step() 每次完成一轮参数更新。"""
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt 必须是相邻观测的正时间间隔")
    param = next(model.parameters())
    x = torch.as_tensor(states, dtype=param.dtype).detach()
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] <= M or x.shape[2] < 1:
        raise ValueError("观测应为 (轨迹数, 采样点数, 状态维数)，点数大于 M")
    paths, count, dim = x.shape
    n = count - M
    chunk = n if chunk is None else chunk
    if chunk < 1:
        raise ValueError("每块的残差数必须为正")

    alpha, beta = (c.to(param.device) for c in mlnn_coefficients(scheme, M))
    targets = None
    if augmented:
        targets = torch.stack([initial_targets(row, dt, scheme, M) for row in x]).to(param.device)
    x = x.to(param.device)

    def field(states):
        return model(states.reshape(-1, dim)).reshape(states.shape)

    def train_step():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total = x.new_zeros(())
        for start in range(0, n, chunk):
            # 相邻块共享 M 个历史状态，每个残差只计算一次。
            block = x[:, start:start+chunk+M]
            residual = net_Y(block, field, dt, alpha, beta)
            if targets is None:
                loss = nn.functional.mse_loss(residual, torch.zeros_like(residual))
                if chunk < n:
                    loss = loss * (residual.shape[1] / n)
            else:
                # 起点导数约束只在首块加入一次。
                terms = (residual / dt).square().sum()
                m = targets.shape[1]
                if start == 0 and m:
                    terms = terms + (field(x[:, :m]) - targets).square().sum()
                loss = terms / (paths * (n + m))
            loss.backward()
            total += loss.detach()
        value = total.item()
        if not np.isfinite(value):
            raise FloatingPointError("训练损失不是有限值，请检查数据、学习率和时间步长")
        optimizer.step()
        return value

    return train_step


@torch.no_grad()
def predict_f(model, states):
    """用所选网络的精度和设备计算向量场，保留输入的形状。"""
    param = next(model.parameters())
    x = torch.as_tensor(states, dtype=param.dtype, device=param.device)
    return model(x.reshape(-1, x.shape[-1])).reshape(x.shape).cpu().numpy()


def predict(model, initial, times, *, tol=None):
    """从初值连续积分，右端只调用学得的向量场。"""
    def learned_f(x, t):
        return predict_f(model, x)
    return reference(learned_f, initial, times, tol=tol)


def field_error(model, states, exact, chunk=512):
    """逐时刻向量二范数的均方根。与多步训练残差分开。"""
    pred = np.concatenate([predict_f(model, states[i:i+chunk])
                           for i in range(0, len(states), chunk)])
    return np.linalg.norm(pred - exact) / np.sqrt(len(states))


def fit(states, h, *, layers, network, epochs, device, lr=0.001, scheme="AM", M=1,
        seed=0, target_loss=1e-10, print_every=None, G=10, k=3, grid_range=(-5., 5.),
        augmented=False, chunk=None, base=None):
    """对照实验与笔记本主实验共用网络、训练步骤和误差计算。"""
    if epochs < 1:
        raise ValueError("训练轮数应为正整数")
    torch.manual_seed(seed)
    model = build_model(network, layers, G=G, k=k, grid_range=grid_range, base=base).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-32)
    train_step = make_train_step(model, optimizer, states, h, scheme, M,
                                 augmented=augmented, chunk=chunk)
    model.train_loss_list, model.times = [], []
    start_time = timeit.default_timer()
    for epoch in range(epochs):
        loss = train_step()
        model.times.append(timeit.default_timer() - start_time)
        model.train_loss_list.append(loss)
        if print_every and print_every > 0 and epoch % print_every == 0:
            print(f"Epoch {epoch+1}/{epochs}, Train_loss: {loss: .16e}")
        if target_loss is not None and loss < target_loss:
            if print_every:
                print(f"第 {epoch+1} 轮损失低于 {target_loss:g}，提前停止。")
            break
    return model.cpu().eval()


def compare_networks(states, dt, *, device, epochs=5001, lr=0.001, scheme="AM", M=1,
                     G=10, k=3, grid_range=(-5., 5.), augmented=False, target_loss=1e-10, seed=0,
                     kan_layers=(2, 5, 2), nn_layers=(2, 29, 2), kan_chunk=None, base=None):
    """在同一组观测上比较两种网络。默认层宽沿用二维阻尼振荡器。"""
    results = {}
    for name, layers in (("KAN", list(kan_layers)), ("DNN", list(nn_layers))):
        print(f"{name} {layers}，学习率 {lr:g}，最多 {epochs} 轮")
        results[name] = fit(states, dt, layers=layers, network=name, epochs=epochs,
                            lr=lr, scheme=scheme, M=M, device=device, G=G, k=k,
                            grid_range=grid_range, base=base, augmented=augmented,
                            chunk=kan_chunk if name == "KAN" else None,
                            target_loss=target_loss, print_every=1000, seed=seed)
    return results


def cubic_table(field, initial, *, device, seed=0, scheme="AM", M=1, G=10, k=3,
                grid_range=(-5., 5.), augmented=False):
    """比较样本数与学习率，在同一条训练曲线上读取第 2000 和 5000 轮的损失。"""
    rates = (0.01, 0.001)
    curves = {lr: {} for lr in rates}
    print("点数     dt          网络   lr        第 2000 轮损失   第 5000 轮损失")
    for n in (32, 128, 512, 2048, 8192):
        ts = np.linspace(0., 25., n)
        h = ts[1] - ts[0]
        data = reference(field, initial, ts)
        for name, layers in (("KAN", [2, 5, 2]), ("DNN", [2, 29, 2])):
            for lr in rates:
                model = fit(data, h, network=name, layers=layers, epochs=5000, lr=lr,
                            scheme=scheme, M=M, G=G, k=k, grid_range=grid_range,
                            device=device, seed=seed, augmented=augmented, target_loss=None)
                loss = model.train_loss_list
                curves[lr][name, n] = loss
                print(f"{n:4d}  {h:11.8f}   {name:3s}  {lr:.3f}      {loss[1999]:.6e}     {loss[4999]:.6e}")
    return curves
