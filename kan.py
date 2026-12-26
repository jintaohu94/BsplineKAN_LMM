"""B 样条 KAN。每层可选纯样条或叠加 SiLU、ReLU 基础项。"""
import math

import torch
from torch import nn
from torch.nn import functional as F


# 未单独指定 base 时生效。修改后从笔记本第一格重新运行。
USE_BASE = True      # True 使用 SiLU 加 B 样条，False 仅用 B 样条


class SplineLayer(nn.Module):
    def __init__(self, inputs, outputs, G, k, grid_range, *, base="silu", check_init=False):
        super().__init__()
        lo, hi = grid_range
        if not (G >= 1 and k >= 1 and hi > lo):
            raise ValueError("请检查网格区间数、样条次数和节点范围")
        self.G, self.k = G, k
        self.local_cubic = G >= 32  # 三次样条可按需只计算每个位置的四个非零基函数
        self.lo, self.dx = lo, (hi - lo) / G
        dx = (hi - lo) / G
        knots = torch.arange(-k, G + k + 1, dtype=torch.float64) * dx + lo
        self.register_buffer("knots", knots.expand(inputs, -1).contiguous())

        # 先生成基础权重。禁用基础项时仍按相同顺序取随机数，但不注册这些参数。
        if base is None:
            base = "silu" if USE_BASE else "none"
        if base not in ("none", "silu", "relu"):
            raise ValueError('base 可选 "none"、"silu" 或 "relu"')
        self.activation = {"none": None, "silu": F.silu, "relu": F.relu}[base]
        weight = torch.empty(outputs, inputs, dtype=torch.float64)
        gain = torch.sqrt(torch.tensor(2., dtype=torch.float64)) if self.activation else math.sqrt(2.)
        nn.init.xavier_uniform_(weight, gain=gain)
        self.base_weights = nn.Parameter(weight) if self.activation else None
        samples = torch.rand(G + 1, inputs, outputs, dtype=torch.float64) - 0.5
        basis = self.basis(self.knots.T[k:-k]).transpose(0, 1)
        target = samples.transpose(0, 1)
        if check_init:
            # 每个输入通道共用满行秩的样条插值矩阵。只在初始化时求解随机节点值。
            weights = torch.linalg.lstsq(basis, target, driver="gels").solution
            if not torch.allclose(basis @ weights, target, atol=1e-10, rtol=0):
                raise ArithmeticError("B 样条初始系数未能还原所有通道的随机节点值")
        else:
            weights = torch.linalg.lstsq(basis, target).solution
        self.spline_weights = nn.Parameter(weights.permute(2, 0, 1).contiguous())
        self.spline_scales = nn.Parameter(torch.empty(outputs, inputs, dtype=torch.float64))
        nn.init.xavier_uniform_(self.spline_scales, gain=gain)

    def basis(self, x):
        """Cox–de Boor 递推，节点区间采用左闭右开。"""
        t = self.knots
        z = x.unsqueeze(-1)
        b = ((z >= t[:, :-1]) & (z < t[:, 1:])).to(z.dtype)
        for j in range(1, self.k + 1):
            left = (z - t[:, :-j-1]) / (t[:, j:-1] - t[:, :-j-1])
            right = (t[:, j+1:] - z) / (t[:, j+1:] - t[:, 1:-j])
            b = left * b[..., :-1] + right * b[..., 1:]
        return b

    def cubic_basis(self, x):
        """等距三次样条每个位置只有四个局部基函数，避免高维时展开全部递推层。"""
        z = (x - self.lo) / self.dx
        i = z.floor()
        u, v = z - i, 1 - (z - i)
        values = torch.stack((v**3, 4 - 6*u**2 + 3*u**3,
                              4 - 6*v**2 + 3*v**3, u**3), dim=-1) / 6
        idx = i.long().unsqueeze(-1) + torch.arange(4, device=x.device)
        # 支撑区间外的系数为零。先填充两侧的临时槽，避免越界。
        padded = x.new_zeros((*x.shape, self.G + 9))
        padded.scatter_(-1, (idx + 3).clamp(0, self.G + 8), values)
        return padded[..., 3:-3]

    def forward(self, x):
        weight = self.spline_weights * self.spline_scales.unsqueeze(-1)
        basis = self.cubic_basis(x) if self.k == 3 and self.local_cubic else self.basis(x)
        spline_output = F.linear(basis.flatten(1), weight.flatten(1))
        if self.base_weights is not None:
            base_output = F.linear(self.activation(x), self.base_weights)
            return base_output + spline_output
        return spline_output


class KAN(nn.Sequential):
    """直接在原状态坐标上拟合，所有层的节点范围由算例给出。"""
    def __init__(self, layers=(2, 5, 2), G=10, k=3, grid_range=(-5., 5.),
                 *, base=None, check_init=False):
        if len(layers) < 2 or layers[0] != layers[-1] or min(layers) < 1:
            raise ValueError("layers 的首尾应为相同的状态维数，各层宽度应为正")
        super().__init__(*(SplineLayer(a, b, G, k, grid_range, base=base, check_init=check_init)
                           for a, b in zip(layers, layers[1:])))
