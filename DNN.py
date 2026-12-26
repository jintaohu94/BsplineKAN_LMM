"""用全连接网络表示向量场。隐藏层使用 Tanh，输出层为线性层。"""
import torch
from torch import nn


class DNN(nn.Sequential):
    def __init__(self, layers=(2, 29, 2)):
        if len(layers) < 2 or layers[0] != layers[-1] or min(layers) < 1:
            raise ValueError("layers 的首尾应为相同的状态维数，各层宽度应为正")
        modules = []
        for i, (n_in, n_out) in enumerate(zip(layers, layers[1:])):
            modules.append(nn.Linear(n_in, n_out, dtype=torch.float32))
            if i < len(layers) - 2:
                modules.append(nn.Tanh())
        super().__init__(*modules)


def build_model(network, layers=None, *, G=10, k=3, grid_range=(-5., 5.),
                base=None, check_init=False):
    """按开关构建向量场。各算例传入自己的层宽，省略时使用 Cubic2D 的默认层宽。"""
    if network in ("NN", "DNN"):
        return DNN() if layers is None else DNN(layers)
    if network == "KAN":
        from kan import KAN

        return KAN((2, 5, 2) if layers is None else layers, G=G, k=k, grid_range=grid_range,
                   base=base, check_init=check_init)
    raise ValueError('network 请选择 "KAN" 或 "NN"（也兼容 "DNN"）')
