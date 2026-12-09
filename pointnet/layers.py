"""PointNet 的逐点操作与池化接口。"""

from collections.abc import Sequence

from torch import Tensor, nn
import torch


class SharedMLP(nn.Module):
    """将同一组 MLP 参数应用到每个点。"""

    layers: nn.Sequential

    def __init__(
        self,
        in_channels: int,
        layer_channels: Sequence[int],
        *,
        activate_last: bool = True,
    ) -> None:
        """从 in_channels 开始，按 layer_channels 指定各层输出通道。"""
        # 初始化 nn.Module，按通道数逐层创建 kernel_size=1 的 Conv1d，
        # 组装到 self.layers。隐层接 BatchNorm1d 和 ReLU，
        # activate_last 为真时在末层也接 BatchNorm1d 和 ReLU。
        super().__init__()
        conv  = nn.Conv1d(in_channels, layer_channels[0], kernel_size=1)
        bn    = nn.BatchNorm1d(layer_channels[0])
        relu  = nn.ReLU()
        layers = [conv, bn, relu]

        for i in range(1, len(layer_channels)):
            conv = nn.Conv1d(layer_channels[i - 1], layer_channels[i], kernel_size=1)
            bn   = nn.BatchNorm1d(layer_channels[i])
            relu = nn.ReLU()
            layers.extend([conv, bn, relu])

        if activate_last:
            layers.append(nn.BatchNorm1d(layer_channels[-1]))
            layers.append(nn.ReLU())

        self.layers = nn.Sequential(*layers)    # 解包

    def forward(self, features: Tensor) -> Tensor:
        """接收 (B, N, C_in) 张量，返回 (B, N, C_out) 张量。"""
        # 转成 Conv1d 所需的 (B, C_in, N)，通过 self.layers，
        # 再恢复为 (B, N, C_out)，保留点的顺序。
        features = features.transpose(1, 2)  # (B, N, C_in) -> (B, C_in, N)
        features = self.layers(features)  # (B, C_in, N) -> (B, C_out, N)
        return features.transpose(1, 2)  # (B, C_out, N) -> (B, N, C_out)


def apply_transform(features: Tensor, transform: Tensor) -> Tensor:
    """用 (B, C, C) 矩阵对齐 (B, N, C) 特征，输出形状保持 (B, N, C)。"""
    # 沿批次做矩阵乘法 X @ A，每个点云的全部点共用自己的变换矩阵。
    return features @ transform  # (B, N, C) @ (B, C, C) -> (B, N, C)


def max_pool_points(features: Tensor) -> Tensor:
    """把 (B, N, C) 聚合为 (B, C)，其中 N 至少为 1。"""
    # 对每个通道沿点维度（dim=1）取最大值，保留批次维度。
    features, _ = torch.max(features, dim=1)  # (B, N, C) -> (B, C)
    return features
