"""PointNet 的输入对齐与特征对齐网络。"""

from torch import Tensor, nn

from .layers import SharedMLP, max_pool_points


class TNet(nn.Module):
    """为每个点云学习一个转换矩阵。"""

    channels: int
    shared_mlp: SharedMLP
    regressor: nn.Sequential

    def __init__(self, channels: int) -> None:
        """指定变换维度 C，输入对齐用 3，特征对齐用 64。"""
        # 初始化 nn.Module，保存 channels，注册共享 MLP C → 64 → 128 → 1024。
        # 注册全连接回归头 1024 → 512 → 256 → C*C，前两层各接 BatchNorm1d 和 ReLU。
        # 将末层权重初始化为零，偏置初始化为展平的单位矩阵。
        super().__init__()
        self.channels = channels
        self.shared_mlp = SharedMLP(channels, [64, 128, 1024], activate_last=True)
        self.regressor = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, channels * channels),
        )

    def forward(self, features: Tensor) -> Tensor:
        """接收 (B, N, C) 的逐点特征，返回每个点云的变换矩阵 (B, C, C)。"""
        # 用共享 MLP 得到 (B, N, 1024)，调用 max_pool_points 得到 (B, 1024)。
        # 输入回归头得到 (B, C*C)，重塑为 (B, C, C) 后返回。
        features = self.shared_mlp(features)  # (B, N, C) -> (B, N, 1024)
        features = max_pool_points(features)  # (B, N, 1024) -> (B, 1024)
        transform = self.regressor(features)  # (B, 1024) -> (B, C*C)
        return transform.view(-1, self.channels, self.channels)  # (B, C*C) -> (B, C, C)
