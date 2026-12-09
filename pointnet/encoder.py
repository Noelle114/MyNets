"""分类与逐点分割共用的 PointNet 编码器。"""

from torch import Tensor, nn

from .layers import SharedMLP, apply_transform, max_pool_points
from .tnet import TNet


class PointNetEncoder(nn.Module):
    """对应图 2 从输入点云到全局特征的共享部分。"""

    input_tnet: TNet
    local_mlp: SharedMLP
    feature_tnet: TNet
    global_mlp: SharedMLP

    def __init__(self) -> None:
        """定义两次对齐和两段共享 MLP。"""
        # 初始化 nn.Module，注册输入 T-Net（3）和特征 T-Net（64）。
        # 注册局部共享 MLP 3 → 64 → 64，以及全局共享 MLP 64 → 64 → 128 → 1024。
        super().__init__()
        self.input_tnet = TNet(3)
        self.local_mlp = SharedMLP(3, [64, 64], activate_last=True)
        self.feature_tnet = TNet(64)
        self.global_mlp = SharedMLP(64, [64, 128, 1024], activate_last=True)

    def forward(self, points: Tensor) -> dict[str, Tensor]:
        """编码 (B, N, 3) 的 XYZ 点云，返回特征和两次对齐矩阵。"""
        # 用 input_tnet 预测 3×3 矩阵，通过 apply_transform 对齐输入坐标。
        # 用 local_mlp 得到 (B, N, 64)，再用 feature_tnet 预测 64×64 矩阵并对齐。
        # 保留对齐后的局部特征，并用 global_mlp 将其映射到 (B, N, 1024)。
        # 调用 max_pool_points 得到 (B, 1024)，返回局部特征、全局特征和两次变换。
        input_transform = self.input_tnet(points)  # (B, 3, 3)
        aligned_points = apply_transform(points, input_transform)  # (B, N, 3)
        local_features = self.local_mlp(aligned_points)  # (B, N, 64)
        feature_transform = self.feature_tnet(local_features)  # (B, 64, 64)
        local_features = apply_transform(local_features, feature_transform)  # (B, N, 64)
        global_features = self.global_mlp(local_features)  # (B, N, 1024)
        global_features = max_pool_points(global_features)  # (B, 1024)
        return {
            "local_features": local_features,
            "global_features": global_features,
            "input_transform": input_transform,
            "feature_transform": feature_transform,
        }
