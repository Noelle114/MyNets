"""图 2 的基础逐点分割分支。"""

from torch import Tensor, nn
import torch

from .encoder import PointNetEncoder
from .layers import SharedMLP


class PointNetSegmenter(nn.Module):
    """为点云中的每个点预测一组分割 logits。"""

    encoder: PointNetEncoder
    point_mlp: SharedMLP
    score_mlp: SharedMLP

    def __init__(self, num_classes: int) -> None:
        """指定逐点分割类别数 M。"""
        # 初始化 nn.Module，注册 PointNetEncoder。
        # 注册共享 MLP 1088 → 512 → 256 → 128 和 128 → 128 → M。
        # 第二段设置 activate_last=False，使末层输出原始 logits。
        super().__init__()
        self.encoder = PointNetEncoder()
        self.point_mlp = SharedMLP(1088, [512, 256, 128], activate_last=True)
        self.score_mlp = SharedMLP(128, [128, num_classes], activate_last=False)

    def forward(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """接收 (B, N, 3)，返回分割 logits (B, N, M) 与特征变换 (B, 64, 64)。"""
        # 调用编码器，将 (B, 1024) 的全局特征沿点维广播到 (B, N, 1024)。
        # 按通道拼接对齐后的局部特征和广播后的全局特征，得到 (B, N, 1088)。
        # 依次通过 point_mlp 和 score_mlp，按输入点顺序返回 (logits, feature_transform)。
        features = self.encoder(points)
        global_features = features["global_features"].view(-1, 1, 1024)  # (B, 1, 1024)
        global_features = global_features.repeat(1, points.size(1), 1)  # (B, N, 1024)
        local_features = features["local_features"]  # (B, N, 64)
        combined_features = torch.cat([local_features, global_features], dim=2)  #(B, N, 1088)
        point_features = self.point_mlp(combined_features)
        return self.score_mlp(point_features), features["feature_transform"]