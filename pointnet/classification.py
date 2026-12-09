"""图 2 的点云分类分支。"""

from torch import Tensor, nn

from .encoder import PointNetEncoder


class PointNetClassifier(nn.Module):
    """为每个点云预测一组分类 logits。"""

    encoder: PointNetEncoder
    classifier: nn.Sequential

    def __init__(self, num_classes: int, *, dropout: float = 0.3) -> None:
        """指定分类类别数 K 和分类头的 Dropout 丢弃概率。"""
        # 初始化 nn.Module，注册 PointNetEncoder。
        # 构建全连接分类头 1024 → 512 → 256 → K，前两层接 BatchNorm1d 和 ReLU。
        # 在 256 维激活之后添加 Dropout，末层使用线性层输出原始 logits。
        super().__init__()
        self.encoder = PointNetEncoder()
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """接收 (B, N, 3)，返回分类 logits (B, K) 与特征变换 (B, 64, 64)。"""
        # 调用编码器，用 (B, 1024) 的全局特征计算分类 logits。
        # 返回 (logits, feature_transform)，供分类损失使用。
        features = self.encoder(points)
        logits = self.classifier(features["global_features"])
        return logits, features["feature_transform"]
