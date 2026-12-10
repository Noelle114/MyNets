"""论文图 2 的点云分类分支。"""

from torch import Tensor, nn

from .encoder import GroupingMode, PointNetPPEncoder


class PointNetPPClassifier(nn.Module):
    """把每个输入点云的全局特征映射为一组分类 logits。"""

    encoder: PointNetPPEncoder
    classifier: nn.Sequential

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 0,
        grouping: GroupingMode = "ssg",
        dropout: float = 0.5,
    ) -> None:
        """配置类别数、附加特征数、分组方式和分类头 Dropout 概率。"""
        super().__init__()
        self.encoder = PointNetPPEncoder(in_channels, grouping=grouping)
        # 将每个点云的 1024 维全局特征映射到类别分数。交叉熵接收末层的原始 logits。
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512, bias=False),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> Tensor:
        """接收 (B, N, 3) 与可选的 (B, N, C_in)，返回 (B, num_classes)。"""
        encoded = self.encoder(xyz, features)
        # (B, 1, 1024) 去掉组维，保留 B=1 时的批次维。
        return self.classifier(encoded.global_features.squeeze(1))


def get_model(num_classes: int) -> PointNetPPClassifier:
    """供 ModelNet40 实验通过 --model pointnetpp.classification 选择模型。"""
    return PointNetPPClassifier(num_classes)
