"""图 3 的 PSTNet++ 动作识别网络，每个片段输出一组动作类别分数。"""

from torch import Tensor, nn

from .encoder import ActionEncoder


class PSTNetPPClassifier(nn.Module):
    """六层 PSTOp、空间平均池化、时间最大池化和单层全连接分类头。"""

    def __init__(self, num_classes: int, *, radius: float = 0.7, nsamples: int = 9) -> None:
        """默认使用 §4 和 §4.1.1 中 MSR-Action3D 的邻居数和初始半径。"""
        super().__init__()
        if num_classes < 1:
            raise ValueError("动作类别数须为正")
        self.encoder = ActionEncoder(radius=radius, nsamples=nsamples)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, xyz: Tensor) -> Tensor:
        """输入 (B, L, N, 3)，输出片段级原始 logits (B, num_classes)。"""
        _, features = self.encoder(xyz)  # (B, L//4, N//16, 2048)
        # 依次做空间平均和时间最大池化。§4.1 的多片段概率平均留给评估流程。
        frame_features = features.mean(dim=2)
        clip_features = frame_features.max(dim=1).values
        return self.fc(clip_features)


def get_model(num_classes: int) -> PSTNetPPClassifier:
    """供仓库实验脚本按类别数构造动作识别模型。"""
    return PSTNetPPClassifier(num_classes)
