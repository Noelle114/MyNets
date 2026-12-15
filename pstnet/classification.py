"""图 7 的 3D 动作识别模型，每段点云序列输出一组类别分数。"""

from torch import Tensor, nn

from .encoder import ActionEncoder


class PSTNetClassifier(nn.Module):
    """六层 PST 卷积、空间平均池化、时间最大池化和单层全连接分类头。"""

    encoder: ActionEncoder
    fc: nn.Linear

    def __init__(self, num_classes: int, *, radius: float = 0.5, nsamples: int = 9) -> None:
        """按附录 C 默认使用 MSR-Action3D 的初始半径和邻居数。"""
        # 初始化 nn.Module，检查动作类别数为正，将 radius 和 nsamples 传给 ActionEncoder。
        super().__init__()
        if num_classes < 1:
            raise ValueError("动作类别数必须为正")
        self.encoder = ActionEncoder(radius=radius, nsamples=nsamples)
        # 注册 2048 → num_classes 的全连接层。池化只归约点维和时间维，保持通道数为 2048。
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, xyz: Tensor) -> Tensor:
        """输入 (B, L, N, 3) 的纯 XYZ 片段，返回 (B, num_classes) 的原始 logits。"""
        # 调用编码器，取出 (B, L//4, N//16, 2048) 特征，分类头只使用特征。
        _, features = self.encoder(xyz)
        # 按图 7 先沿点维取平均得到每帧描述，再沿时间维逐通道取最大值得到 (B, 2048)。
        frame_features = features.mean(dim=2)  # (B, L//4, 2048)
        clip_features = frame_features.max(dim=1).values  # (B, 2048)
        # 通过 fc 返回片段级 logits。§4.1 的多片段概率平均由评估流程负责。
        return self.fc(clip_features)  # (B, num_classes)


def get_model(num_classes: int) -> PSTNetClassifier:
    """沿用仓库的模型工厂签名，输入类别数，返回动作识别模型。"""
    # 将类别数传给 PSTNetClassifier，沿用默认邻域配置，由调用方指定设备和训练模式。
    return PSTNetClassifier(num_classes)
