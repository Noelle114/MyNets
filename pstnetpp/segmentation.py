"""表 2 的逐点编码和解码网络，以及三帧语义分割预测头。"""

from torch import Tensor, nn

from pstnet.encoder import normalize_and_activate

from .encoder import SegmentationEncoder
from .pst_trans_op import PSTTransOp


class DensePredictor(nn.Module):
    """分割与场景流共用的四级编解码结构。last_frame_only 决定锚帧和解码目标。"""

    def __init__(
        self, out_channels: int, *, in_channels: int, radius: float, nsamples: int, last_frame_only: bool
    ) -> None:
        super().__init__()
        self.last_frame_only = last_frame_only
        self.encoder = SegmentationEncoder(
            in_channels=in_channels, radius=radius, nsamples=nsamples, anchor_last=last_frame_only
        )
        # 表 2 按 4 → 3 → 2 → 1 解码。插值半径沿用对应编码层，跳连宽度由目标层决定。
        self.trans4 = PSTTransOp(1024, 256, 256, radius=8 * radius, temporal_radius=0, skip_channels=512)
        self.trans3 = PSTTransOp(
            256, 256, 256, radius=4 * radius, temporal_radius=0 if last_frame_only else 1, skip_channels=256
        )
        self.trans2 = PSTTransOp(256, 256, 128, radius=2 * radius, temporal_radius=0, skip_channels=128)
        self.trans1 = PSTTransOp(128, 128, 128, radius=radius, temporal_radius=0, skip_channels=in_channels)
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in (256, 256, 128, 128))
        self.prediction = nn.Conv1d(128, out_channels, kernel_size=1)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> Tensor:
        """按目标点序返回 (B, L_out, N, C_out)，L_out 为 3 或 1。"""
        level1, level2, level3, level4 = self.encoder(xyz, features)
        coarse_xyz, decoded = level4  # (B, 1, N//128, 3) 和 (B, 1, N//128, 1024)
        targets = (level3, level2, level1, (xyz, features))
        layers = (self.trans4, self.trans3, self.trans2, self.trans1)
        for layer, (target_xyz, skip), norm in zip(layers, targets, self.norms, strict=True):
            # 分割在 trans3 恢复三帧。场景流的目标坐标及跳连均只取末帧，保留长度为 1 的时间维。
            if self.last_frame_only:
                target_xyz = target_xyz[:, -1:]
                if skip is not None:
                    skip = skip[:, -1:]
            coarse_xyz, decoded = layer(coarse_xyz, decoded, target_xyz, skip)
            decoded = normalize_and_activate(decoded, norm)

        # (B, L_out, N, 128) → (B*L_out, 128, N) → (B, L_out, N, C_out)
        by_frame = decoded.flatten(0, 1).transpose(1, 2)
        return self.prediction(by_frame).transpose(1, 2).unflatten(0, decoded.shape[:2])


class PSTNetPPSegmenter(DensePredictor):
    """四层 PSTOp、四层带跳连的 PSTTransOp 和逐点一维卷积预测头。"""

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 3,
        radius: float = 0.9,
        nsamples: int = 32,
    ) -> None:
        """附加特征默认为 RGB。r₀ 和 K 使用 §4、§4.2 中 Synthia 4D 的配置。"""
        if num_classes < 1:
            raise ValueError("语义类别数须为正")
        super().__init__(
            num_classes, in_channels=in_channels, radius=radius, nsamples=nsamples, last_frame_only=False
        )

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> Tensor:
        """输入 (B, 3, N, 3) 和 (B, 3, N, C₀)，返回 (B, 3, N, num_classes) 的原始 logits。

        附加特征同时送入首层和最外层跳连。in_channels=0 时只传入 XYZ。
        """
        return super().forward(xyz, features)


def get_model(num_classes: int) -> PSTNetPPSegmenter:
    """供仓库实验脚本按类别数构造三帧语义分割模型。"""
    return PSTNetPPSegmenter(num_classes)
