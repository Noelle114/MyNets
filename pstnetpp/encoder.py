"""表 2 的动作识别和逐点预测编码器。各层的通道宽度只计特征，不含 XYZ。"""

from typing import NamedTuple

from torch import Tensor, nn

from pstnet.encoder import normalize_and_activate

from . import ops
from .pst_op import PSTOp


class ActionEncoder(nn.Module):
    """图 3 的六层编码器。末层保留帧维和点维，交给分类头做两次池化。"""

    def __init__(self, *, radius: float, nsamples: int) -> None:
        """radius 为初始空间半径 r₀，nsamples 为每个球的采样点数 K。"""
        super().__init__()

        # 表 2 的动作识别网络中 S-MLP 和 T-MLP 各含一层。所有层使用相同的邻居数 K。
        def layer(
            c_in: int,
            c_mid: int,
            c_out: int,
            r_s: float,
            s_s: int,
            r_t: int,
            s_t: int,
            padding: tuple[int, int],
        ) -> PSTOp:
            return PSTOp(
                c_in,
                (c_mid,),
                c_out,
                radius=r_s,
                nsamples=nsamples,
                spatial_stride=s_s,
                temporal_radius=r_t,
                temporal_stride=s_t,
                temporal_padding=padding,
            )

        #                  C_in  S-MLP  T-MLP    r_s       s_s r_t s_t  p(左,右)
        self.op1 = layer(0, 45, 64, radius, 2, 0, 1, (0, 0))
        self.op2a = layer(64, 96, 128, 2 * radius, 2, 1, 2, (1, 0))
        self.op2b = layer(128, 192, 256, 2 * radius, 1, 1, 1, (1, 1))
        self.op3a = layer(256, 384, 512, 4 * radius, 2, 1, 2, (1, 0))
        self.op3b = layer(512, 768, 1024, 4 * radius, 1, 1, 1, (1, 1))
        self.op4 = layer(1024, 1536, 2048, 4 * radius, 2, 0, 1, (0, 0))
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in (64, 128, 256, 512, 1024))

    def forward(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        """从 (B, L, N, 3) 返回 (B, L//4, N//16, 3) 和 (B, L//4, N//16, 2048)。"""
        ops.check_xyz(xyz, sequence=True)
        if xyz.shape[1] < 4 or xyz.shape[1] % 4 or xyz.shape[2] < 16:
            raise ValueError("动作识别的帧数须为 4 的正倍数，每帧至少需要 16 个点")

        features = None
        for layer, norm in zip(
            (self.op1, self.op2a, self.op2b, self.op3a, self.op3b), self.norms, strict=True
        ):
            xyz, features = layer(xyz, features)
            features = normalize_and_activate(features, norm)
        # 图 5 的 24 帧、2048 点在 op4 后保留 6 帧，每帧 128 个锚点。
        return self.op4(xyz, features)


class SegmentationEncoderOutput(NamedTuple):
    """按浅到深保留各级 (坐标, 特征)。注释依次列出帧数、每帧点数和特征宽度。"""

    level1: tuple[Tensor, Tensor]  # 3, N//4,    128，PSTTransOp2 的目标与跳连
    level2: tuple[Tensor, Tensor]  # 3, N//16,   256，PSTTransOp3 的目标与跳连
    level3: tuple[Tensor, Tensor]  # 1, N//64,   512，PSTTransOp4 的目标与跳连
    level4: tuple[Tensor, Tensor]  # 1, N//128, 1024，解码起点


class SegmentationEncoder(nn.Module):
    """表 2 的四层编码器。PSTOp3 汇聚三帧，语义分割以中间帧为锚帧，场景流以末帧为锚帧。"""

    def __init__(self, *, in_channels: int, radius: float, nsamples: int, anchor_last: bool = False) -> None:
        """in_channels 为附加特征宽度 C₀，radius 和 nsamples 分别为 r₀ 和 K。"""
        super().__init__()
        # 所有层 s_t=1、p=(0, 0)。只有 op3 的时间窗口跨越多帧。
        self.op1 = PSTOp(
            in_channels, (32, 32), 128, radius=radius, nsamples=nsamples, spatial_stride=4, temporal_radius=0
        )
        self.op2 = PSTOp(
            128, (64, 64), 256, radius=2 * radius, nsamples=nsamples, spatial_stride=4, temporal_radius=0
        )
        self.op3 = PSTOp(
            256,
            (128, 128),
            512,
            radius=4 * radius,
            nsamples=nsamples,
            spatial_stride=4,
            temporal_radius=1,
            anchor_last=anchor_last,
        )
        self.op4 = PSTOp(
            512, (256, 256), 1024, radius=8 * radius, nsamples=nsamples, spatial_stride=2, temporal_radius=0
        )
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in (128, 256, 512, 1024))

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> SegmentationEncoderOutput:
        """接收 (B, 3, N, 3) 及可选的 (B, 3, N, C₀)，返回四级编码结果。"""
        ops.check_xyz(xyz, sequence=True)
        if xyz.shape[1] != 3 or xyz.shape[2] < 128:
            raise ValueError("逐点预测需要 3 帧，每帧至少 128 个点")

        levels = []
        for layer, norm in zip((self.op1, self.op2, self.op3, self.op4), self.norms, strict=True):
            xyz, features = layer(xyz, features)
            features = normalize_and_activate(features, norm)
            levels.append((xyz, features))
        return SegmentationEncoderOutput(*levels)
