"""图 2、式 (1) 的 PSTOp。先在各帧内提取空间特征，再按时间偏移聚合。"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from pstnet.encoder import normalize_and_activate

from . import ops
from .ops import TubeSlice


class _SpatialActivation(nn.Module):
    """在 S-MLP 的相邻映射之间对末维通道做 BN 和 ReLU。"""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)

    def forward(self, features: Tensor) -> Tensor:
        # (B, M, K, C) 与编码层的 (B, L, N, C) 采用相同的归一化布局。
        return normalize_and_activate(features, self.norm)


class SpatialOp(nn.Module):
    """图 2(b) 的共享 S-MLP 和球内逐通道最大池化。"""

    def __init__(self, in_channels: int, spatial_channels: Sequence[int]) -> None:
        """in_channels 只计附加特征，spatial_channels 给出 S-MLP 的各层宽度。"""
        super().__init__()
        if in_channels < 0 or not spatial_channels or min(spatial_channels) < 1:
            raise ValueError("附加特征通道数不能为负，空间宽度序列须非空且各项为正")
        self.in_channels = in_channels
        self.out_channels = spatial_channels[-1]
        # 邻居特征 F 与 Δxyz 一同输入，各帧、锚点和邻居共享参数。
        width = in_channels + 3
        layers = []
        for i, channels in enumerate(spatial_channels):
            if i:
                layers.append(_SpatialActivation(width))
            layers.append(nn.Linear(width, channels, bias=False))
            width = channels
        self.mlp = nn.Sequential(*layers)

    def forward(self, neighbors: TubeSlice) -> Tensor:
        """对切片内的每个锚点聚合 K 个邻居，输出 (B, M, C_m) 的空间特征。"""
        offsets, features, valid = neighbors
        if (
            offsets.ndim != 4
            or offsets.shape[2] < 1
            or offsets.shape[-1] != 3
            or not offsets.is_floating_point()
        ):
            raise ValueError("邻居位移应为 (B, M, K, 3) 的浮点张量，且 K 为正")
        if valid.shape != offsets.shape[:2] or valid.dtype != torch.bool or valid.device != offsets.device:
            raise ValueError("球邻域掩码应为与位移同设备的 (B, M) 布尔张量")
        ops.check_features(offsets, features, self.in_channels)

        inputs = offsets if features is None else torch.cat((features, offsets), dim=-1)
        if self.training and len(self.mlp) > 1:
            # 多层 S-MLP 中的 BN 只统计非空邻域。合并批次和锚点，保留每个球内的 K 个邻居。
            grouped = inputs[valid].unsqueeze(0)  # (1, 有效球数, K, C_in+3)
            pooled = self.mlp(grouped).amax(dim=2).squeeze(0)
            spatial = pooled.new_zeros((*valid.shape, self.out_channels))
            spatial[valid] = pooled
            return spatial

        # 式 (1) 只沿邻居维归约。单层映射和推理阶段都无需计算当前批次的统计量。
        spatial = self.mlp(inputs).amax(dim=2)  # (B, M, K, C_m) → (B, M, C_m)
        return spatial.masked_fill(~valid.unsqueeze(-1), 0)


class TemporalOp(nn.Module):
    """图 2(c) 的时间操作。每个相对偏移 k 有独立的 T-MLP_k。"""

    def __init__(self, in_channels: int, out_channels: int, *, temporal_radius: int) -> None:
        """输入宽度为 S-MLP 的末级宽度 C_m，输出宽度为表 2 的 T-MLP 单层宽度。"""
        super().__init__()
        if min(in_channels, out_channels) < 1 or temporal_radius < 0:
            raise ValueError("时间映射的输入输出宽度须为正，时间半径不能为负")
        # 位置从早到晚排列。r_t=0 时仍需一次 C_m → C_out 映射。
        self.mlps = nn.ModuleList(
            nn.Linear(in_channels, out_channels, bias=False) for _ in range(2 * temporal_radius + 1)
        )

    def forward(self, spatial_features: Tensor, valid: Tensor) -> Tensor:
        """接收 (B, M, W, C_m) 和布尔掩码 (B, M, W)，返回 (B, M, C_out)。"""
        expected = (len(self.mlps), self.mlps[0].in_features)
        if (
            spatial_features.ndim != 4
            or spatial_features.shape[-2:] != expected
            or not spatial_features.is_floating_point()
        ):
            raise ValueError(f"点管时间宽度和特征宽度应为 {expected}")
        if (
            valid.shape != spatial_features.shape[:3]
            or valid.dtype != torch.bool
            or valid.device != spatial_features.device
        ):
            raise ValueError("时间掩码应为与空间特征同设备的 (B, M, W) 布尔张量")

        # 式 (1) 将每个偏移的空间特征独立映射，屏蔽填充和空球后沿窗口轴求和。
        outputs = []
        for j, mlp in enumerate(self.mlps):
            projected = mlp(spatial_features[:, :, j])
            outputs.append(projected.masked_fill(~valid[:, :, j, None], 0))
        return torch.stack(outputs, dim=2).sum(dim=2)


class PSTOp(nn.Module):
    """从点云序列生成锚点坐标 P' 和时空特征 F'。场景流可选择窗口末帧作锚帧。"""

    def __init__(
        self,
        in_channels: int,
        spatial_channels: Sequence[int],
        out_channels: int,
        *,
        radius: float,
        nsamples: int,
        spatial_stride: int,
        temporal_radius: int,
        temporal_stride: int = 1,
        temporal_padding: tuple[int, int] = (0, 0),
        anchor_last: bool = False,
    ) -> None:
        """依次配置 r_s、K、s_s、r_t、s_t 和左右填充 (p_left, p_right)。"""
        super().__init__()
        if radius <= 0 or nsamples < 1 or spatial_stride < 1:
            raise ValueError("空间半径、邻居数和空间采样率须为正")
        ops.check_temporal_params(2 * temporal_radius + 1, temporal_stride, temporal_padding)
        if anchor_last and temporal_padding[1]:
            raise ValueError("以窗口末帧为锚帧时不能在右侧填充")
        self.radius = radius
        self.nsamples = nsamples
        self.spatial_stride = spatial_stride
        self.temporal_radius = temporal_radius
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_padding
        self.anchor_last = anchor_last
        self.spatial = SpatialOp(in_channels, spatial_channels)
        self.temporal = TemporalOp(self.spatial.out_channels, out_channels, temporal_radius=temporal_radius)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """输入 (B, L, N, 3) 及可选的 (B, L, N, C_in)。

        返回坐标 (B, L_out, M, 3) 和特征 (B, L_out, M, C_out)，M = N // s_s。
        """
        ops.check_xyz(xyz, sequence=True)
        ops.check_features(xyz, features, self.spatial.in_channels)
        batch, length = xyz.shape[:2]
        windows = ops.temporal_windows(
            length,
            temporal_radius=self.temporal_radius,
            stride=self.temporal_stride,
            padding=self.temporal_padding,
        )

        # 图 2(a) 合并批次和窗口，在每个锚帧独立执行一次 FPS。跨帧传递坐标，点索引只在本帧有效。
        anchor_index = -1 if self.anchor_last else self.temporal_radius
        anchor_frames = xyz[:, [window[anchor_index] for window in windows]]
        anchors = ops.sample_anchors(anchor_frames.flatten(0, 1), spatial_stride=self.spatial_stride)
        anchors = anchors.unflatten(0, (batch, len(windows)))  # (B, L_out, M, 3)

        outputs = []
        for window, centers in zip(windows, anchors.unbind(dim=1), strict=True):
            # 图 2(b) 每帧独立查找球内邻居，各帧共享空间映射。填充位置不参与采样。
            slices, masks = [], []
            for t in window:
                if t is None:
                    slices.append(centers.new_zeros((*centers.shape[:2], self.spatial.out_channels)))
                    masks.append(torch.zeros(centers.shape[:2], dtype=torch.bool, device=xyz.device))
                    continue
                neighbors = ops.group_tube_slice(
                    xyz[:, t],
                    centers,
                    None if features is None else features[:, t],
                    radius=self.radius,
                    nsamples=self.nsamples,
                )
                slices.append(self.spatial(neighbors))
                masks.append(neighbors.valid)

            # 图 2(c) 堆成 (B, M, W, C_m) 和 (B, M, W)，每条点管输出一个时空特征。
            outputs.append(self.temporal(torch.stack(slices, dim=2), torch.stack(masks, dim=2)))
        return anchors, torch.stack(outputs, dim=1)
