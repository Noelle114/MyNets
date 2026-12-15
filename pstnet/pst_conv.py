"""论文图 2 的点时空卷积。先在每帧内编码空间结构，再沿点管建模时间变化。"""

from collections.abc import Sequence
from itertools import pairwise

import torch
from torch import Tensor, nn

from . import ops
from .ops import TubeSlice


class SpatialConv(nn.Module):
    """图 2(b)、式 (5) 的轻量空间卷积，所有帧和锚点共享参数。"""

    displacement: nn.Linear
    feature: nn.Linear | None
    refinement: nn.Sequential

    def __init__(self, in_channels: int, spatial_channels: Sequence[int]) -> None:
        """in_channels 只计附加特征。spatial_channels 按顺序给出图中 C_m 的各级宽度。"""
        # 初始化 nn.Module，检查 in_channels >= 0，空间通道序列非空且各项为正。
        super().__init__()
        if in_channels < 0 or not spatial_channels or min(spatial_channels) < 1:
            raise ValueError("输入特征数不能为负，空间通道序列须非空且各项为正")
        self.in_channels = in_channels
        # 注册位移映射 θ_d，将 3 维相对坐标映射到第一个宽度。纯 XYZ 输入只保留这一路。
        self.displacement = nn.Linear(3, spatial_channels[0], bias=False)
        # 有附加特征时注册共享映射 θ_s，将 C_in 也映射到第一个宽度，供逐元素相乘。
        self.feature = nn.Linear(in_channels, spatial_channels[0], bias=False) if in_channels else None
        # 图 7 的 C_m 只有一项。图 8 的第二项用额外的逐邻居共享映射衔接，最后宽度记作 C_m。
        layers = []
        for c_in, c_out in pairwise(spatial_channels):
            layers.extend([nn.ReLU(), nn.Linear(c_in, c_out, bias=False)])
        self.refinement = nn.Sequential(*layers)

    def forward(self, neighbors: TubeSlice) -> Tensor:
        """把一帧的 (B, M, K, 3) 位移和可选邻居特征编码成 (B, M, C_m)。"""
        # 确认特征是否存在及其宽度与构造参数一致。用 θ_d 投影每个邻居的位移。
        offsets, features, valid = neighbors
        if offsets.ndim != 4 or offsets.shape[-1] != 3 or valid.shape != offsets.shape[:2]:
            raise ValueError("位移应为 (B, M, K, 3)，有效邻域掩码应为 (B, M)")
        if valid.dtype != torch.bool or valid.device != offsets.device:
            raise ValueError("有效邻域掩码应为与位移同设备的布尔张量")
        ops.check_features(offsets, features, self.in_channels)
        embedded = self.displacement(offsets)  # (B, M, K, 3) → (B, M, K, C_m1)
        # 若有特征，用 θ_s 投影后与位移投影逐通道相乘，实现式 (5) 的分解，避免显式生成动态矩阵。
        if self.feature is not None and features is not None:
            embedded = embedded * self.feature(features)
        # 应用剩余的共享映射，沿 K 维求和得到每个锚点的空间特征 M_t。
        spatial = self.refinement(embedded).sum(dim=2)  # (B, M, K, C_m) → (B, M, C_m)
        # 按 valid 将空球的输出置零，保持 M 个锚点的顺序，留给后续时间卷积。
        return spatial.masked_fill(~valid.unsqueeze(-1), 0)


class TemporalConv(nn.Module):
    """图 2(c)、式 (4) 的时间卷积。每个输入已经是一个完整的时间窗口。"""

    conv: nn.Conv1d

    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int) -> None:
        """定义从 C_m 到 C_out 的时间核，核长 l = kernel_size。"""
        # 初始化 nn.Module，检查通道数为正、l 为正奇数。
        super().__init__()
        ops.check_temporal_params(kernel_size, 1, (0, 0))
        if min(in_channels, out_channels) < 1:
            raise ValueError("时间卷积的输入和输出通道数必须为正")
        # 注册长度为 l 的一维卷积，每个时间偏移学习独立的 C_out × C_m 权重 T_k。
        # 窗口选择已处理时间步长和填充，卷积内部用步长 1、填充 0，使每个窗口仅输出一次。
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, bias=False)

    def forward(self, spatial_features: Tensor) -> Tensor:
        """接收按时间排列的 (B, M, l, C_m)，返回 (B, M, C_out)。"""
        # 将 B 和 M 合并，调整成 (B*M, C_m, l)，同一行始终对应同一条点管。
        expected = (self.conv.kernel_size[0], self.conv.in_channels)
        if spatial_features.ndim != 4 or spatial_features.shape[-2:] != expected:
            raise ValueError(f"时间卷积输入应为 (B, M, {expected[0]}, {expected[1]})")
        batch, nanchors = spatial_features.shape[:2]
        tubes = spatial_features.flatten(0, 1).transpose(1, 2)
        # 沿 l 维卷积得到 (B*M, C_out, 1)，仅移除长度为 1 的时间维，再拆回 B、M。
        # l=1 时仍需完成 C_m → C_out 的映射。B 或 M 为 1 时保留对应维度。
        return self.conv(tubes).squeeze(-1).unflatten(0, (batch, nanchors))


class PSTConv(nn.Module):
    """一个 PST 卷积层，返回下一级所需的锚点坐标和时空特征。"""

    radius: float
    nsamples: int
    spatial_stride: int
    temporal_kernel_size: int
    temporal_stride: int
    temporal_padding: tuple[int, int]
    spatial: SpatialConv
    temporal: TemporalConv

    def __init__(
        self,
        in_channels: int,
        spatial_channels: Sequence[int],
        out_channels: int,
        *,
        radius: float,
        nsamples: int,
        spatial_stride: int,
        temporal_kernel_size: int,
        temporal_stride: int = 1,
        temporal_padding: tuple[int, int] = (0, 0),
    ) -> None:
        """配置空间半径 r、邻居数 K、空间采样率 s_s 以及时间核长 l、步长 s_t、左右填充 p。"""
        # 初始化 nn.Module，保存空间和时间采样参数，保留左右填充的顺序以支持 (1, 0)。
        super().__init__()
        if radius <= 0 or nsamples < 1 or spatial_stride < 1:
            raise ValueError("搜索半径、邻居数和空间采样率必须为正")
        ops.check_temporal_params(temporal_kernel_size, temporal_stride, temporal_padding)
        self.radius = radius
        self.nsamples = nsamples
        self.spatial_stride = spatial_stride
        self.temporal_kernel_size = temporal_kernel_size
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_padding
        # 以 C_in 和空间宽度序列构造 SpatialConv，将其末级宽度作为 TemporalConv 的输入通道。
        # 以 l 和 C_out 配置 TemporalConv。两个子模块都在所有窗口间共享，层间激活由编码器处理。
        self.spatial = SpatialConv(in_channels, spatial_channels)
        self.temporal = TemporalConv(spatial_channels[-1], out_channels, kernel_size=temporal_kernel_size)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """接收 (B, L, N, 3) 坐标和可选的 (B, L, N, C_in) 特征。

        返回 (B, L_out, M, 3) 和 (B, L_out, M, C_out)，
        L_out 为有效窗口数，M = N // spatial_stride。
        """
        # 校验输入维度，调用 ops.temporal_windows 得到每个输出帧使用的输入帧索引。
        ops.check_xyz(xyz, sequence=True)
        ops.check_features(xyz, features, self.spatial.in_channels)
        batch, length = xyz.shape[:2]
        windows = ops.temporal_windows(
            length,
            kernel_size=self.temporal_kernel_size,
            stride=self.temporal_stride,
            padding=self.temporal_padding,
        )
        # 对每个窗口，在正中帧用 ops.sample_anchors 取 M 个中心，直接保留其坐标作为输出 XYZ。
        # 将锚帧并入批次，一次并行采样。(B, L_out, N, 3) → (B*L_out, N, 3)
        middle = self.temporal_kernel_size // 2
        anchor_frames = xyz[:, [window[middle] for window in windows]].flatten(0, 1)
        anchors = ops.sample_anchors(anchor_frames, spatial_stride=self.spatial_stride)
        anchors = anchors.unflatten(0, (batch, len(windows)))  # (B, L_out, M, 3)

        outputs = []
        for i, window in enumerate(windows):
            # 按窗口顺序逐帧调用 ops.group_tube_slice 和 spatial，各帧共用中心坐标、独立查询邻居。
            slices = []
            for t in window:
                if t is None:
                    slices.append(None)
                    continue
                neighbors = ops.group_tube_slice(
                    xyz[:, t],
                    anchors[:, i],
                    None if features is None else features[:, t],
                    radius=self.radius,
                    nsamples=self.nsamples,
                )
                slices.append(self.spatial(neighbors))  # (B, M, C_m)
            # 对 None 位置填入同设备同类型的零空间特征，按时间堆成 (B, M, l, C_m)。
            tube = torch.stack([x if x is not None else torch.zeros_like(slices[middle]) for x in slices], dim=2)
            # 用 temporal 将每条点管压成一个特征。分别沿输出时间维堆叠各窗口的坐标和特征。
            outputs.append(self.temporal(tube))  # (B, M, C_out)
        return anchors, torch.stack(outputs, dim=1)  # 特征 (B, L_out, M, C_out)
