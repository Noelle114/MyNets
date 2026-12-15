"""论文 §3.3 和图 6 的 PST 转置卷积，用编码阶段保留的坐标恢复逐点特征。"""

import torch
from torch import Tensor, nn

from . import ops


def distribute_to_frames(
    coarse_xyz: Tensor,
    expanded_features: Tensor,
    *,
    target_frames: int,
    temporal_stride: int,
    temporal_padding: tuple[int, int],
) -> tuple[tuple[Tensor, Tensor], ...]:
    """图 6(b) 的时间分配。按目标帧顺序返回各帧的 (锚点坐标, 展开特征)。

    输入形状为 (B, L_c, M, 3) 和 (B, L_c, M, l, C_m)。
    第 t 帧的两个输出形状为 (B, S_t, 3) 和 (B, S_t, C_m)。
    """
    # 从展开特征读取 l，用目标帧数、l、步长和原编码层的左右填充重建 ops.temporal_windows。
    ops.check_xyz(coarse_xyz, sequence=True)
    if expanded_features.ndim != 5 or expanded_features.shape[:3] != coarse_xyz.shape[:3]:
        raise ValueError("展开特征应为与粗层坐标对齐的 (B, L_c, M, l, C_m)")
    if expanded_features.device != coarse_xyz.device:
        raise ValueError("展开特征与锚点必须在同一设备上")
    windows = ops.temporal_windows(
        target_frames,
        kernel_size=expanded_features.shape[3],
        stride=temporal_stride,
        padding=temporal_padding,
    )
    # 检查窗口数等于 L_c。将第 i 个窗口第 j 个位置的特征连同第 i 帧的锚点坐标送到对应目标帧。
    if len(windows) != coarse_xyz.shape[1]:
        raise ValueError("目标帧数与时间参数生成的窗口数必须等于粗层帧数")
    positions = [[] for _ in range(target_frames)]
    features = [[] for _ in range(target_frames)]
    for i, window in enumerate(windows):
        for j, t in enumerate(window):
            if t is not None:
                positions[t].append(coarse_xyz[:, i])  # (B, M, 3)
                features[t].append(expanded_features[:, i, :, j])  # (B, M, C_m)

    # 丢弃 None 对应的填充位置。多个窗口覆盖同一帧时沿点维拼接，保留各组锚点的独立坐标。
    # 按图 6 自检，3 个粗帧、l=3、步长 2、两侧各补 1 帧时，5 帧的 S_t 依次为 M、2M、M、2M、M。
    frames = []
    for points, values in zip(positions, features, strict=True):
        if points:
            frames.append((torch.cat(points, dim=1), torch.cat(values, dim=1)))
        else:
            # 步长过大或末尾不足一个窗口时，返回 S_t=0 的空点集，由空间插值补零。
            frames.append((coarse_xyz[:, 0, :0], expanded_features[:, 0, :0, 0]))
    return tuple(frames)


class PSTConvTranspose(nn.Module):
    """图 8 的 PSTConvTrans 层，依次执行时间展开、空间插值、跳连融合。"""

    temporal: nn.Linear
    spatial: nn.Linear
    radius: float
    temporal_kernel_size: int
    temporal_stride: int
    temporal_padding: tuple[int, int]
    skip_channels: int

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        *,
        radius: float,
        temporal_kernel_size: int,
        temporal_stride: int = 1,
        temporal_padding: tuple[int, int] = (0, 0),
        skip_channels: int = 0,
    ) -> None:
        """radius 用于式 (7) 的插值。时间参数沿用配对编码层的约定，skip_channels 只计跳连特征。"""
        # 初始化 nn.Module，检查通道、半径和时间参数。保存解码所需的核长 l、步长及左右裁剪量。
        super().__init__()
        if min(in_channels, mid_channels, out_channels) < 1 or skip_channels < 0 or radius <= 0:
            raise ValueError("通道数和插值半径必须为正，跳连通道数可以为零")
        ops.check_temporal_params(temporal_kernel_size, temporal_stride, temporal_padding)
        self.radius = radius
        self.temporal_kernel_size = temporal_kernel_size
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_padding
        self.skip_channels = skip_channels
        # 为式 (6) 注册逐锚点映射 T'，将 C_in 映射为 l * C_m，C_m = mid_channels。
        self.temporal = nn.Linear(in_channels, temporal_kernel_size * mid_channels, bias=False)
        # 为式 (7) 及跳连注册共享映射 S'，将插值特征与跳连的 C_m + skip_channels 映射到 C_out。
        self.spatial = nn.Linear(mid_channels + skip_channels, out_channels, bias=False)

    def forward(
        self,
        coarse_xyz: Tensor,
        coarse_features: Tensor,
        target_xyz: Tensor,
        skip_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """将粗层 (B, L_c, M, 3) 和 (B, L_c, M, C_in) 还原到给定的细层点集。

        target_xyz 为 (B, L, N, 3)，可选跳连为 (B, L, N, C_skip)。
        返回原顺序的 target_xyz 及其 (B, L, N, C_out) 特征。
        """
        # 检查粗层坐标与特征对齐，跳连的帧数、点数和通道数与目标层及配置一致。
        ops.check_xyz(coarse_xyz, sequence=True)
        ops.check_xyz(target_xyz, sequence=True)
        ops.check_features(coarse_xyz, coarse_features, self.temporal.in_features)
        ops.check_features(target_xyz, skip_features, self.skip_channels)
        if coarse_xyz.shape[0] != target_xyz.shape[0] or coarse_xyz.device != target_xyz.device:
            raise ValueError("粗层坐标与目标坐标的批次和设备必须一致")

        # 图 6(a) 用 temporal 展开每个粗点，重排成 (B, L_c, M, l, C_m)，保留时间偏移顺序。
        expanded = self.temporal(coarse_features).unflatten(-1, (self.temporal_kernel_size, -1))
        # 图 6(b) 调用 distribute_to_frames，以 target_xyz 的 L 为准分配展开后的锚点和特征。
        frames = distribute_to_frames(
            coarse_xyz,
            expanded,
            target_frames=target_xyz.shape[1],
            temporal_stride=self.temporal_stride,
            temporal_padding=self.temporal_padding,
        )
        # 图 6(c) 逐帧调用 ops.interpolate_features，从该帧的全部锚点向 N 个目标点插值。
        interpolated = [
            ops.interpolate_features(target_xyz[:, t], points, values, radius=self.radius)
            for t, (points, values) in enumerate(frames)
        ]
        # 按帧堆叠，沿末维拼入可选的 skip_features，经 spatial 投影后与目标坐标成对返回。
        features = torch.stack(interpolated, dim=1)  # L 个 (B, N, C_m) → (B, L, N, C_m)
        if skip_features is not None:
            features = torch.cat((features, skip_features), dim=-1)  # (B, L, N, C_m + C_skip)
        return target_xyz, self.spatial(features)  # (B, L, N, 3), (B, L, N, C_out)
