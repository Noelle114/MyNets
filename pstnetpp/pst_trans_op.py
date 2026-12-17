"""§3.3 和式 (6) 的 PSTTransOp。先恢复时间分辨率，再向原有点集传播特征。"""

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
    """将 (B, L_c, M, 3) 和 (B, L_c, M, W, C_m) 分配到各目标帧。

    第 t 帧得到 (B, S_t, 3) 的坐标和 (B, S_t, C_m) 的特征。S_t 取决于窗口重叠次数。
    """
    ops.check_xyz(coarse_xyz, sequence=True)
    if expanded_features.ndim != 5 or expanded_features.shape[:3] != coarse_xyz.shape[:3]:
        raise ValueError("时间展开特征应为与粗坐标对齐的 (B, L_c, M, W, C_m)")
    if expanded_features.device != coarse_xyz.device or not expanded_features.is_floating_point():
        raise ValueError("时间展开特征须为与粗坐标同设备的浮点张量")
    width = expanded_features.shape[3]
    if width % 2 != 1:
        raise ValueError("时间窗口宽度须为正奇数")
    windows = ops.temporal_windows(
        target_frames, temporal_radius=width // 2, stride=temporal_stride, padding=temporal_padding
    )
    if len(windows) != coarse_xyz.shape[1]:
        raise ValueError("根据目标帧数恢复出的时间窗口数与粗层帧数不符")

    # 反查每个目标帧 t 来自哪些粗帧 i 和时间分支 j。跳过对应时间填充的分支。
    sources = [[] for _ in range(target_frames)]
    for i, window in enumerate(windows):
        for j, t in enumerate(window):
            if t is not None:
                sources[t].append((i, j))

    frames = []
    for slots in sources:
        if not slots:
            # 步长大于窗口宽度时可能有帧未被覆盖。空点集插值为零。
            frames.append((coarse_xyz[:, 0, :0], expanded_features[:, 0, :0, 0]))
            continue
        # 不同窗口的锚点位置可能不同，按相同顺序拼接源坐标和特征，在空间插值时再聚合。
        points = torch.cat([coarse_xyz[:, i] for i, _ in slots], dim=1)
        values = torch.cat([expanded_features[:, i, :, j] for i, j in slots], dim=1)
        frames.append((points, values))
    return tuple(frames)


class PSTTransOp(nn.Module):
    """表 2 的一个解码层，将粗层特征还原至目标坐标，并融合该分辨率的跳连。"""

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        *,
        radius: float,
        temporal_radius: int,
        temporal_stride: int = 1,
        temporal_padding: tuple[int, int] = (0, 0),
        skip_channels: int = 0,
    ) -> None:
        """mid_channels 和 out_channels 分别对应 T-MLP' 和 S-MLP' 的输出宽度。"""
        super().__init__()
        if min(in_channels, mid_channels, out_channels) < 1 or skip_channels < 0 or radius <= 0:
            raise ValueError("映射宽度和插值半径须为正，跳连通道数不能为负")
        width = 2 * temporal_radius + 1
        ops.check_temporal_params(width, temporal_stride, temporal_padding)
        self.radius = radius
        self.temporal_radius = temporal_radius
        self.temporal_stride = temporal_stride
        self.temporal_padding = temporal_padding
        self.skip_channels = skip_channels
        self.temporal_mlps = nn.ModuleList(
            nn.Linear(in_channels, mid_channels, bias=False) for _ in range(width)
        )
        self.spatial_mlp = nn.Linear(mid_channels + skip_channels, out_channels, bias=False)

    def forward(
        self,
        coarse_xyz: Tensor,
        coarse_features: Tensor,
        target_xyz: Tensor,
        skip_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """从 (B, L_c, M, 3) 和 (B, L_c, M, C_in) 恢复目标点的特征。

        target_xyz 为 (B, L, N, 3)，可选跳连为 (B, L, N, C_skip)。
        返回原顺序的 target_xyz 和 (B, L, N, C_out)。
        """
        ops.check_xyz(coarse_xyz, sequence=True)
        ops.check_xyz(target_xyz, sequence=True)
        ops.check_features(coarse_xyz, coarse_features, self.temporal_mlps[0].in_features)
        ops.check_features(target_xyz, skip_features, self.skip_channels)
        if coarse_xyz.shape[0] != target_xyz.shape[0] or coarse_xyz.device != target_xyz.device:
            raise ValueError("粗层和目标层的批次及设备必须一致")

        # 式 (6) 每个 T-MLP'_k 都接收同一份粗层特征，各自生成一个偏移处的特征。
        expanded = torch.stack(
            [mlp(coarse_features) for mlp in self.temporal_mlps], dim=3
        )  # (B, L_c, M, W, C_m)
        frames = distribute_to_frames(
            coarse_xyz,
            expanded,
            target_frames=target_xyz.shape[1],
            temporal_stride=self.temporal_stride,
            temporal_padding=self.temporal_padding,
        )
        # 在每个目标帧内独立做逆距离平方插值，再拼接逐点跳连，保留原始目标点序。
        interpolated = [
            ops.interpolate_features(target_xyz[:, t], points, values, radius=self.radius)
            for t, (points, values) in enumerate(frames)
        ]
        features = torch.stack(interpolated, dim=1)
        if skip_features is not None:
            features = torch.cat((features, skip_features), dim=-1)
        return target_xyz, self.spatial_mlp(features)
