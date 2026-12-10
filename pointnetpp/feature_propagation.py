"""分割解码器中的特征传播（FP），对应论文图 2 与 §3.4。"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn

from .ops import interpolate_features


class FeaturePropagation(nn.Module):
    """插值粗层特征，拼接细层跳连，再应用逐点共享 MLP（unit PointNet）。"""

    mlp: nn.Sequential

    def __init__(self, in_channels: int, mlp_channels: Sequence[int]) -> None:
        """in_channels 为粗层特征与跳连特征的通道数之和。"""
        super().__init__()
        channels = (in_channels, *mlp_channels)
        # kernel_size=1 保持点数不变，每个点使用相同的 MLP 融合插值特征和跳连。
        layers: list[nn.Module] = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            layers.append(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm1d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        fine_xyz: Tensor,
        coarse_xyz: Tensor | None,
        coarse_features: Tensor,
        skip_features: Tensor | None = None,
    ) -> Tensor:
        """将粗层的 M 个采样点的特征传播到细层的 N 个点。

        Parameters
        ----------
        fine_xyz : Tensor
            细层点坐标，形状为 ``(B, N, 3)``。
        coarse_xyz : Tensor or None
            粗层点坐标，形状为 ``(B, M, 3)``。传播全局特征时传入 ``None``。
        coarse_features : Tensor
            粗层特征，形状为 ``(B, M, C_coarse)``。全局特征的 ``M = 1``。
        skip_features : Tensor or None
            细层跳连特征，形状为 ``(B, N, C_skip)``。

        Returns
        -------
        Tensor
            与细层点对齐的特征，形状为 ``(B, N, C_out)``。
        """
        if coarse_xyz is None:
            # 全局特征在每个细层点上相同，可以直接广播，不需要查找几何近邻。
            propagated = coarse_features.expand(-1, fine_xyz.shape[1], -1)
        else:
            propagated = interpolate_features(fine_xyz, coarse_xyz, coarse_features)

        if skip_features is not None:
            propagated = torch.cat((propagated, skip_features), dim=-1)
        # Conv1d 以 (B, C, N) 布局运行，输出转回模型统一的 (B, N, C_out)。
        return self.mlp(propagated.transpose(1, 2)).transpose(1, 2)
