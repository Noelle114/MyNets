"""图 2(a) 的点管几何操作和式 (6) 的空间插值。坐标和特征均采用通道末置布局。"""

# PSTNet++ 与 PSTNet 的球内采样、空球掩码和逆距离平方插值一致。
# 两个包共用这些算子，点管内的特征编码由本包的 PSTOp 完成。
from pstnet.ops import (
    TubeSlice,
    check_features,
    check_temporal_params,
    check_xyz,
    group_tube_slice,
    interpolate_features,
    sample_anchors,
)

__all__ = [
    "TubeSlice",
    "check_features",
    "check_temporal_params",
    "check_xyz",
    "group_tube_slice",
    "interpolate_features",
    "sample_anchors",
    "temporal_windows",
]


def temporal_windows(
    num_frames: int,
    *,
    temporal_radius: int,
    stride: int,
    padding: tuple[int, int],
) -> tuple[tuple[int | None, ...], ...]:
    """按 §3.1 返回各点管的帧下标，采用零基索引，None 表示时间填充。

    图 2 的 L=5、r_t=1、s_t=2、p=(1, 1) 对应
    ((None, 0, 1), (1, 2, 3), (3, 4, None))。
    """
    width = 2 * temporal_radius + 1
    check_temporal_params(width, stride, padding)
    left, right = padding
    # 表 2 允许左右填充不对称。要求最后一个完整窗口恰好覆盖到填充后的末尾。
    span = num_frames + left + right - width
    if span < 0 or span % stride:
        raise ValueError("填充后的帧数需容纳至少一个时间窗口，且减去窗口宽度后能被时间步长整除")

    frames = (None,) * left + tuple(range(num_frames)) + (None,) * right
    return tuple(frames[start : start + width] for start in range(0, span + 1, stride))
