"""PSTNet 的时间窗口、锚点采样、点管切片和空间插值接口。"""

from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import Tensor

from pointnetpp.ops import farthest_point_sample, index_points


class TubeSlice(NamedTuple):
    """一个时间位置上，M 个锚点各自的球邻域。K 为每个球的采样点数。"""

    offsets: Tensor  # (B, M, K, 3)，邻居坐标减锚点坐标
    features: Tensor | None  # (B, M, K, C)，与 offsets 共用邻居索引
    valid: Tensor  # (B, M)，布尔型，表示该球内至少有一个真实点


def check_xyz(xyz: Tensor, *, sequence: bool) -> None:
    """检查单帧或序列的坐标布局，允许解码时某帧没有源锚点。"""
    if xyz.ndim != (4 if sequence else 3) or xyz.shape[-1] != 3 or not xyz.is_floating_point():
        shape = "(B, L, N, 3)" if sequence else "(B, N, 3)"
        raise ValueError(f"XYZ 应为形状 {shape} 的浮点张量")


def check_features(xyz: Tensor, features: Tensor | None, channels: int | None = None) -> None:
    """坐标和特征共用批次、帧和点的索引，只有最后一维不同。"""
    if features is None:
        if channels:
            raise ValueError(f"需要提供 {channels} 个通道的逐点特征")
        return
    if features.ndim != xyz.ndim or features.shape[:-1] != xyz.shape[:-1]:
        raise ValueError("附加特征应与坐标逐点对齐")
    if channels == 0 or (channels is not None and features.shape[-1] != channels):
        raise ValueError(f"期望的附加特征通道数为 {channels}，纯 XYZ 输入时请省略特征")
    if features.device != xyz.device or not features.is_floating_point():
        raise ValueError("逐点特征应为与坐标同设备的浮点张量")


def check_temporal_params(kernel_size: int, stride: int, padding: tuple[int, int]) -> None:
    """限制两侧填充，使每个窗口的中间帧都落在原序列中。"""
    if kernel_size < 1 or kernel_size % 2 == 0 or stride < 1:
        raise ValueError("时间核长必须是正奇数，时间步长必须为正")
    if len(padding) != 2 or any(p < 0 or p > kernel_size // 2 for p in padding):
        raise ValueError("左右时间填充均应在 [0, kernel_size // 2] 内")


def temporal_windows(
    num_frames: int,
    *,
    kernel_size: int,
    stride: int,
    padding: tuple[int, int],
) -> tuple[tuple[int | None, ...], ...]:
    """生成图 2(a) 的有序帧索引，窗口正中是锚帧，None 表示时间填充。

    例如 L=5、核长 3、步长 2、左右各补 1 帧时，返回
    ((None, 0, 1), (1, 2, 3), (3, 4, None))。
    """
    # 按 §3.2.2 检查 L 和步长为正、核长 l 为正奇数，左右填充均在 [0, l//2]。
    check_temporal_params(kernel_size, stride, padding)
    if num_frames < 1:
        raise ValueError("点云序列至少需要一帧")
    # 计算 L_out = (L + p_left + p_right - l) // stride + 1，拒绝没有完整窗口的输入。
    left, right = padding
    length = (num_frames + left + right - kernel_size) // stride + 1
    if length < 1:
        raise ValueError("填充后的序列短于时间卷积核")

    # 第 i 个窗口从原序列的 i*stride - p_left 开始，按时间顺序列出 l 个位置。
    # 越界位置记为 None，确保中间位置为真实帧。解码时按同一映射找回目标帧。
    frames = (None,) * left + tuple(range(num_frames)) + (None,) * right
    return tuple(frames[i * stride : i * stride + kernel_size] for i in range(length))


def sample_anchors(xyz: Tensor, *, spatial_stride: int) -> Tensor:
    """从单个锚帧 (B, N, 3) 取出锚点坐标 (B, M, 3)，M = N // spatial_stride。"""
    # 检查 1 <= spatial_stride <= N，按图 2(a) 计算每帧的 M。
    check_xyz(xyz, sequence=False)
    if not 1 <= spatial_stride <= xyz.shape[1]:
        raise ValueError("空间采样率必须在 1 和每帧点数之间")
    if spatial_stride == 1:
        return xyz  # 全部点都是锚点，保留原来的顺序。
    # 可复用 pointnetpp.ops.farthest_point_sample 和 index_points，在各批次内独立执行 FPS 和取点。
    # 仅在窗口的锚帧采样一次。相邻帧的查询中心沿用这些 XYZ，点索引只在本帧有效。
    indices = farthest_point_sample(xyz, xyz.shape[1] // spatial_stride)  # (B, M)
    return index_points(xyz, indices)  # (B, N, 3) → (B, M, 3)


def _distance_blocks(queries: Tensor, sources: Tensor) -> Iterator[Tensor]:
    """沿查询点分块产生 (B, Q, S) 的平方距离，限制单次距离矩阵的大小。"""
    dtype = torch.promote_types(torch.promote_types(queries.dtype, sources.dtype), torch.float32)
    sources = sources.to(dtype)
    # 约 400 万个距离占 16 MiB (float32)。直接计算坐标差，保证重合点距离为零。
    block_size = max(1, (4 * 1024**2) // max(1, sources.shape[0] * sources.shape[1]))
    for block in queries.split(block_size, dim=1):
        distances = torch.cdist(block.to(dtype), sources, compute_mode="donot_use_mm_for_euclid_dist")
        yield distances.square()


def group_tube_slice(
    xyz: Tensor,
    anchors: Tensor,
    features: Tensor | None = None,
    *,
    radius: float,
    nsamples: int,
) -> TubeSlice:
    """在窗口内的一帧上构造图 2(b) 的点管切片。

    xyz 为该帧的 (B, N, 3)，anchors 为锚帧的 (B, M, 3)，
    features 为该帧可选的 (B, N, C)。返回的每个球保留 K = nsamples 个位置。
    """
    # 检查半径和 K 为正，确认坐标和特征的批次、点数及设备对齐。
    check_xyz(xyz, sequence=False)
    check_xyz(anchors, sequence=False)
    if radius <= 0 or nsamples < 1 or xyz.shape[1] < 1:
        raise ValueError("半径、邻居数和每帧点数都必须为正")
    if anchors.shape[0] != xyz.shape[0] or anchors.device != xyz.device:
        raise ValueError("锚点与当前帧的批次和设备必须一致")
    check_features(xyz, features)

    # 计算锚点到本帧各点的平方距离，筛出距离平方 <= radius**2 的候选点。
    # 按附录 C 在球内随机取 K 个点，非空但不足 K 时随机重复球内点，空球标为无效。
    index_blocks, valid_blocks = [], []
    with torch.no_grad():
        slots = torch.arange(nsamples, device=xyz.device)
        for dist2 in _distance_blocks(anchors, xyz):
            # 球内点按随机分数排序，球外点排在末尾。(B, Q, N) → (B, Q, min(K, N))
            scores = torch.rand_like(dist2).masked_fill_(dist2 > radius**2, -1)
            scores, candidates = scores.topk(min(nsamples, xyz.shape[1]), dim=-1)
            count = (scores >= 0).sum(dim=-1, keepdim=True)  # (B, Q, 1)
            # 前 count 个位置无放回采样，其余位置从已选邻居中有放回采样。
            random_slots = (torch.rand((*count.shape[:2], nsamples), device=xyz.device) * count).long()
            selected = torch.where(slots < count, slots, random_slots)
            index_blocks.append(candidates.gather(-1, selected))
            valid_blocks.append(count.squeeze(-1) > 0)

    # 用同一组索引收集 XYZ 和可选特征，计算相对锚点的位移，保留特征原值。
    # 空球用零占位并返回 valid 掩码，避免将球外点引入式 (5) 的求和。
    indices = torch.cat(index_blocks, dim=1)  # (B, M, K)
    valid = torch.cat(valid_blocks, dim=1)  # (B, M)
    empty = ~valid[..., None, None]  # (B, M, 1, 1)，同时广播到邻居维和通道维
    offsets = index_points(xyz, indices) - anchors.unsqueeze(2)  # (B, M, K, 3)
    grouped = None if features is None else index_points(features, indices).masked_fill(empty, 0)
    return TubeSlice(offsets.masked_fill(empty, 0), grouped, valid)


def interpolate_features(
    target_xyz: Tensor,
    source_xyz: Tensor,
    source_features: Tensor,
    *,
    radius: float,
) -> Tensor:
    """按式 (7) 在同一目标帧内插值，返回与 target_xyz 顺序一致的 (B, N, C_m)。

    target_xyz 为 (B, N, 3)。时间展开后落入该帧的所有锚点及特征分别为
    source_xyz (B, S, 3) 和 source_features (B, S, C_m)，S 可以随帧变化。
    """
    check_xyz(target_xyz, sequence=False)
    check_xyz(source_xyz, sequence=False)
    check_features(source_xyz, source_features)
    if target_xyz.shape[0] != source_xyz.shape[0] or target_xyz.device != source_xyz.device:
        raise ValueError("源点与目标点的批次和设备必须一致")
    if radius <= 0:
        raise ValueError("插值半径必须为正")

    # 逐目标点查找半径内的源锚点，计算平方距离 d²。点数多时可分块计算。
    blocks = []
    for dist2 in _distance_blocks(target_xyz, source_xyz):
        # 对非零距离使用 1/d²，沿源点维归一化后对特征加权求和，保留批次维和目标点维。
        coincident = dist2 == 0
        weights = dist2.masked_fill(coincident, 1).reciprocal().masked_fill(dist2 > radius**2, 0)
        # 有重合锚点时只平均这些锚点的特征。空邻域约定输出零，避免分母为零。
        weights = torch.where(coincident.any(dim=-1, keepdim=True), coincident.to(weights.dtype), weights)
        total = weights.sum(dim=-1, keepdim=True)
        weights = weights / total.masked_fill(total == 0, 1)
        # (B, Q, S) @ (B, S, C_m) → (B, Q, C_m)，无需构造四维的逐邻居特征。
        blocks.append(torch.bmm(weights.to(source_features.dtype), source_features))
    # 这里仅返回插值结果，跳连拼接及共享映射 S' 交给 PSTConvTranspose。
    return torch.cat(blocks, dim=1)  # (B, N, C_m)
