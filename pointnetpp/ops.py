"""集合抽象与特征传播共用的点云张量操作。"""

import torch
from torch import Tensor


def square_distance(query_xyz: Tensor, source_xyz: Tensor) -> Tensor:
    """计算各批次内查询点与源点的成对平方欧氏距离。

    Parameters
    ----------
    query_xyz : Tensor
        查询点的 XYZ 坐标，形状为 ``(B, M, 3)``。
    source_xyz : Tensor
        源点的 XYZ 坐标，形状为 ``(B, N, 3)``。

    Returns
    -------
    Tensor
        平方距离，形状为 ``(B, M, N)``，最后一维对应源点。
    """
    # 展开 ||q - s||² = ||q||² + ||s||² - 2(q · s)，避免构造 (B, M, N, 3) 的坐标差。
    dist2 = (
        query_xyz.pow(2).sum(dim=-1, keepdim=True)
        + source_xyz.pow(2).sum(dim=-1, keepdim=True).transpose(-2, -1)
        - 2 * query_xyz @ source_xyz.transpose(-2, -1)
    )
    # 将浮点舍入产生的负值截为零。
    return dist2.clamp_min(0.0)


def index_points(points: Tensor, indices: Tensor) -> Tensor:
    """在各批次内按索引取点。

    Parameters
    ----------
    points : Tensor
        源点的坐标或特征，形状为 ``(B, N, C)``。
    indices : Tensor
        长整型中心索引 ``(B, M)`` 或邻域索引 ``(B, M, K)``。

    Returns
    -------
    Tensor
        取出的坐标或特征，形状为 ``(B, M, C)`` 或 ``(B, M, K, C)``。
    """
    # 批次索引只沿中心和邻居维广播，各点云使用自己的点索引。
    B = points.shape[0]
    batch_shape = (B,) + (1,) * (indices.ndim - 1)
    batch_indices = torch.arange(B, device=indices.device).reshape(batch_shape)
    return points[batch_indices, indices]


@torch.no_grad()
def farthest_point_sample(xyz: Tensor, npoints: int) -> Tensor:
    """在各批次内用最远点采样选出中心。

    Parameters
    ----------
    xyz : Tensor
        输入点坐标，形状为 ``(B, N, 3)``。
    npoints : int
        请求的采样中心数。

    Returns
    -------
    Tensor
        长整型中心索引，形状为 ``(B, M)``，其中 ``M = min(npoints, N)``。
    """
    B, N, _ = xyz.shape
    M = min(npoints, N)
    centroids = torch.empty((B, M), dtype=torch.long, device=xyz.device)
    if M == 0:
        return centroids

    # 每个点云各取一个随机起点。半精度坐标的距离用 float32 计算。
    points = xyz.to(torch.promote_types(xyz.dtype, torch.float32))
    farthest = torch.randint(N, (B, 1), device=xyz.device)
    min_dist2 = points.new_full((B, N), torch.inf)
    for i in range(M):
        centroids[:, i : i + 1] = farthest
        centroid_xyz = points.gather(1, farthest.unsqueeze(-1).expand(-1, -1, 3))
        dist2 = (points - centroid_xyz).square().sum(dim=-1)
        # 未选点的得分是它到已选中心集合的最近距离。已选索引的得分置为 -inf，
        # 后续取最小值时会保留该标记，因此重合的 XYZ 也按不同点索引采样。
        min_dist2 = torch.minimum(min_dist2, dist2)
        min_dist2.scatter_(1, farthest, -torch.inf)
        farthest = min_dist2.argmax(dim=-1, keepdim=True)
    return centroids


def ball_query(
    xyz: Tensor,
    centroids: Tensor,
    *,
    radius: float,
    nsamples: int,
) -> Tensor:
    """查询各中心点的球邻域。

    Parameters
    ----------
    xyz : Tensor
        非空源点集的坐标，形状为 ``(B, N, 3)``。
    centroids : Tensor
        查询中心的坐标，形状为 ``(B, M, 3)``。
    radius : float
        球邻域的搜索半径。
    nsamples : int
        每个邻域保留的邻居数上限。

    Returns
    -------
    Tensor
        长整型邻域索引，形状为 ``(B, M, K)``，其中 ``K = nsamples``。
        球内邻居按距离升序排列，空余位置用距中心最近的源点索引补齐。
    """
    N = xyz.shape[1]
    K = nsamples
    dist2 = square_distance(centroids, xyz)  # (B, M, N)

    # 按距离排序时，球内点排在球外点之前。先取最靠近中心的候选点。
    neighbor_dist2, indices = torch.topk(
        dist2, k=min(K, N), dim=-1, largest=False, sorted=True
    )
    nearest_index = indices[..., :1]

    # 用最近源点的索引替换球外候选，空球也用同一个索引补齐。
    neighbor_mask = neighbor_dist2 <= radius ** 2
    indices = torch.where(neighbor_mask, indices, nearest_index)
    if K > N:
        padding = nearest_index.expand(-1, -1, K - N)
        indices = torch.cat((indices, padding), dim=-1)
    return indices


def group_neighbors(
    xyz: Tensor,
    centroids: Tensor,
    indices: Tensor,
    features: Tensor | None = None,
) -> Tensor:
    """组装各邻域的相对坐标和附加特征。

    Parameters
    ----------
    xyz : Tensor
        源点坐标，形状为 ``(B, N, 3)``。
    centroids : Tensor
        中心点坐标，形状为 ``(B, M, 3)``。
    indices : Tensor
        长整型邻域索引，形状为 ``(B, M, K)``。
    features : Tensor or None
        与源点对齐的附加特征，形状为 ``(B, N, C)``。

    Returns
    -------
    Tensor
        分组后的张量，形状为 ``(B, M, K, 3 + C)``。纯坐标输入时 ``C = 0``。
    """
    neighbor_xyz = index_points(xyz, indices)  # (B, M, K, 3)
    # 中心坐标扩为 (B, M, 1, 3)，让同一邻域的每个点减去同一个中心。
    relative_xyz = neighbor_xyz - centroids.unsqueeze(2)
    if features is None:
        return relative_xyz
    # 使用同一套索引取附加特征，保证它和相对 XYZ 对应同一个源点。
    neighbor_features = index_points(features, indices)
    return torch.cat((relative_xyz, neighbor_features), dim=-1)


def interpolate_features(
    fine_xyz: Tensor,
    coarse_xyz: Tensor,
    coarse_features: Tensor,
    *,
    k: int = 3,
    p: float = 2.0,
) -> Tensor:
    """按论文式 (2) 将粗层特征插值到细层点集。

    Parameters
    ----------
    fine_xyz : Tensor
        细层目标点坐标，形状为 ``(B, N, 3)``。
    coarse_xyz : Tensor
        非空粗层点集的坐标，形状为 ``(B, M, 3)``。
    coarse_features : Tensor
        与粗层采样点对齐的源特征，形状为 ``(B, M, C)``。
    k : int
        插值使用的最近邻数上限，至少为 1，默认为 3。
    p : float
        逆距离权重 ``1 / d**p`` 中的指数，默认为 2。

    Returns
    -------
    Tensor
        与细层目标点对齐的插值特征，形状为 ``(B, N, C)``。
        目标点与近邻重合时，取重合近邻特征的均值。
    """
    N = fine_xyz.shape[1]
    M = coarse_xyz.shape[1]
    k = min(k, M)
    if k < 1:
        raise ValueError("特征插值至少需要一个粗层点和一个近邻")
    # M 为 1 时，把 (B, 1, C) 的源特征广播到 (B, N, C)。
    if M == 1:
        return coarse_features.expand(-1, N, -1)

    # 直接计算欧氏距离，避免平方距离展开中的舍入误差影响重合点判断。
    coordinate_dtype = torch.promote_types(fine_xyz.dtype, coarse_xyz.dtype)
    distance_dtype = torch.promote_types(coordinate_dtype, torch.float32)
    distances = torch.cdist(
        fine_xyz.to(distance_dtype),
        coarse_xyz.to(distance_dtype),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    neighbor_distances, indices = torch.topk(distances, k, dim=-1, largest=False)

    # 对 log(1 / d**p) 做 softmax 等价于归一化逆距离权重。
    zero_mask = neighbor_distances == 0
    safe_distances = neighbor_distances.masked_fill(zero_mask, 1)
    log_weights = -p * safe_distances.log()
    # 有重合点时，零距离近邻的对数权重都为 0，其余置为 -inf。
    has_zero_neighbor = zero_mask.any(dim=-1, keepdim=True)
    log_weights = log_weights.masked_fill(has_zero_neighbor & ~zero_mask, -torch.inf)
    weights = log_weights.softmax(dim=-1)

    neighbor_features = index_points(coarse_features, indices)  # (B, N, k, C)
    interpolated = (neighbor_features * weights.unsqueeze(-1)).sum(dim=-2)
    return interpolated.to(coarse_features.dtype)
