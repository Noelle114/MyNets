"""集合抽象层，对应论文图 2 的采样、分组与局部 PointNet，以及图 3 的分组变体。"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .ops import ball_query, farthest_point_sample, group_neighbors, index_points


class NeighborhoodSpec(NamedTuple):
    """配置一个球邻域及其局部 PointNet。

    Attributes
    ----------
    radius : float
        球邻域的搜索半径。
    nsamples : int
        每个中心的邻域容量，张量维度记作 ``K``。
    mlp_channels : tuple of int
        局部 PointNet 的各层输出通道数。
    """

    radius: float
    nsamples: int
    mlp_channels: tuple[int, ...]


class LocalPointNet(nn.Module):
    """对每个邻域内的点应用共享 MLP，再沿邻居维最大池化。"""

    mlp: nn.Sequential

    def __init__(self, in_channels: int, mlp_channels: Sequence[int]) -> None:
        """in_channels 是分组后相对 XYZ 与附加特征的通道总数。"""
        super().__init__()
        channels = (in_channels, *mlp_channels)
        # 1×1 卷积在所有中心及邻居位置共享权重，只变换每个位置的通道。
        layers: list[nn.Module] = []
        for in_ch, out_ch in zip(channels[:-1], channels[1:]):
            layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False))
            layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
        self.mlp = nn.Sequential(*layers)

    def forward(self, grouped_points: Tensor) -> Tensor:
        """将 ``(B, M, K, C_in)`` 的邻域输入编码为 ``(B, M, C_out)``。"""
        # 转成 Conv2d 使用的 (B, C_in, M, K)，再沿 K 维聚合各中心的邻居。
        embeddings = self.mlp(grouped_points.permute(0, 3, 1, 2))
        return embeddings.max(dim=-1).values.transpose(1, 2)


def _encode_neighborhood(
    xyz: Tensor,
    centroids: Tensor,
    features: Tensor | None,
    neighborhood: NeighborhoodSpec,
    pointnet: LocalPointNet,
) -> Tensor:
    """在给定的 M 个中心上查询一个尺度的邻域并提取局部特征。"""
    indices = ball_query(xyz, centroids, radius=neighborhood.radius, nsamples=neighborhood.nsamples)
    grouped_points = group_neighbors(xyz, centroids, indices, features)
    return pointnet(grouped_points)


class SetAbstraction(nn.Module):
    """单尺度分组（SSG），对应图 2 中的集合抽象。"""

    npoints: int
    neighborhood: NeighborhoodSpec
    pointnet: LocalPointNet

    def __init__(
        self,
        npoints: int,
        in_channels: int,
        neighborhood: NeighborhoodSpec,
    ) -> None:
        """配置采样中心数 ``npoints``、附加特征数和球邻域。

        纯 XYZ 输入时，``in_channels`` 取 0。
        """
        super().__init__()
        self.npoints = npoints
        self.neighborhood = neighborhood
        # 每个邻居输入 3 个相对坐标通道及上一级附加特征。
        self.pointnet = LocalPointNet(3 + in_channels, neighborhood.mlp_channels)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """对输入点集执行单尺度集合抽象。

        输入坐标为 ``(B, N, 3)``，可选附加特征为 ``(B, N, C_in)``。
        返回中心 ``(B, M, 3)`` 和特征 ``(B, M, C_out)``，其中 ``M = min(npoints, N)``。
        """
        # FPS 返回 (B, M) 的索引，取出坐标后以这些点为球查询中心。
        centroid_indices = farthest_point_sample(xyz, self.npoints)
        centroids = index_points(xyz, centroid_indices)
        new_features = _encode_neighborhood(xyz, centroids, features, self.neighborhood, self.pointnet)
        return centroids, new_features


class MultiScaleSetAbstraction(nn.Module):
    """多尺度分组（MSG），对应图 3(a)。"""

    npoints: int
    neighborhoods: Sequence[NeighborhoodSpec]
    pointnets: nn.ModuleList

    def __init__(
        self,
        npoints: int,
        in_channels: int,
        neighborhoods: Sequence[NeighborhoodSpec],
    ) -> None:
        """配置共享的采样中心数 ``npoints``、附加特征数和各尺度球邻域。"""
        super().__init__()
        self.npoints = npoints
        self.neighborhoods = tuple(neighborhoods)
        if not self.neighborhoods:
            raise ValueError("MSG 至少需要一个邻域尺度")
        # 各尺度共用中心坐标，分别学习自己的局部特征映射。
        self.pointnets = nn.ModuleList(
            LocalPointNet(3 + in_channels, neighborhood.mlp_channels)
            for neighborhood in self.neighborhoods
        )

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """对同一组采样中心执行多尺度分组。

        输入坐标为 ``(B, N, 3)``，可选附加特征为 ``(B, N, C_in)``。
        返回中心 ``(B, M, 3)`` 和拼接特征 ``(B, M, sum(C_scale))``。
        """
        centroid_indices = farthest_point_sample(xyz, self.npoints)
        centroids = index_points(xyz, centroid_indices)
        # 每个尺度按自己的半径和 K 取点，中心顺序一致，最后沿特征通道拼接。
        scale_features = [
            _encode_neighborhood(xyz, centroids, features, neighborhood, pointnet)
            for neighborhood, pointnet in zip(self.neighborhoods, self.pointnets)
        ]
        return centroids, torch.cat(scale_features, dim=-1)


class MultiResolutionSetAbstraction(nn.Module):
    """多分辨率分组（MRG），对应图 3(b)。"""

    npoints: int
    neighborhood: NeighborhoodSpec
    raw_neighborhood: NeighborhoodSpec
    pointnet: LocalPointNet
    raw_pointnet: LocalPointNet

    def __init__(
        self,
        npoints: int,
        in_channels: int,
        neighborhood: NeighborhoodSpec,
        *,
        raw_in_channels: int,
        raw_neighborhood: NeighborhoodSpec,
    ) -> None:
        """配置采样中心数 ``npoints`` 及共享球半径的两路邻域。

        ``in_channels`` 和 ``raw_in_channels`` 分别是两路输入的附加特征通道数。
        """
        super().__init__()
        if neighborhood.radius != raw_neighborhood.radius:
            raise ValueError("MRG 的两路邻域需要使用相同半径")
        self.npoints = npoints
        self.neighborhood = neighborhood
        self.raw_neighborhood = raw_neighborhood
        self.pointnet = LocalPointNet(3 + in_channels, neighborhood.mlp_channels)
        self.raw_pointnet = LocalPointNet(3 + raw_in_channels, raw_neighborhood.mlp_channels)

    def forward(
        self,
        xyz: Tensor,
        raw_xyz: Tensor,
        features: Tensor | None = None,
        raw_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """在同一组采样中心汇合两种分辨率的特征。

        接收前一级坐标 ``(B, N, 3)``、原始坐标 ``(B, N0, 3)`` 及各自的可选特征。
        返回中心 ``(B, M, 3)`` 和拼接特征 ``(B, M, C_subregions + C_raw)``。
        """
        centroid_indices = farthest_point_sample(xyz, self.npoints)
        centroids = index_points(xyz, centroid_indices)
        # 两路聚合同一个空间区域，分别查询前一级子区域点集和原始点集。
        subregion_embeddings = _encode_neighborhood(xyz, centroids, features, self.neighborhood, self.pointnet)
        raw_embeddings = _encode_neighborhood(raw_xyz, centroids, raw_features, self.raw_neighborhood, self.raw_pointnet)
        return centroids, torch.cat((subregion_embeddings, raw_embeddings), dim=-1)


class GlobalSetAbstraction(nn.Module):
    """把上一层的全部点组成单个邻域，得到全局特征。"""

    pointnet: LocalPointNet

    def __init__(self, in_channels: int, mlp_channels: Sequence[int]) -> None:
        """in_channels 为上一层的特征通道数，坐标单独输入。"""
        super().__init__()
        self.pointnet = LocalPointNet(3 + in_channels, mlp_channels)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> Tensor:
        """由 (B, N, 3) 与可选的 (B, N, C_in) 得到全局特征 (B, 1, C_out)。"""
        # 全部点共用以原点为参考的一个组，保留长度为 1 的中心维供分类和特征传播使用。
        points = xyz if features is None else torch.cat((xyz, features), dim=-1)
        return self.pointnet(points.unsqueeze(1))
