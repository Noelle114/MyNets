"""PointNet 的任务损失和特征变换正则接口。"""

import torch
from torch import Tensor, nn


def feature_transform_regularizer(feature_transformed: Tensor) -> Tensor:
    """接收 (B, 64, 64) 的特征变换矩阵，返回标量正交正则项。"""
    # 在与 A 相同的设备和数据类型上构造单位矩阵 I。
    # 按式 (2) 求每个样本的 ||I - A Aᵀ||_F²，在批次维度取均值。
    device = feature_transformed.device
    dtype = feature_transformed.dtype
    channels = feature_transformed.shape[-1]
    identity = torch.eye(channels, device=device, dtype=dtype).unsqueeze(0)  # (1, C, C)
    product = feature_transformed @ feature_transformed.transpose(1, 2)  # (B, C, C)
    diff = identity - product  # (B, C, C)
    frobenius_norm_squared = (diff ** 2).sum(dim=(1, 2))  # (B,)
    regularizer = frobenius_norm_squared.mean()
    return regularizer


def classification_loss(
    logits: Tensor,
    targets: Tensor,
    feature_transform: Tensor,
    *,
    reg_weight: float = 0.001,
) -> Tensor:
    """接收 (B, K) logits、(B,) 整数类别索引和 (B, 64, 64) 特征变换，返回标量。"""
    # 直接用 logits 和 torch.long 类型的类别索引计算交叉熵。
    # 将交叉熵与 reg_weight 加权的特征变换正则项相加。
    cross_entropy = nn.functional.cross_entropy(logits, targets)
    regularizer = feature_transform_regularizer(feature_transform)
    loss = cross_entropy + reg_weight * regularizer
    return loss


def segmentation_loss(
    logits: Tensor,
    targets: Tensor,
    feature_transform: Tensor,
    *,
    reg_weight: float = 0.001,
) -> Tensor:
    """接收 (B, N, M) logits、(B, N) 整数类别索引和 (B, 64, 64) 特征变换，返回标量。"""
    # 将 logits 调整为 (B, M, N)，和 torch.long 类型的逐点标签计算交叉熵。
    # 将交叉熵与 reg_weight 加权的特征变换正则项相加。
    logits = logits.transpose(1, 2)  # (B, N, M) -> (B, M, N)
    cross_entropy = nn.functional.cross_entropy(logits, targets)
    regularizer = feature_transform_regularizer(feature_transform)
    loss = cross_entropy + reg_weight * regularizer
    return loss
