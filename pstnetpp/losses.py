"""动作分类和逐点分割的交叉熵损失，类别维在末尾。"""

import torch
from torch import Tensor
from torch.nn import functional as F


def _cross_entropy(logits: Tensor, targets: Tensor, *, ndim: int) -> Tensor:
    if logits.ndim != ndim or logits.shape[:-1] != targets.shape:
        raise ValueError("标签形状应与 logits 去掉类别维后的形状一致")
    if targets.device != logits.device or targets.dtype != torch.long:
        raise ValueError("标签须为与 logits 同设备的 torch.long 类别索引")
    classes = logits.shape[-1]
    if targets.numel() == 0 or ((targets < 0) | (targets >= classes)).any():
        raise ValueError("标签不能为空，且每个类别索引都应在 [0, num_classes) 内")
    return F.cross_entropy(logits.reshape(-1, classes), targets.reshape(-1))


def classification_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """按 §4.1 对片段分数 (B, num_classes) 和视频标签 (B,) 计算平均交叉熵。"""
    return _cross_entropy(logits, targets, ndim=2)


def segmentation_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """按原始点序对 (B, L, N, num_classes) 和 (B, L, N) 计算所有帧的逐点平均交叉熵。"""
    return _cross_entropy(logits, targets, ndim=4)
