"""PointNet++ 的分类和逐点分割损失接口。"""

from torch import Tensor
from torch.nn import functional as F


def classification_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """接收 ``(B, num_classes)`` logits 和 ``(B,)`` 长整型类别索引，返回标量损失。"""
    return F.cross_entropy(logits, targets)


def segmentation_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """接收 ``(B, N, num_classes)`` logits 和 ``(B, N)`` 长整型逐点索引，返回标量损失。"""
    # 交叉熵要求类别在第 1 维，点维与 (B, N) 的标签对应。
    return F.cross_entropy(logits.transpose(1, 2), targets)
