"""与仓库其他模型一致的交叉熵损失接口，接收未经 softmax 的 logits。"""

import torch
from torch import Tensor
from torch.nn import functional as F


def _check_targets(logits: Tensor, targets: Tensor, *, ndim: int) -> None:
    if logits.ndim != ndim or targets.shape != logits.shape[:-1]:
        raise ValueError("标签形状应与 logits 去掉类别维后的形状一致")
    if targets.dtype != torch.long or targets.device != logits.device:
        raise ValueError("标签应为与 logits 同设备的 torch.long 类别索引")


def classification_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """片段分类损失。输入 (B, num_classes) 分数和 (B,) 整数标签，返回标量。"""
    # 检查每个片段对应一个长整型动作类别索引，标签与分数位于同一设备。
    _check_targets(logits, targets, ndim=2)
    # 使用原始 logits 计算交叉熵，沿批次取均值，返回保留梯度的标量张量。
    return F.cross_entropy(logits, targets)


def segmentation_loss(logits: Tensor, targets: Tensor) -> Tensor:
    """逐点分割损失。输入 (B, L, N, num_classes) 分数和 (B, L, N) 整数标签，返回标量。"""
    # 核对批次、帧和点的对应关系，确保每个原始点都有一个长整型语义类别索引。
    _check_targets(logits, targets, ndim=4)
    # 将类别维移到第 1 维，或按相同顺序展平分数和标签的 B、L、N 维。
    # 对三帧的所有点计算交叉熵并取均值，保留梯度供编码器、跳连和解码器联合训练。
    return F.cross_entropy(logits.movedim(-1, 1), targets)  # (B, C, L, N) 与 (B, L, N) → 标量
