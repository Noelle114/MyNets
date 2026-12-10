"""论文图 2 的逐点分割分支，细化为补充材料 B.1 的部件分割配置。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .encoder import GroupingMode, PointNetPPEncoder
from .feature_propagation import FeaturePropagation


class PointNetPPSegmenter(nn.Module):
    """从粗层逐级恢复特征，为每个输入点生成类别 logits。"""

    encoder: PointNetPPEncoder
    fp3: FeaturePropagation
    fp2: FeaturePropagation
    fp1: FeaturePropagation
    segmenter: nn.Sequential

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 0,
        grouping: GroupingMode = "ssg",
        num_object_classes: int = 0,
        dropout: float = 0.5,
    ) -> None:
        """num_classes 为逐点标签数。num_object_classes 大于 0 时启用物体类别条件。"""
        super().__init__()
        if num_object_classes < 0:
            raise ValueError("物体类别数必须大于或等于 0")
        self.num_object_classes = num_object_classes
        self.encoder = PointNetPPEncoder(in_channels, grouping=grouping)
        level1_channels, level2_channels = self.encoder.level_channels
        # 各级 FP 输入由粗层传播特征和对应细层的跳连组成。最细层的跳连还包含原始 XYZ。
        self.fp3 = FeaturePropagation(1024 + level2_channels, (256, 256))
        self.fp2 = FeaturePropagation(256 + level1_channels, (256, 128))
        self.fp1 = FeaturePropagation(128 + 3 + in_channels + num_object_classes, (128, 128))
        # 对恢复后的每个点应用同一组分类权重，输出逐点 logits。
        self.segmenter = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(128, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv1d(128, num_classes, kernel_size=1),
        )

    def forward(
        self,
        xyz: Tensor,
        features: Tensor | None = None,
        *,
        object_labels: Tensor | None = None,
    ) -> Tensor:
        """返回 (B, N, num_classes)。启用物体类别条件时传入 (B,) 的长整型物体类别索引。"""
        input_skip = [xyz]
        if features is not None:
            input_skip.append(features)
        if self.num_object_classes > 0:
            if object_labels is None:
                raise ValueError("启用物体类别条件时需要传入 object_labels")
            # 每个点云的类别 one-hot 沿 N 个原始点共享，作为最细层跳连的一部分。
            object_features = F.one_hot(object_labels, num_classes=self.num_object_classes).to(xyz)
            input_skip.append(object_features.unsqueeze(1).expand(-1, xyz.shape[1], -1))
        input_skip_features = torch.cat(input_skip, dim=-1)

        encoded = self.encoder(xyz, features)
        level1_xyz, level1_features = encoded.level1
        level2_xyz, level2_features = encoded.level2

        # 先把全局特征广播到 SA2，再按坐标将融合后的特征插值到 SA1 和原始点。
        level2_decoded = self.fp3(level2_xyz, None, encoded.global_features, level2_features)
        level1_decoded = self.fp2(level1_xyz, level2_xyz, level2_decoded, level1_features)
        decoded = self.fp1(xyz, level1_xyz, level1_decoded, input_skip_features)
        # 分割头按 (B, 128, N) 处理，最后将类别维移回末尾。
        return self.segmenter(decoded.transpose(1, 2)).transpose(1, 2)


def get_model(num_classes: int) -> PointNetPPSegmenter:
    """供 ShapeNetPart 实验通过 --model pointnetpp.segmentation 选择模型。"""
    return PointNetPPSegmenter(num_classes)
