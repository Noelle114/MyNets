"""按 §4.3 在每个点管的末帧采样锚点，向历史帧传递锚点坐标。"""

from torch import Tensor

from .segmentation import DensePredictor


class PSTNetPPSceneFlow(DensePredictor):
    """根据三帧 XYZ 为最后一帧的每个原始点预测一个三维运动向量。

    §4.3 和表 9 给出了锚点规则和帧数。逐层宽度与邻域默认值沿用表 2 的分割网络。
    """

    def __init__(self, *, radius: float = 0.9, nsamples: int = 32) -> None:
        # PSTOp3 依次编码相对末帧的 -2、-1、0 三个位置，只将末帧特征解码到原始分辨率。
        super().__init__(3, in_channels=0, radius=radius, nsamples=nsamples, last_frame_only=True)

    def forward(self, xyz: Tensor) -> Tensor:
        """输入 (B, 3, N, 3)，按末帧原始点序返回 (B, N, 3) 的连续位移分量。"""
        return super().forward(xyz)[:, 0]
