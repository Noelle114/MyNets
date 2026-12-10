"""分类和分割共用的 PointNet++ 分层编码器。"""

from typing import Literal, NamedTuple

from torch import Tensor, nn

from .set_abstraction import GlobalSetAbstraction, MultiScaleSetAbstraction, NeighborhoodSpec, SetAbstraction

GroupingMode = Literal["ssg", "msg"]


class PointNetPPEncoderOutput(NamedTuple):
    """两层 (坐标, 特征) 供分割跳连使用，global_features 形状为 (B, 1, 1024)。"""

    level1: tuple[Tensor, Tensor]
    level2: tuple[Tensor, Tensor]
    global_features: Tensor


class PointNetPPEncoder(nn.Module):
    """按照补充材料 B.1 配置两级局部 SA 和一级全局 SA。"""

    sa1: SetAbstraction | MultiScaleSetAbstraction
    sa2: SetAbstraction | MultiScaleSetAbstraction
    global_sa: GlobalSetAbstraction
    level_channels: tuple[int, int]

    def __init__(self, in_channels: int = 0, *, grouping: GroupingMode = "ssg") -> None:
        """in_channels 为附加特征数，grouping 指定局部 SA 的分组方式。"""
        super().__init__()
        # 两级局部 SA 按论文 B.1 取 512 和 128 个中心，邻居数上限沿用作者配置。
        if grouping == "ssg":
            neighborhood1 = NeighborhoodSpec(radius=0.2, nsamples=32, mlp_channels=(64, 64, 128))
            neighborhood2 = NeighborhoodSpec(radius=0.4, nsamples=64, mlp_channels=(128, 128, 256))
            self.level_channels = (neighborhood1.mlp_channels[-1], neighborhood2.mlp_channels[-1])
            self.sa1 = SetAbstraction(512, in_channels, neighborhood1)
            self.sa2 = SetAbstraction(128, self.level_channels[0], neighborhood2)
        elif grouping == "msg":
            neighborhoods1 = (
                NeighborhoodSpec(radius=0.1, nsamples=16, mlp_channels=(32, 32, 64)),
                NeighborhoodSpec(radius=0.2, nsamples=32, mlp_channels=(64, 64, 128)),
                NeighborhoodSpec(radius=0.4, nsamples=128, mlp_channels=(64, 96, 128)),
            )
            neighborhoods2 = (
                NeighborhoodSpec(radius=0.2, nsamples=32, mlp_channels=(64, 64, 128)),
                NeighborhoodSpec(radius=0.4, nsamples=64, mlp_channels=(128, 128, 256)),
                NeighborhoodSpec(radius=0.8, nsamples=128, mlp_channels=(128, 128, 256)),
            )
            # MSG 会将各尺度的输出沿通道拼接，所以两级输出宽度分别是 320 和 640。
            self.level_channels = (
                sum(spec.mlp_channels[-1] for spec in neighborhoods1),
                sum(spec.mlp_channels[-1] for spec in neighborhoods2),
            )
            self.sa1 = MultiScaleSetAbstraction(512, in_channels, neighborhoods1)
            self.sa2 = MultiScaleSetAbstraction(128, self.level_channels[0], neighborhoods2)
        else:
            raise ValueError(f"未知的局部 SA 分组方式 {grouping!r}")

        self.global_sa = GlobalSetAbstraction(self.level_channels[1], (256, 512, 1024))

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> PointNetPPEncoderOutput:
        """接收 (B, N, 3) 和可选的 (B, N, C_in)，返回局部特征层级和全局特征。"""
        # 每一级的中心坐标和特征进入下一级，同时供分割解码器逐级跳连。
        level1 = self.sa1(xyz, features)
        level2 = self.sa2(*level1)
        global_features = self.global_sa(*level2)  # (B, 1, 1024)
        return PointNetPPEncoderOutput(level1, level2, global_features)
