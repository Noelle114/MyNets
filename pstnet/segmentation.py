"""图 8 的 4D 语义分割模型，解码到输入三帧的全部原始点。"""

from torch import Tensor, nn

from .encoder import SegmentationEncoder, normalize_and_activate
from .ops import check_features
from .pst_conv_transpose import PSTConvTranspose


class PSTNetSegmenter(nn.Module):
    """四层编码、四层转置卷积、四条跳连和逐点 Conv1d 预测头。"""

    encoder: SegmentationEncoder
    trans4: PSTConvTranspose
    trans3: PSTConvTranspose
    trans2: PSTConvTranspose
    trans1: PSTConvTranspose
    norms: nn.ModuleList
    prediction: nn.Conv1d

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 3,
        radius: float = 0.9,
        nsamples: int = 32,
    ) -> None:
        """in_channels 为原始点的附加特征数，默认取图 8 的 3。邻域默认值来自附录 C 的 Synthia 4D。"""
        # 初始化 nn.Module，检查类别数和特征宽度，按 radius、nsamples 注册 SegmentationEncoder。
        super().__init__()
        if num_classes < 1 or in_channels < 0:
            raise ValueError("语义类别数必须为正，附加特征数不能为负")
        self.in_channels = in_channels
        self.encoder = SegmentationEncoder(radius=radius, nsamples=nsamples)
        # 按解码顺序注册以下 PSTConvTranspose，各层时间步长为 1、填充为 (0, 0)。
        # 层名     C_in → C_m → C_out    l    目标点集与跳连通道
        # trans4   1024 → 256 → 256     1    level3，512
        # trans3    256 → 256 → 256     3    level2，256
        # trans2    256 → 256 → 128     1    level1，128
        # trans1    128 → 128 → 128     1    原始输入，in_channels
        # 式 (7) 的插值半径约定沿用配对编码层的 8r₀、4r₀、2r₀、r₀。分别注册输出通道对应的 BN。
        self.trans4 = PSTConvTranspose(1024, 256, 256, radius=8 * radius, temporal_kernel_size=1, skip_channels=512)
        self.trans3 = PSTConvTranspose(256, 256, 256, radius=4 * radius, temporal_kernel_size=3, skip_channels=256)
        self.trans2 = PSTConvTranspose(256, 256, 128, radius=2 * radius, temporal_kernel_size=1, skip_channels=128)
        self.trans1 = PSTConvTranspose(128, 128, 128, radius=radius, temporal_kernel_size=1, skip_channels=in_channels)
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in (256, 256, 128, 128))
        # 最后注册核宽为 1 的 Conv1d，将每个点的 128 维特征映射为 num_classes 个分数。
        self.prediction = nn.Conv1d(128, num_classes, kernel_size=1)

    def forward(self, xyz: Tensor, features: Tensor | None = None) -> Tensor:
        """接收 (B, 3, N, 3) 的 XYZ 和 (B, 3, N, C_in) 的附加特征。

        in_channels=0 时可省略 features。输出 (B, 3, N, num_classes) 的逐点 logits。
        """
        # 核对输入特征与 in_channels、XYZ 一致，保留原始坐标及特征作为最细一级跳连。
        check_features(xyz, features, self.in_channels)
        # 编码 XYZ 得到四级结果。将 level4 送入 trans4，以 level3 的坐标和特征为目标及跳连。
        level1, level2, level3, level4 = self.encoder(xyz)
        coarse_xyz, decoded = level4  # (B, 1, N//128, 3), (B, 1, N//128, 1024)
        # trans3 对齐 level2，在此处从 1 帧恢复到 3 帧。trans2 对齐 level1，trans1 对齐原始输入。
        layers = (self.trans4, self.trans3, self.trans2, self.trans1)
        targets = (level3, level2, level1, (xyz, features))
        for layer, (target_xyz, skip), norm in zip(layers, targets, self.norms, strict=True):
            # 每层的点数依次为 N//64、N//16、N//4、N，输出特征通道依次为 256、256、128、128。
            coarse_xyz, decoded = layer(coarse_xyz, decoded, target_xyz, skip)
            # 每次转置卷积后只对特征做 BN 和 ReLU，再将新坐标及特征传给下一层。
            decoded = normalize_and_activate(decoded, norm)
        # 将恢复的特征整理为 (B*3, 128, N)，经 prediction 后还原批次、帧和点顺序，类别维放在最后。
        frame_features = decoded.flatten(0, 1).transpose(1, 2)
        logits = self.prediction(frame_features)  # (B*3, num_classes, N)
        return logits.transpose(1, 2).unflatten(0, xyz.shape[:2])  # (B, 3, N, num_classes)


def get_model(num_classes: int) -> PSTNetSegmenter:
    """沿用仓库的模型工厂签名，输入语义类别数，返回三帧分割模型。"""
    # 以默认的三通道附加特征及 Synthia 4D 邻域配置构造 PSTNetSegmenter，传入 num_classes。
    return PSTNetSegmenter(num_classes)
