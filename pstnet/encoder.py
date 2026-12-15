"""图 7 和图 8 的编码器。两种任务共用 PSTConv，各自配置通道和时空采样率。"""

from typing import NamedTuple

from torch import Tensor, nn
from torch.nn import functional as F

from .ops import check_xyz
from .pst_conv import PSTConv


def normalize_and_activate(features: Tensor, norm: nn.BatchNorm2d) -> Tensor:
    """在同一特征通道内跨样本、时间和点做归一化，保持 XYZ 和逐点顺序不变。"""
    x = features.movedim(-1, 1)  # (B, L, N, C) → (B, C, L, N)
    if norm.training and x.shape[0] * x.shape[2] * x.shape[3] == 1:
        # 极小输入在最深层可能只剩一个点，此时用已有运行统计量，避免用单个值估计方差。
        x = F.batch_norm(x, norm.running_mean, norm.running_var, norm.weight, norm.bias, training=False, eps=norm.eps)
    else:
        x = norm(x)
    return F.relu(x).movedim(1, -1)  # (B, C, L, N) → (B, L, N, C)


class ActionEncoder(nn.Module):
    """图 7 的六层动作识别编码器，保留最终的时间维和点维供分类头池化。"""

    conv1: PSTConv
    conv2a: PSTConv
    conv2b: PSTConv
    conv3a: PSTConv
    conv3b: PSTConv
    conv4: PSTConv
    norms: nn.ModuleList

    def __init__(self, *, radius: float, nsamples: int) -> None:
        """radius 为图 7 的 r₀，nsamples 为所有点管切片共用的邻居数 K。"""
        # 初始化 nn.Module，按下表分别注册六层 PSTConv。每层使用独立参数。
        super().__init__()
        # 层名     C_in → C_m → C_out     半径    s_s    l   s_t    p(左,右)
        # conv1       0 →   45 →   64      r₀      2     1    1     (0, 0)
        # conv2a     64 →   96 →  128     2r₀      2     3    2     (1, 0)
        # conv2b    128 →  192 →  256     2r₀      1     3    1     (1, 1)
        # conv3a    256 →  384 →  512     4r₀      2     3    2     (1, 0)
        # conv3b    512 →  768 → 1024     4r₀      1     3    1     (1, 1)
        # conv4    1024 → 1536 → 2048     4r₀      2     1    1     (0, 0)
        # 各层的 spatial_channels 都是单元素序列。conv4 的输出宽度与图中的全局特征及 FC 对齐。
        self.conv1 = PSTConv(0, (45,), 64, radius=radius, nsamples=nsamples, spatial_stride=2, temporal_kernel_size=1)
        self.conv2a = PSTConv(
            64,
            (96,),
            128,
            radius=2 * radius,
            nsamples=nsamples,
            spatial_stride=2,
            temporal_kernel_size=3,
            temporal_stride=2,
            temporal_padding=(1, 0),
        )
        self.conv2b = PSTConv(
            128,
            (192,),
            256,
            radius=2 * radius,
            nsamples=nsamples,
            spatial_stride=1,
            temporal_kernel_size=3,
            temporal_padding=(1, 1),
        )
        self.conv3a = PSTConv(
            256,
            (384,),
            512,
            radius=4 * radius,
            nsamples=nsamples,
            spatial_stride=2,
            temporal_kernel_size=3,
            temporal_stride=2,
            temporal_padding=(1, 0),
        )
        self.conv3b = PSTConv(
            512,
            (768,),
            1024,
            radius=4 * radius,
            nsamples=nsamples,
            spatial_stride=1,
            temporal_kernel_size=3,
            temporal_padding=(1, 1),
        )
        self.conv4 = PSTConv(
            1024, (1536,), 2048, radius=4 * radius, nsamples=nsamples, spatial_stride=2, temporal_kernel_size=1
        )
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in (64, 128, 256, 512, 1024))

    def forward(self, xyz: Tensor) -> tuple[Tensor, Tensor]:
        """从 (B, L, N, 3) 返回末层坐标 (B, L//4, N//16, 3) 及同分辨率的 2048 维特征。"""
        # 检查输入为 XYZ 序列，确保两次时间降采样和四次空间降采样后仍有帧和点。
        check_xyz(xyz, sequence=True)
        if xyz.shape[1] < 4 or xyz.shape[2] < 16:
            raise ValueError("动作识别至少需要 4 帧，每帧至少 16 个点")
        # conv1 接收 (xyz, None)。依次通过 conv2a、conv2b、conv3a、conv3b、conv4。
        # 每层将新坐标和特征一起交给下一层，层间 ReLU 仅作用于特征，保留坐标数值。
        features = None
        layers = (self.conv1, self.conv2a, self.conv2b, self.conv3a, self.conv3b)
        for conv, norm in zip(layers, self.norms, strict=True):
            xyz, features = conv(xyz, features)
            features = normalize_and_activate(features, norm)
        # 检查时间维只在 2a、3a 减半。以 L=24、N=2048 为例，末层应有 6 帧，每帧 128 点。
        # Conv4 只对空间采样，(B, L//4, N//8, 1024) → (B, L//4, N//16, 2048)。
        return self.conv4(xyz, features)


class SegmentationEncoderOutput(NamedTuple):
    """图 8 的四级 (坐标, 特征)。每行注释依次给出帧数、每帧点数和特征宽度。"""

    level1: tuple[Tensor, Tensor]  # 3, N//4,   128，跳连到 PSTConvTrans2
    level2: tuple[Tensor, Tensor]  # 3, N//16,  256，跳连到 PSTConvTrans3
    level3: tuple[Tensor, Tensor]  # 1, N//64,  512，跳连到 PSTConvTrans4
    level4: tuple[Tensor, Tensor]  # 1, N//128, 1024，解码起点


class SegmentationEncoder(nn.Module):
    """图 8 的四层语义分割编码器，第三层将三帧汇聚到中间帧。"""

    conv1: PSTConv
    conv2: PSTConv
    conv3: PSTConv
    conv4: PSTConv
    norms: nn.ModuleList

    def __init__(self, *, radius: float, nsamples: int) -> None:
        """radius 为图 8 的 r₀，nsamples 为每个空间邻域的采样点数。"""
        # 初始化 nn.Module，按下表注册四层 PSTConv。时间步长均为 1，左右填充均为 0。
        super().__init__()
        # 层名    C_in →   C_m 序列   → C_out    半径   s_s    l
        # conv1     0 → ( 32,  32)   →  128      r₀     4     1
        # conv2   128 → ( 64,  64)   →  256     2r₀     4     1
        # conv3   256 → (128, 128)   →  512     4r₀     4     3
        # conv4   512 → (256, 256)   → 1024     8r₀     2     1
        self.conv1 = PSTConv(
            0, (32, 32), 128, radius=radius, nsamples=nsamples, spatial_stride=4, temporal_kernel_size=1
        )
        self.conv2 = PSTConv(
            128, (64, 64), 256, radius=2 * radius, nsamples=nsamples, spatial_stride=4, temporal_kernel_size=1
        )
        self.conv3 = PSTConv(
            256, (128, 128), 512, radius=4 * radius, nsamples=nsamples, spatial_stride=4, temporal_kernel_size=3
        )
        self.conv4 = PSTConv(
            512, (256, 256), 1024, radius=8 * radius, nsamples=nsamples, spatial_stride=2, temporal_kernel_size=1
        )
        # 按 §3.4 为各层输出注册匹配通道数的 BatchNorm2d，配合层间 ReLU 使用。
        self.norms = nn.ModuleList(nn.BatchNorm2d(c) for c in (128, 256, 512, 1024))

    def forward(self, xyz: Tensor) -> SegmentationEncoderOutput:
        """接收 (B, 3, N, 3) 三帧 XYZ，返回四级坐标和特征。输入附加特征由分割模型保留。"""
        # 核对三帧输入和点数，确保四次采样后每帧至少剩一个点。
        check_xyz(xyz, sequence=True)
        if xyz.shape[1] != 3 or xyz.shape[2] < 128:
            raise ValueError("语义分割需要恰好 3 帧，每帧至少 128 个点")
        # 按图 8 的首层 C_in=0 从 (xyz, None) 开始，每层读取前一级的坐标和特征。
        features = None
        levels = []
        layers = (self.conv1, self.conv2, self.conv3, self.conv4)
        for conv, norm in zip(layers, self.norms, strict=True):
            xyz, features = conv(xyz, features)
            # 将特征换为 (B, C, L, N) 做 BN 和 ReLU，再换回末维为通道的布局，记录该级输出。
            features = normalize_and_activate(features, norm)
            levels.append((xyz, features))
        # conv3 只产生一个时间窗口，conv4 保留单帧。按浅到深的顺序返回四级结果供解码使用。
        return SegmentationEncoderOutput(*levels)
