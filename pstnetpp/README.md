# PSTNet++

用 PyTorch 实现 Fan 等人的 [PSTNet++](https://doi.org/10.1109/TPAMI.2021.3135117)，支持 CPU 和 CUDA。动作识别与三帧语义分割使用表 2 的结构，场景流按 §4.3 使用末帧锚点，层配置见下文。

## 快速试跑

在仓库根目录使用安装了 PyTorch 的 Python 运行。以下示例用随机点云检查三种模型的前向和反向传播。

```python
import torch

from pstnetpp import (
    PSTNetPPClassifier, PSTNetPPSegmenter, PSTNetPPSceneFlow,
    classification_loss, segmentation_loss,
)

torch.manual_seed(42)
classifier = PSTNetPPClassifier(num_classes=20)
scores = classifier(torch.rand(2, 8, 64, 3))  # (2, 20)
classification_loss(scores, torch.tensor([0, 1])).backward()

xyz = torch.rand(2, 3, 256, 3)
segmenter = PSTNetPPSegmenter(num_classes=12)
logits = segmenter(xyz, torch.rand_like(xyz))  # (2, 3, 256, 12)
segmentation_loss(logits, torch.randint(12, (2, 3, 256))).backward()

flow_model = PSTNetPPSceneFlow()
flow = flow_model(xyz)  # (2, 256, 3)
target_flow = torch.rand_like(flow)
(flow - target_flow).norm(dim=-1).mean().backward()
```

分类要求帧数是 4 的正倍数，每帧至少 16 个点。分割和场景流模型接收 3 帧，每帧至少 128 个点。纯 XYZ 分割可用 `PSTNetPPSegmenter(num_classes=12, in_channels=0)` 并调用 `segmenter(xyz)`。

运行 `python -m unittest -v pstnetpp.test_pstnetpp` 可验证算子数值、帧和点的对应关系及三个模型的梯度。FPS 起点和球内采样在评估时也有随机性。比较两次输出时，在每次前向前设定相同的随机种子。

## 文件与论文对照

| 文件 | 接口与职责 | 论文位置 |
| --- | --- | --- |
| [ops.py](ops.py) | 时间窗口，复用 [pstnet.ops](../pstnet/ops.py) 的锚帧 FPS、球邻域切片和空间插值 | §3.1、图 2(a)、式 (6) |
| [pst_op.py](pst_op.py) | `SpatialOp`、`TemporalOp`、`PSTOp` | 图 2、式 (1) |
| [pst_trans_op.py](pst_trans_op.py) | `distribute_to_frames` 和 `PSTTransOp` | §3.3、式 (6) |
| [encoder.py](encoder.py) | `ActionEncoder`、`SegmentationEncoder` 及其逐层参数表 | 图 3、表 2 |
| [classification.py](classification.py) | `PSTNetPPClassifier` 和 `get_model` | 图 3、图 5、§4.1 |
| [segmentation.py](segmentation.py) | `PSTNetPPSegmenter`、四级解码和 `get_model` | §3.4、表 2、§4.2 |
| [scene_flow.py](scene_flow.py) | `PSTNetPPSceneFlow` 以末帧为锚帧，预测逐点三维位移 | §4.3、表 9 |
| [losses.py](losses.py)、[__init__.py](__init__.py) | 片段和逐点交叉熵接口、包级导出 | 仓库约定 |

## 图 2 · 单层 PSTOp

沿用仓库的通道末置布局。坐标 `xyz` 为 `(B, L, N, 3)`，附加特征 `features` 为 `(B, L, N, C)`。其中 `B` 为批大小，`L` 为帧数，`N` 为每帧点数，`C` 不含 XYZ。

1. 选择宽度为 `W = 2*r_t + 1` 的时间窗口。在中间帧采样 `M = N // s_s` 个锚点，在相邻帧沿用这些中心坐标并独立查找邻居。
2. 每个邻居的特征与相对位移一起通过共享 S-MLP。在球内沿 K 个邻居取逐通道最大值，每个窗口得到 `(B, M, W, C_m)`。
3. 每个时间偏移 k 使用独立的 T-MLP_k，按式 (1) 将各分支输出相加。返回锚点坐标及对齐的 `(B, L_out, M, C_out)` 特征。

按 §3.1 的整窗条件和表 2 的左右填充，`L_out = (L + p_left + p_right - W) // s_t + 1`。图 2 的 5 帧、每帧 8 点，在 `r_t=1, s_t=2, p=(1, 1), s_s=4` 时得到 3 帧、每帧 2 个锚点。

## 图 3 · 动作识别

仅输入 XYZ。默认使用 MSR-Action3D 的 `r₀=0.7`、`K=9`。下表按图 5 的 24 帧示例列出各层输出，具体 MLP 和采样参数见 [ActionEncoder](encoder.py)。

| 输出 | PSTOp1 | PSTOp2a | PSTOp2b | PSTOp3a | PSTOp3b | PSTOp4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 帧数 | 24 | 12 | 12 | 6 | 6 | 6 |
| 每帧点数 | 1024 | 512 | 512 | 256 | 256 | 128 |
| 特征通道数 | 64 | 128 | 256 | 512 | 1024 | 2048 |

沿点维平均，再沿时间维取最大值，最后用一层全连接输出 `(B, num_classes)`。图 3 池化处标有 `L/8`，同图的 PSTOp4 输出标为 `L/4`。表 2 仅有两次时间步长为 2，图 5 也显示末层有 6 帧，因此池化覆盖全部 `L/4` 帧。

## 表 2 · 三帧语义分割

默认使用 Synthia 4D 的 `r₀=0.9`、`K=32`。下图各层标注依次为帧数、每帧点数、特征通道数，虚线表示传给解码层的目标坐标和跳连特征。

```mermaid
flowchart TD
    x["输入 · 3 × N × C₀"] --> e1["PSTOp1 · 3 × N/4 × 128"]
    e1 --> e2["PSTOp2 · 3 × N/16 × 256"]
    e2 --> e3["PSTOp3 · 1 × N/64 × 512"]
    e3 --> e4["PSTOp4 · 1 × N/128 × 1024"]
    e4 --> d4["PSTTransOp4 · 1 × N/64 × 256"]
    d4 --> d3["PSTTransOp3 · 3 × N/16 × 256"]
    d3 --> d2["PSTTransOp2 · 3 × N/4 × 128"]
    d2 --> d1["PSTTransOp1 · 3 × N × 128"]
    d1 --> y["Conv1d · 3 × N × 类别数"]
    e3 -.-> d4
    e2 -.-> d3
    e1 -.-> d2
    x -.-> d1
```

PSTTransOp3 将一帧展开为三帧。每层先将独立的时间分支分配到目标帧，再按式 (6) 用归一化的逆距离平方权重插值。逐点预测保留原始帧序和点序，输出 `(B, 3, N, num_classes)`。

## 末帧场景流

论文 §4.3 指定从每个窗口的末帧采样锚点，将这些坐标传给历史帧查询邻居。表 9 使用三帧输入。论文没有给出场景流的逐层配置，本实现沿用分割网络的四级通道数、采样率和默认邻域参数，具体调整如下。

- 只接收 XYZ。PSTOp3 以第 3 帧为锚帧，按相对时间 `-2, -1, 0` 聚合特征。
- PSTTransOp3 的时间半径设为 0。各级只解码末帧，跳连也取对应级的末帧特征。
- 输出头将 128 通道映射为 3 个连续位移分量，输出 `(B, N, 3)`。第 i 个向量对应输入 `xyz[:, -1, i]`。

## 资料与接口约定

正文将转置操作图和分割图列在另附的附录 B、C。分割网络的各层宽度、时间参数和预测头以正文表 2 为准。附加特征默认取 RGB，同时送入首层和最外层跳连，参考[作者的分割模型](https://github.com/hehefan/PSTNet2/blob/e504b719ca6182f233e1392bcca2b7cf4e812a09/models/point_segmentation.py#L131-L148)。跳连在插值后、S-MLP' 前拼接，参考[作者的转置操作](https://github.com/hehefan/PSTNet2/blob/e504b719ca6182f233e1392bcca2b7cf4e812a09/modules-pytorch-1.8.1/pst_operations.py#L371-L380)。

表 2 未单列解码插值半径，实现中沿用配对编码层半径。时间填充和空球贡献为零。训练时多层 S-MLP 的批归一化只统计非空邻域。插值时若有重合锚点则只平均这些锚点的特征。
