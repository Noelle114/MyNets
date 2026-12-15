# PSTNet

按 Fan 等人的 [PSTNet（ICLR 2021）](https://arxiv.org/abs/2205.13713) 实现 3D 动作识别和 4D 语义分割。两个模型都返回原始 logits。点管构建复用仓库中 `pointnetpp.ops` 的 FPS 和索引取点，支持 CPU 与 CUDA。

## 快速试跑

在项目根目录使用已安装 PyTorch 的 Python 运行。以下示例用随机点云检查前向、损失和反向传播。

```python
import torch

from pstnet import PSTNetClassifier, PSTNetSegmenter, classification_loss, segmentation_loss

torch.manual_seed(42)
classifier = PSTNetClassifier(num_classes=20)
scores = classifier(torch.rand(2, 8, 64, 3))  # (2, 20)
classification_loss(scores, torch.tensor([0, 1])).backward()

segmenter = PSTNetSegmenter(num_classes=12)
xyz = torch.rand(2, 3, 256, 3)
rgb = torch.rand_like(xyz)
logits = segmenter(xyz, rgb)  # (2, 3, 256, 12)
segmentation_loss(logits, torch.randint(12, (2, 3, 256))).backward()
```

分类至少需要 4 帧、每帧 16 个点。分割固定输入 3 帧，每帧至少 128 个点。只有 XYZ 时可用 `PSTNetSegmenter(num_classes=12, in_channels=0)` 并调用 `segmenter(xyz)`。FPS 起点和球内采样带有随机性，在评估模式下也会采样。对照两次输出时，可在每次前向前重设相同的随机种子。

运行 `python -m unittest -v pstnet.test_pstnet` 可检查点管采样、卷积数值、插值和两种任务的梯度。

## 文件与论文对照

| 文件 | 接口与职责 | 论文位置 |
| --- | --- | --- |
| [ops.py](ops.py) | 时间窗口、锚帧 FPS、逐帧球邻域、逆距离平方加权插值 | [图 2](https://arxiv.org/pdf/2205.13713#page=5)、[式 (7)](https://arxiv.org/pdf/2205.13713#page=6) |
| [pst_conv.py](pst_conv.py) | `SpatialConv`、`TemporalConv` 和组合两者的 `PSTConv` | [式 (4)–(5)](https://arxiv.org/pdf/2205.13713#page=4) |
| [pst_conv_transpose.py](pst_conv_transpose.py) | `PSTConvTranspose` 展开时间、分配锚点、插值并融合跳连 | [图 6](https://arxiv.org/pdf/2205.13713#page=13) |
| [encoder.py](encoder.py) | `ActionEncoder` 和 `SegmentationEncoder`，构造函数注释列出逐层参数 | [附录 B](https://arxiv.org/pdf/2205.13713#page=13) |
| [classification.py](classification.py) | `PSTNetClassifier` 和 `get_model` | [图 7](https://arxiv.org/pdf/2205.13713#page=13) |
| [segmentation.py](segmentation.py) | `PSTNetSegmenter` 和 `get_model` | [图 8](https://arxiv.org/pdf/2205.13713#page=14) |
| [losses.py](losses.py)、[__init__.py](__init__.py) | 片段和逐点交叉熵接口、包级导出 | 沿用本仓库约定 |

## 张量约定

坐标 `xyz` 的形状为 `(B, L, N, 3)`，附加特征 `features` 的形状为 `(B, L, N, C)`。其中 B 为批大小，L 为帧数，N 为每帧点数，C 只计特征通道。不同帧的点索引可以完全无关。点管把锚帧采样到的 XYZ 作为整个窗口的查询中心，在每一帧独立找邻居。

单层的输出帧数为 `(L + p_left + p_right - l) // s_t + 1`，每帧输出点数为 `N // s_s`。其中 `l` 为时间核长，`s_t` 为时间步长，`s_s` 为空间采样率，`p` 按左、右顺序给出。各级尺寸见下表。

### 图 7 · 3D 动作识别

以 24 帧、每帧 2048 个点的纯 XYZ 片段为例，表内只列特征，省略批次维。邻域默认采用 [附录 C](https://arxiv.org/pdf/2205.13713#page=14) 的 MSR-Action3D 配置，初始半径为 0.5，每个球取 9 个点。

| 特征维度 | Conv1 | Conv2a | Conv2b | Conv3a | Conv3b | Conv4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 帧数 | 24 | 12 | 12 | 6 | 6 | 6 |
| 每帧点数 | 1024 | 512 | 512 | 256 | 256 | 128 |
| 通道数 | 64 | 128 | 256 | 512 | 1024 | 2048 |

先对每帧的点取平均，再沿时间取最大值，最后用单层全连接输出 `(B, num_classes)`。图 7 的 Conv4 参数文字标了 256，池化文字标了 `L/8`。这里依据图中输出张量、两次时间降采样和 [作者分类模型](https://github.com/hehefan/Point-Spatio-Temporal-Convolution/blob/main/models/sequence_classification.py) 采用 2048 通道和 `L//4` 帧。

### 图 8 · 4D 语义分割

输入为三帧。邻域默认采用 [附录 C](https://arxiv.org/pdf/2205.13713#page=14) 的 Synthia 4D 配置，初始半径为 0.9，每个球取 32 个点。Conv4 输出 `(B, 1, N//128, 1024)` 的特征。解码器按下表从粗到细恢复原始点序。

| 解码层 | 目标坐标和跳连来源 | 输出特征形状 |
| --- | --- | --- |
| PSTConvTrans4 | Conv3 | `(B, 1, N//64, 256)` |
| PSTConvTrans3 | Conv2 | `(B, 3, N//16, 256)` |
| PSTConvTrans2 | Conv1 | `(B, 3, N//4, 128)` |
| PSTConvTrans1 | 原始输入 | `(B, 3, N, 128)` |

逐点 Conv1d 输出 `(B, 3, N, num_classes)`。解码层编号按图 8 的箭头和张量尺寸确定，第二个执行的转置卷积为 PSTConvTrans3，负责将一帧展开为三帧。

图 8 将输入标为 `3 + 3`，同时标出首层 `C=0`。这里约定编码器只读 XYZ，另外 3 个通道经最外层跳连送入 PSTConvTrans1。图中未单列解码插值半径，暂沿用对应编码层的半径。时间填充位置和空球的空间特征均约定为零。
