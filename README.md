# MyPointNet

这是 PointNet 原论文图 2 的 PyTorch 接口骨架，包含共享编码器、点云分类和逐点分割。模型构造、前向传播和损失函数均以 `NotImplementedError` 占位，具体步骤写在各接口的 TODO 中。 [原论文图 2](https://arxiv.org/pdf/1612.00593#page=3)

## 目录

```text
MyPointNet/
├── .gitignore
├── README.md
├── requirements.txt
└── pointnet/
    ├── __init__.py          # 包入口
    ├── layers.py            # 逐点共享 MLP、批量矩阵变换、沿点维度最大池化
    ├── tnet.py              # 3×3 输入 T-Net 和 64×64 特征 T-Net
    ├── encoder.py           # 分类与分割共用的编码器及其输出
    ├── classification.py    # 点云分类模型
    ├── segmentation.py      # 逐点分割模型
    └── losses.py            # 分类损失、分割损失、特征变换正交正则
```

## 数据流与张量布局

`B` 表示批大小，`N` 表示一个批次中每个点云的点数，`C` 表示特征通道数。逐点张量统一采用 `(B, N, C)`，输入的 3 个通道依次为 XYZ 坐标。图中 `K` 和 `M` 分别表示分类和逐点分割的类别数。

```mermaid
flowchart TD
    points["输入点云 (B, N, 3)"] --> input["输入对齐 · 3×3 T-Net"]
    input --> local_mlp["共享 MLP (64, 64)"]
    local_mlp --> local["特征对齐 · 64×64 T-Net<br/>局部特征 (B, N, 64)"]
    local --> global_mlp["共享 MLP (64, 128, 1024)"]
    global_mlp --> pool["沿点维度最大池化<br/>全局特征 (B, 1024)"]
    pool --> classifier["分类 MLP (512, 256, K)<br/>分类 logits (B, K)"]
    local --> concat["拼接局部特征与逐点广播的全局特征<br/>(B, N, 1088)"]
    pool --> concat
    concat --> point_mlp["共享 MLP (512, 256, 128)"]
    point_mlp --> segmenter["共享 MLP (128, M)<br/>分割 logits (B, N, M)"]
```

`PointNetClassifier.forward` 和 `PointNetSegmenter.forward` 都返回 `(logits, feature_transform)`。损失接口接收原始 logits、整数类别标签和 `(B, 64, 64)` 特征变换矩阵。正交正则对批次中各样本的 `||I - A Aᵀ||_F²` 取均值，默认权重为 `0.001`。 [论文第 4.2 节](https://arxiv.org/pdf/1612.00593#page=4) · [补充材料 C 节](https://arxiv.org/pdf/1612.00593#page=10)
