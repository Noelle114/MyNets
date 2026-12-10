# ScanNet v2 语义分割实验

`run.py` 提供 `train`、`validate`、`test` 三个子命令，按 PointNet++ 论文的 ScanNet 设置把场景切成 1.5 m 立方块，每块 4096 点、21 类。命令行配置、日志和检查点组织与 `experiments/modelnet40` 保持一致。 [官方 scannet_dataset.py](https://github.com/charlesq34/pointnet2/blob/master/scannet/scannet_dataset.py)

- `train` 从官方训练集 1201 个场景里抽块训练，每 `--val-every` 轮在官方验证集 312 个场景上评估，保存 `best_model.pth`、`last_model.pth` 和 `train.log`。
- `validate` 加载检查点，在检查点记录的验证场景上评估。
- `test` 读取 `scannetv2_test.txt`。ScanNet v2 的 100 个测试场景标注未公开，本地没有这些文件时该命令会给出明确报错，此时请用 `validate`。

## 数据

场景目录默认 `data/scannet_scenes_npy`，每个场景一个 `sceneXXXX_XX.npy`，形状 `(N, 8)`：

```text
data/
├── scannet_scenes_npy/            # 1513 个场景数组
│   └── scene0000_00.npy           # x y z r g b instance semantic
└── scannet_v2_raw/                # 官方原始场景与划分文件
    ├── scannetv2_train.txt        # 1201 个场景
    ├── scannetv2_val.txt          # 312 个场景
    ├── scannetv2_test.txt         # 100 个场景（标注未公开）
    └── scannetv2-labels.combined.tsv
```

`semantic` 列的 0~20 对应 `scannet_data.CLASS_NAMES`，0 号是未标注区域。实验只把前三列坐标送进网络 `(B, N, 3)`，颜色和实例号保留在数据里但不参与计算；需要时可在 `scannet_data.sample_block` 里改成前六列，同时把模型输入通道改宽。

训练块以场景内随机一点为中心，位置在第一次用到该场景时按种子确定，块内的点每轮重新采样 4096 个；验证和测试块按 `--block-size` 把包围盒切成互不重叠的网格，块内用固定种子采样，保证结果可复现。块内点数少于 64 的网格会被跳过。

## 与论文的差异

- 输入只用 XYZ；论文的 ScanNet 实验用了 XYZ + RGB。
- 测试块互不重叠、不做重叠块的投票融合；论文在测试时用 0.5 m 步长重叠块再逐点投票。
- mIoU 在 20 个语义类上平均，0 号未标注类不参与；整体准确率按全部点计算。

## PowerShell 启动

在项目根目录，用已安装 PyTorch 的 Python 启动训练：

```powershell
python experiments/scannet/run.py train --model pointnetpp.segmentation
```

单独评估时，把下面的路径替换为要评估的检查点：

```powershell
python experiments/scannet/run.py validate --checkpoint '路径/best_model.pth'
python experiments/scannet/run.py test --checkpoint '路径/best_model.pth'
```

在 CPU 上快速试跑，每轮最多训练 2 批、验证 2 批：

```powershell
python experiments/scannet/run.py train --epochs 1 --batch-size 2 --num-points 1024 --max-batches 2 --device cpu
```

## 命令行参数

参数放在子命令后面，三个子命令都可以加 `-h` 查看用法。

### 共用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--scene-dir 路径` | `data/scannet_scenes_npy`（评估时用检查点记录的路径） | 场景 npy 目录。 |
| `--split-dir 路径` | `data/scannet_v2_raw` | 含 `scannetv2_*.txt` 的目录。 |
| `--device 设备` | `auto` | `auto` 时 CUDA 可用就选 `cuda`。 |
| `--batch-size 整数` | `16` | 每批块数，训练至少为 2。 |
| `--workers 整数` | `0` | DataLoader 工作进程数。 |
| `--max-batches 整数` | 不限 | 每个循环的批次数上限，用于试跑。 |
| `--block-size 数值` | `1.5` | 立方块边长（米）。 |

### `train` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model 模型名` | `pointnet` | 内置 PointNet，或提供 `get_model(num_classes)` 的模块名，例如 `pointnetpp.segmentation`。 |
| `--epochs 整数` | `100` | 训练轮数。 |
| `--num-points 整数` | `4096` | 每个块的采样点数。 |
| `--blocks-per-scene 整数` | `4` | 每个训练场景每轮贡献的块数。 |
| `--learning-rate 数值` | `0.001` | Adam 初始学习率。 |
| `--weight-decay 数值` | `0.0` | Adam 权重衰减。 |
| `--lr-decay-every 整数` | `20` | 每多少轮把学习率乘以 0.7，0 表示不衰减。 |
| `--val-every 整数` | `5` | 每多少轮验证一次；验证集有 7000 多块，每轮都跑代价高。 |
| `--reg-weight 数值` | `0.001` | 特征变换正交正则项权重，仅对返回 `(logits, feature_transform)` 的模型生效。 |
| `--seed 整数` | `42` | 随机种子。 |
| `--run-dir 路径` | `experiments/scannet/runs/<模型名>/<时间戳>` | 保存日志和检查点的目录。 |

### `validate`、`test` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--checkpoint 路径` | 必填 | 要加载的 `.pth` 文件。 |

评估时模型名、点数、块边长和正则项权重从检查点读取。
