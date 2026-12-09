# ModelNet40 分类实验

`run.py` 提供 `train`、`validate`、`test` 三个子命令。命令行配置、实验日志和最佳权重的组织参考 Pointnet_Pointnet2_pytorch。 [训练脚本](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/blob/master/train_classification.py) · [测试脚本](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/blob/master/test_classification.py)

- `train` 从官方训练列表按类别划出约 10% 作验证，每轮训练后评估验证集，保存 `best_model.pth`、`last_model.pth` 和 `train.log`。
- `validate` 加载检查点，使用训练时保存在检查点里的验证样本 ID。
- `test` 加载检查点，根据官方测试列表计算损失、整体准确率和各类准确率的平均值。

## PowerShell 启动

在项目根目录，用已安装 PyTorch 的 Python 启动训练：

```powershell
python experiments/modelnet40/run.py train
```

训练日志会打印 `best_checkpoint` 路径。单独评估时，把下面的路径替换为要评估的检查点：

```powershell
python experiments/modelnet40/run.py validate --checkpoint '路径/best_model.pth'
python experiments/modelnet40/run.py test --checkpoint '路径/best_model.pth'
```

在 CPU 上快速试跑一轮，每轮最多训练 2 批、验证 2 批：

```powershell
python experiments/modelnet40/run.py train --epochs 1 --batch-size 4 --max-batches 2 --device cpu
```

## 命令行参数

参数放在子命令后面。三个子命令都可以加 `-h` 或 `--help` 查看各自的用法，例如 `python experiments/modelnet40/run.py train --help`。

### `train`、`validate`、`test` 共用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data-root 路径` | `train` 使用 `data/modelnet40_normal_resampled`，`validate` 和 `test` 使用检查点记录的路径 | ModelNet40 数据目录。旧检查点记录的默认数据路径失效时，评估会尝试当前项目的 `data/modelnet40_normal_resampled`。自定义数据目录迁移后，可用此参数指定新位置。 |
| `--device 设备` | `auto` | CUDA 可用时选用 `cuda`，否则用 `cpu`。也可显式指定 `cpu`、`cuda` 或 `cuda:0` 等设备。 |
| `--batch-size 整数` | `24` | 每批点云数量。训练至少为 `2`，验证和测试至少为 `1`。 |
| `--workers 整数` | `0` | DataLoader 工作进程数。`0` 表示在主进程加载，取值必须大于或等于 `0`。 |
| `--max-batches 整数` | 不限 | 每次训练、验证或测试循环最多处理的批数，取值为正整数。对 `train` 每轮的训练和验证分别生效。 |

### `train` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model 模型名` | `pointnet` | 选择内置 PointNet，或填写提供 `get_model(num_classes)` 的 Python 模块名。 |
| `--epochs 整数` | `200` | 训练轮数，取值为正整数。 |
| `--num-points 整数` | `1024` | 每个点云输入模型的 XYZ 点数，取值为正整数。 |
| `--learning-rate 数值` | `0.001` | Adam 的初始学习率。 |
| `--reg-weight 数值` | `0.001` | 特征变换正交正则项的权重。 |
| `--val-fraction 小数` | `0.1` | 从官方训练集按类别划出验证样本的比例，取值在 `0` 和 `1` 之间。 |
| `--seed 整数` | `42` | PyTorch 随机种子和训练集、验证集划分种子。 |
| `--run-dir 路径` | `experiments/modelnet40/runs/<模型名>/<时间戳>` | 保存 `train.log` 和 `checkpoints/` 的目录。每次新实验使用新目录。 |

### `validate` 和 `test` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--checkpoint 路径` | 必填 | 要加载的 `.pth` 文件，例如训练生成的 `best_model.pth` 或 `last_model.pth`。 |

评估时，模型名、点数和正则项权重从检查点读取。`validate` 使用检查点记录的验证划分，`test` 使用数据目录中的官方测试列表。

## 接入其他网络

默认模型 `pointnet` 直接使用 `pointnet/classification.py` 中的 `PointNetClassifier`，分类器通过 `pointnet/encoder.py` 提取全局特征。

以后可以在项目根目录添加自己的网络包，通过 `train --model 包名.模块名` 指定。该模块提供 `get_model(num_classes)`，返回接收 `(B, N, 3)` 点云的 PyTorch 模型。模型可返回 `(B, K)` 的分类 logits，或返回 `(logits, feature_transform)` 来额外计算特征变换正则项。验证和测试从检查点读取模型名。
