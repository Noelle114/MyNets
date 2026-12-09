# ShapeNetPart 分割实验

`run.py` 提供 `train`、`validate`、`test` 三个子命令。命令行配置、实验日志和最佳权重的组织参照 Pointnet_Pointnet2_pytorch 的分割实验，与同项目的 `experiments/modelnet40` 保持一致。 [训练脚本](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/blob/master/train_partseg.py) · [测试脚本](https://github.com/yanx27/Pointnet_Pointnet2_pytorch/blob/master/test_partseg.py)

- `train` 使用官方训练划分，每轮训练后评估官方验证划分，保存 `best_model.pth`、`last_model.pth` 和 `train.log`。
- `validate` 加载检查点，使用训练时保存在检查点里的验证样本。
- `test` 加载检查点，根据官方测试划分计算损失、逐点准确率和各类 mIoU。

## 数据

数据目录默认为 `data/shapenetcore_partanno_segmentation_benchmark_v0_normal`，来自官方的带法向量版本：

```text
data/shapenetcore_partanno_segmentation_benchmark_v0_normal/
├── 02691156/ ... 04379243/      16 个类别目录，文件名是模型 ID
├── synsetoffset2category.txt    类别名与 synset ID 的对照
└── train_test_split/            shuffled_train(12137) / val(1870) / test(2874)
```

每个 `.txt` 是空格分隔的七列：`x y z nx ny nz part`。前六列是坐标和法向量，第七列是**全局**部件编号（Airplane 占 0–3，Table 占 47–49，共 50 个部件）。实验只把前三列坐标送进网络 `(B, N, 3)`，法向量保留在数据里但不参与计算 —— 需要时可在 `shapenet_part_data.py` 里改成前六列，同时把模型输入通道改成 6。

类别与部件编号的对应关系记在 `shapenet_part_data.py` 的 `SEG_CLASSES` 中，顺序与原始 PointNet 一致。

## PowerShell 启动

在项目根目录，用已安装 PyTorch 的 Python 启动训练：

```powershell
python experiments/shapenet_part/run.py train
```

训练日志会打印 `best_checkpoint` 路径。单独评估时，把下面的路径替换为要评估的检查点：

```powershell
python experiments/shapenet_part/run.py validate --checkpoint '路径/best_model.pth'
python experiments/shapenet_part/run.py test --checkpoint '路径/best_model.pth'
```

在 CPU 上快速试跑一轮，每轮最多训练 2 批、验证 2 批：

```powershell
python experiments/shapenet_part/run.py train --epochs 1 --batch-size 4 --max-batches 2 --device cpu
```

## Bash 启动

```bash
PYTHON=python experiments/shapenet_part/launch.sh quick   # 1 轮、每轮 2 批
PYTHON=python experiments/shapenet_part/launch.sh train   # 完整训练 + validate + test
```

`launch.sh` 与 `launch.cmd` 等价：按时间戳新建 `runs/pointnet/<时间戳>`，依次执行 train、validate、test。

## 命令行参数

参数放在子命令后面。三个子命令都可以加 `-h` 或 `--help` 查看各自的用法，例如 `python experiments/shapenet_part/run.py train --help`。

### `train`、`validate`、`test` 共用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data-root 路径` | `train` 使用 `data/shapenetcore_partanno_segmentation_benchmark_v0_normal`，`validate` 和 `test` 使用检查点记录的路径 | ShapeNetPart 数据目录。旧检查点记录的默认数据路径失效时，评估会尝试当前项目的默认数据目录。自定义数据目录迁移后，可用此参数指定新位置。 |
| `--device 设备` | `auto` | CUDA 可用时选用 `cuda`，否则用 `cpu`。也可显式指定 `cpu`、`cuda` 或 `cuda:0` 等设备。 |
| `--batch-size 整数` | `16` | 每批点云数量。训练至少为 `2`，验证和测试至少为 `1`。 |
| `--workers 整数` | `0` | DataLoader 工作进程数。`0` 表示在主进程加载，取值必须大于或等于 `0`。读取两万个小文件时把它调到 8 能把 GPU 喂满。 |
| `--max-batches 整数` | 不限 | 每次训练、验证或测试循环最多处理的批数，取值为正整数。对 `train` 每轮的训练和验证分别生效。 |
| `--amp` | 关闭 | 使用自动混合精度（fp16）加速。损失仍在 fp32 下计算。**实测在 V100 上跑满一轮会发散**（T-Net 输出的变换矩阵超出 fp16 表示范围），仅作实验开关保留，正式训练请勿开启。 |

### `train` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model 模型名` | `pointnet` | 选择内置 PointNet，或填写提供 `get_model(num_classes)` 的 Python 模块名。 |
| `--epochs 整数` | `200` | 训练轮数，取值为正整数。 |
| `--num-points 整数` | `2048` | 每个点云输入模型的点数，取值为正整数。 |
| `--learning-rate 数值` | `0.001` | Adam 的初始学习率。 |
| `--reg-weight 数值` | `0.001` | 特征变换正交正则项的权重。 |
| `--seed 整数` | `42` | PyTorch 随机种子，控制网络初始化和训练时的随机取点。 |
| `--run-dir 路径` | `experiments/shapenet_part/runs/<模型名>/<时间戳>` | 保存 `train.log` 和 `checkpoints/` 的目录。每次新实验使用新目录。 |

### `validate` 和 `test` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--checkpoint 路径` | 必填 | 要加载的 `.pth` 文件，例如训练生成的 `best_model.pth` 或 `last_model.pth`。 |

评估时，模型名、点数和正则项权重从检查点读取。`validate` 使用检查点记录的验证划分，`test` 使用数据目录中的官方测试划分。

## 指标

- `accuracy`：逐点准确率，所有类别的点混在一起统计，会被点数多的类别（如 Chair、Table）主导。
- `miou`：先按类别计算各部件 IoU 再对部件取平均，最后对 16 个类别取平均。这是分割论文里报告的主指标，比 `accuracy` 更能反映小部件的效果。

训练时按验证集的 `accuracy` 保留 `best_model.pth`，同时每轮覆盖 `last_model.pth`。

## 接入其他网络

默认模型 `pointnet` 直接使用 `pointnet/segmentation.py` 中的 `PointNetSegmenter`，分割头通过 `pointnet/encoder.py` 提取全局特征后与局部特征拼接。

以后可以在项目根目录添加自己的网络包，通过 `train --model 包名.模块名` 指定。该模块提供 `get_model(num_classes)`，返回接收 `(B, N, 3)` 点云的 PyTorch 模型。模型可返回 `(B, N, M)` 的分割 logits，或返回 `(logits, feature_transform)` 来额外计算特征变换正则项。验证和测试从检查点读取模型名。
