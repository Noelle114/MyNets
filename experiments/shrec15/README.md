# SHREC15 非刚性形状分类实验

`run.py` 提供 `train`、`validate`、`test` 三个子命令。SHREC15 的官方形态是 1200 个水密三角网格，实验先用面积加权采样把网格变成点云，再做 50 类分类。命令行配置、日志和检查点组织与 `experiments/modelnet40` 保持一致。

- `train` 按类别从 1200 个样本中划出约 `--val-fraction` 作验证集，每轮训练后评估验证集，保存 `best_model.pth`、`last_model.pth` 和 `train.log`。
- `validate` 加载检查点，评估训练时留出的验证样本。
- `test` 评估同一批留出样本：SHREC15 官方不提供单独的测试划分，所以 `test` 与 `validate` 等价，日志里会打印说明。

## 数据

```text
data/shrec15/
├── SHREC15NonRigidTestDB/          # 1200 个 .off 网格，T0.off ~ T1199.off
└── meta/SHREC15_Non-rigid_ToolKit/
    └── test.cla                    # PSB 格式分类标注，50 类 × 24 个样本
```

`test.cla` 的结构是 `PSB 1`、`50 1200`，随后每类一行 `类名 组号 样本数`，再跟 `样本数` 行模型编号，类与类之间有空行。文件里的组号恒为 `0`，真正的类别下标按块的先后顺序生成（`alien` 是 0 号，`Woodman` 是 49 号）。`shrec15_data.read_classes` 把它解析成类别名列表和 `编号 → 类别下标` 的映射。

网格是 OFF ASCII 格式，`shrec15_data.sample_surface` 按三角面面积加权撒点，再把点云质心移到原点、缩放到单位球，与 ModelNet40 的归一化方式一致。同一样本每次采到同一组点，训练时叠加随机增强（绕竖直轴旋转、三轴扰动、缩放、平移、抖动、打乱点序）。

## 与论文的差异

- 论文在 SHREC15 上做 5 折交叉验证并报告平均精度；这里用单次按类别留出（默认 20%）简化实现，`--val-fraction` 可调。
- 采样点数和网络输入与 ModelNet40 实验一致（1024 点、XYZ）。

## PowerShell 启动

在项目根目录，用已安装 PyTorch 的 Python 启动训练：

```powershell
python experiments/shrec15/run.py train --model pointnetpp.classification
```

单独评估时，把下面的路径替换为要评估的检查点：

```powershell
python experiments/shrec15/run.py validate --checkpoint '路径/best_model.pth'
python experiments/shrec15/run.py test --checkpoint '路径/best_model.pth'
```

在 CPU 上快速试跑一轮，每轮最多训练 2 批、验证 2 批：

```powershell
python experiments/shrec15/run.py train --epochs 1 --batch-size 4 --max-batches 2 --device cpu
```

## 命令行参数

参数放在子命令后面，三个子命令都可以加 `-h` 查看用法。

### 共用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--mesh-dir 路径` | `data/shrec15/SHREC15NonRigidTestDB`（评估时用检查点记录的路径） | OFF 网格目录。 |
| `--label-file 路径` | `data/shrec15/meta/SHREC15_Non-rigid_ToolKit/test.cla` | PSB 格式分类文件。 |
| `--device 设备` | `auto` | `auto` 时 CUDA 可用就选 `cuda`。 |
| `--batch-size 整数` | `16` | 每批点云数量，训练至少为 2。 |
| `--workers 整数` | `0` | DataLoader 工作进程数。 |
| `--max-batches 整数` | 不限 | 每个循环的批次数上限，用于试跑。 |

### `train` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model 模型名` | `pointnet` | 内置 PointNet，或提供 `get_model(num_classes)` 的模块名，例如 `pointnetpp.classification`。 |
| `--epochs 整数` | `100` | 训练轮数。 |
| `--num-points 整数` | `1024` | 每个样本的采样点数。 |
| `--learning-rate 数值` | `0.001` | Adam 初始学习率。 |
| `--weight-decay 数值` | `0.0` | Adam 权重衰减。 |
| `--lr-decay-every 整数` | `20` | 每多少轮把学习率乘以 0.7，0 表示不衰减。 |
| `--reg-weight 数值` | `0.001` | 特征变换正交正则项权重，仅对返回 `(logits, feature_transform)` 的模型生效。 |
| `--val-fraction 小数` | `0.2` | 按类别划出的验证比例，取值在 0 和 1 之间。 |
| `--seed 整数` | `42` | 随机种子，也用于划分和点采样。 |
| `--run-dir 路径` | `experiments/shrec15/runs/<模型名>/<时间戳>` | 保存日志和检查点的目录。 |

### `validate`、`test` 专用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--checkpoint 路径` | 必填 | 要加载的 `.pth` 文件。 |

评估时模型名、点数、验证样本和正则项权重从检查点读取。
