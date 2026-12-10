# PointNet++

分类和分割共享两级局部集合抽象与一级全局集合抽象。分类头读取全局特征，分割头通过特征传播和跳连恢复逐点特征。默认配置为论文补充材料 B.1 的 SSG，模型构造时可用 `grouping="msg"` 选择 MSG。MRG 作为独立的跨分辨率集合抽象层使用。[论文图 2](https://arxiv.org/pdf/1706.02413#page=3) · [论文图 3](https://arxiv.org/pdf/1706.02413#page=4) · [补充材料 B.1](https://arxiv.org/pdf/1706.02413#page=11)

| 文件 | 接口 |
| --- | --- |
| `ops.py` | 平方距离、批量取点、FPS、球查询、邻域整理、逆距离加权插值 |
| `set_abstraction.py` | 局部 PointNet、SSG、MSG、MRG、全局 SA |
| `feature_propagation.py` | 插值、跳连拼接和逐点共享 MLP |
| `encoder.py` | 两级局部 SA、全局 SA 与供跳连使用的编码结果 |
| `classification.py`、`segmentation.py` | 任务模型与实验脚本的 `get_model` 接口 |
| `losses.py`、`__init__.py` | 任务损失与包级导出 |

## 数据流

`xyz` 为 `(B, N, 3)`，`features` 为可选的 `(B, N, C)`，`in_channels` 在模型入口表示附加特征数。每个点云至少有一个点。集合抽象使用以下维度记号。[论文 §3.2](https://arxiv.org/pdf/1706.02413#page=3)

| 记号 | 含义 |
| --- | --- |
| `N` | 本层输入点数 |
| `M` | 实际采样的中心数，`M = min(npoints, N)`，对应论文中的 `N′` |
| `K` | 每个中心的邻域采样容量，`K = nsamples` |

球查询返回 `(B, M, K)` 邻域索引，邻居不足时补齐到 `K`。默认 SSG 的两级 `nsamples` 分别为 32 和 64，MSG 按尺度设置 `nsamples`。[作者的 SSG 配置](https://github.com/charlesq34/pointnet2/blob/master/models/pointnet2_cls_ssg.py) · [作者的 MSG 配置](https://github.com/charlesq34/pointnet2/blob/master/models/pointnet2_cls_msg.py)

特征传播从粗层的 `M` 个采样点插值到细层的 `N` 个点，式 (2) 中的最近邻数和逆距离指数分别写作 `k` 和 `p`。[论文 §3.4](https://arxiv.org/pdf/1706.02413#page=5)

```mermaid
flowchart LR
    points["原始点云"] --> sa1["SA1 · 至多 512 个中心 · 128 通道"]
    sa1 --> sa2["SA2 · 至多 128 个中心 · 256 通道"]
    sa2 --> global_sa["全局 SA · 1024 通道"]
    global_sa --> cls["分类头 · B × 类别数"]
    global_sa --> fp3["FP3 · 回到 SA2"]
    sa2 -. 跳连 .-> fp3
    fp3 --> fp2["FP2 · 回到 SA1"]
    sa1 -. 跳连 .-> fp2
    fp2 --> fp1["FP1 · 回到原始点"]
    points -. 跳连 .-> fp1
    fp1 --> seg["分割头 · B × N × 类别数"]
```

分割入口也接收可选的物体类别索引，以便将类别 one-hot 拼入原始点的跳连。两个实验入口约定 `model(xyz)` 返回原始 logits。分割损失在计算交叉熵时将类别维移到第二维。

## ModelNet40 试跑

在项目根目录使用已安装 PyTorch 的 Python 启动两轮 SSG 分类训练。每轮结束后，实验脚本评估验证集并保存检查点。

```powershell
python experiments/modelnet40/run.py train --model pointnetpp.classification --epochs 2 --device cuda
```
