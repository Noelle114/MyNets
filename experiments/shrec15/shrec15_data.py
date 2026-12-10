"""读取 SHREC15 非刚性网格，采样成点云并给出 50 类标签。"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


def read_classes(path: Path) -> tuple[list[str], dict[str, int]]:
    """解析 PSB 格式的 test.cla，返回类别名列表和样本 ID 到类别下标的映射。"""
    lines = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if not lines or not lines[0].startswith("PSB"):
        raise ValueError("不是 PSB 格式的分类文件：" + str(path))
    total_classes, _ = (int(value) for value in lines[1].split())

    # 文件里每类一行"类名 组号 样本数"，组号恒为 0，类别下标按块的先后顺序取。
    classes: list[str] = []
    labels: dict[str, int] = {}
    cursor = 2
    while cursor < len(lines):
        parts = lines[cursor].split()
        if len(parts) != 3:
            raise ValueError("分类文件第 " + str(cursor + 1) + " 行格式不对：" + lines[cursor])
        name, count = parts[0], int(parts[2])
        members = lines[cursor + 1: cursor + 1 + count]
        index = len(classes)
        classes.append(name)
        for member in members:
            labels[member.strip()] = index
        cursor += 1 + count
    if len(classes) != total_classes:
        raise ValueError("类别数与文件声明不一致：" + str(len(classes)) + " != " + str(total_classes))
    return classes, labels


@lru_cache(maxsize=256)
def read_off(path: str) -> tuple[np.ndarray, np.ndarray]:
    """读取 OFF 三角网格，返回顶点 (V, 3) 与三角面 (F, 3)。

    每个进程缓存最近 256 个网格，避免反复解析文本。
    """
    with open(path, encoding="utf-8") as handle:
        if handle.readline().strip() != "OFF":
            raise ValueError("不是 OFF 文件：" + path)
        counts = handle.readline().split()
        vertex_count, face_count = int(counts[0]), int(counts[1])
        vertices = np.array(
            [[float(value) for value in handle.readline().split()[:3]] for _ in range(vertex_count)],
            dtype=np.float64,
        )
        faces = np.array(
            [[int(value) for value in handle.readline().split()[1:4]] for _ in range(face_count)],
            dtype=np.int64,
        )
    return vertices, faces


def sample_surface(
    vertices: np.ndarray, faces: np.ndarray, num_points: int, rng: np.random.Generator
) -> Tensor:
    """按面积加权在三角面上均匀采样，返回 (num_points, 3) 的单位球点云。"""
    triangles = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    )
    weights = areas / areas.sum()
    picked = rng.choice(len(faces), size=num_points, p=weights)
    u = rng.random((num_points, 1))
    v = rng.random((num_points, 1))
    flip = (u + v) > 1.0
    u[flip] = 1.0 - u[flip]
    v[flip] = 1.0 - v[flip]
    a = vertices[faces[picked, 0]]
    b = vertices[faces[picked, 1]]
    c = vertices[faces[picked, 2]]
    points = a + u * (b - a) + v * (c - a)

    # 与 ModelNet40 一致：质心移到原点，再缩放到单位球。
    points = points - points.mean(axis=0)
    points = points / max(np.linalg.norm(points, axis=1).max(), 1e-8)
    return torch.from_numpy(points.astype(np.float32))


def augment(points: Tensor) -> Tensor:
    """训练增强：绕竖直轴随机旋转、三轴扰动、缩放、平移、抖动，最后打乱点序。"""
    angle = float(torch.empty(1).uniform_(0.0, 2.0 * math.pi))
    cosine, sine = math.cos(angle), math.sin(angle)
    points = points @ points.new_tensor(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]]
    )

    ax, ay, az = (float(value) for value in (0.06 * torch.randn(3)).clamp(-0.18, 0.18))
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    rx = points.new_tensor([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    ry = points.new_tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    rz = points.new_tensor([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    points = points @ (rz @ ry @ rx)

    points = points * float(torch.empty(1).uniform_(0.8, 1.25))
    points = points + torch.empty(3).uniform_(-0.1, 0.1)
    points = points + (0.01 * torch.randn_like(points)).clamp(-0.05, 0.05)
    return points[torch.randperm(points.size(0))]


def split_train_val(
    sample_ids: list[str], labels: dict[str, int], num_classes: int, val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """按类别从样本中划出验证集，每类至少保留一个训练样本。"""
    by_class: dict[int, list[str]] = {index: [] for index in range(num_classes)}
    for sample_id in sample_ids:
        by_class[labels[sample_id]].append(sample_id)

    rng = np.random.default_rng(seed)
    train_ids, val_ids = [], []
    for members in by_class.values():
        if len(members) < 2:
            train_ids.extend(members)
            continue
        order = rng.permutation(len(members))
        members = [members[position] for position in order]
        val_count = min(len(members) - 1, max(1, round(len(members) * val_fraction)))
        val_ids.extend(members[:val_count])
        train_ids.extend(members[val_count:])
    return train_ids, val_ids


class Shrec15(Dataset):
    """SHREC15 非刚性形状分类数据集，每个样本是一朵 num_points 点的点云。"""

    def __init__(
        self,
        mesh_dir: Path,
        sample_ids: list[str],
        labels: dict[str, int],
        num_points: int,
        *,
        training: bool = False,
        seed: int = 42,
    ) -> None:
        """指定网格目录、样本列表、标签映射、点数、是否训练和采样种子。"""
        self.mesh_dir = Path(mesh_dir)
        self.samples = [(sample_id, labels[sample_id]) for sample_id in sample_ids]
        self.num_points = num_points
        self.training = training
        self.seed = seed

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample_id, label = self.samples[index]
        vertices, faces = read_off(str(self.mesh_dir / ("T" + sample_id + ".off")))
        # 同一样本每次采到同一组点（与 ModelNet40 的确定性取样一致），训练时再叠随机增强。
        rng = np.random.default_rng(self.seed + index)
        points = sample_surface(vertices, faces, self.num_points, rng)
        if self.training:
            points = augment(points)
        return points, label
