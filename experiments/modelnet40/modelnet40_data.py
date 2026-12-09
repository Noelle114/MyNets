"""读取 ModelNet40 的类别、划分和逐样本 XYZ 数据。"""

import csv
import random
from itertools import islice
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def category_of(sample_id: str) -> str:
    return sample_id.rsplit("_", 1)[0]


def split_train_val(
    sample_ids: list[str], classes: list[str], val_fraction: float, seed: int
) -> tuple[list[str], list[str]]:
    """在每个类别的官方训练样本中抽取验证样本。"""
    by_class: dict[str, list[str]] = {name: [] for name in classes}
    for sample_id in sample_ids:
        by_class[category_of(sample_id)].append(sample_id)

    rng = random.Random(seed)
    train_ids, val_ids = [], []
    for members in by_class.values():
        if len(members) < 2:
            train_ids.extend(members)
            continue
        rng.shuffle(members)
        val_count = min(len(members) - 1, max(1, round(len(members) * val_fraction)))
        val_ids.extend(members[:val_count])
        train_ids.extend(members[val_count:])
    return train_ids, val_ids


class ModelNet40(Dataset):
    def __init__(
        self,
        root: Path,
        sample_ids: list[str],
        classes: list[str],
        num_points: int,
        *,
        training: bool = False,
    ) -> None:
        labels = {name: index for index, name in enumerate(classes)}
        self.samples = [
            (root / category_of(sample_id) / f"{sample_id}.txt", labels[category_of(sample_id)])
            for sample_id in sample_ids
        ]
        self.num_points = num_points
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        path, label = self.samples[index]
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = [
                [float(value) for value in row[:3]]
                for row in islice(csv.reader(handle), self.num_points)
            ]
        if not rows:
            raise ValueError(f"点云文件为空：{path}")
        points = torch.tensor(rows, dtype=torch.float32)
        if points.ndim != 2 or points.size(1) != 3:
            raise ValueError(f"点云文件需要至少三列 XYZ：{path}")

        # 将点云中心移到原点，再按最远点的距离缩放。
        points = points - points.mean(dim=0)
        points = points / points.norm(dim=1).amax().clamp_min(1e-6)
        if points.size(0) < self.num_points:
            indices = torch.arange(self.num_points) % points.size(0)
            points = points[indices]

        if self.training:
            scale = torch.empty(1).uniform_(0.8, 1.25)
            shift = torch.empty(3).uniform_(-0.1, 0.1)
            points = points * scale + shift
        return points, label
