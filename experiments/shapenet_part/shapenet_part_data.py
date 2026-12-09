"""读取 ShapeNetPart 的类别、划分和逐点分割标注。"""

import json
import random
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import Dataset


# 16 个类别各自占用的全局部件编号，顺序与原始 PointNet 的 seg_classes 一致。
SEG_CLASSES: dict[str, list[int]] = {
    "Airplane": [0, 1, 2, 3],
    "Bag": [4, 5],
    "Cap": [6, 7],
    "Car": [8, 9, 10, 11],
    "Chair": [12, 13, 14, 15],
    "Earphone": [16, 17, 18],
    "Guitar": [19, 20, 21],
    "Knife": [22, 23],
    "Lamp": [24, 25, 26, 27],
    "Laptop": [28, 29],
    "Motorbike": [30, 31, 32, 33, 34, 35],
    "Mug": [36, 37],
    "Pistol": [38, 39, 40],
    "Rocket": [41, 42, 43],
    "Skateboard": [44, 45, 46],
    "Table": [47, 48, 49],
}

NUM_PARTS = 50


def read_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def read_categories(root: Path) -> tuple[list[str], list[str]]:
    """读取 synsetoffset2category.txt，按文件顺序返回类别名和对应的 synset ID。"""
    names: list[str] = []
    synsets: list[str] = []
    for line in read_lines(root / "synsetoffset2category.txt"):
        name, synset = line.split("\t")
        names.append(name.strip())
        synsets.append(synset.strip())
    unknown = sorted(set(names) - set(SEG_CLASSES))
    if unknown:
        raise ValueError(f"类别不在 SEG_CLASSES 中：{', '.join(unknown)}")
    return names, synsets


def read_split(path: Path) -> list[tuple[str, str]]:
    """读取官方 json 划分，返回 (synset, 模型 ID) 列表。"""
    samples: list[tuple[str, str]] = []
    for entry in json.loads(path.read_text(encoding="utf-8")):
        parts = entry.split("/")
        if len(parts) < 2:
            raise ValueError(f"无法解析的划分条目：{entry}")
        samples.append((parts[-2], parts[-1]))
    return samples


class ShapeNetPart(Dataset):
    """按文件加载 (N, 7) 的逐点记录，拆成 XYZ 坐标和全局部件编号。"""

    def __init__(
        self,
        root: Path,
        samples: list[tuple[str, str]],
        categories: list[str],
        synsets: list[str],
        num_points: int,
        *,
        training: bool = False,
    ) -> None:
        index_of = {synset: index for index, synset in enumerate(synsets)}
        self.samples = [
            (root / synset / f"{model_id}.txt", index_of[synset])
            for synset, model_id in samples
        ]
        self.categories = categories
        self.num_points = num_points
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor, int]:
        path, category = self.samples[index]
        rows = [
            [float(value) for value in line.split()]
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if not rows:
            raise ValueError(f"点云文件为空：{path}")
        data = torch.tensor(rows, dtype=torch.float32)
        if data.ndim != 2 or data.size(1) < 7:
            raise ValueError(f"点云文件需要七列（XYZ、法向量、部件编号）：{path}")

        # 第 1 到第 3 列是坐标，第 7 列是全局的部件编号。
        points = data[:, :3]
        labels = data[:, 6].to(torch.long)

        # 将点云中心移到原点，再按最远点的距离缩放。
        points = points - points.mean(dim=0)
        points = points / points.norm(dim=1).amax().clamp_min(1e-6)

        # 按点数重采样：训练时随机取点，评估时等间隔取点，点数不足则循环复制。
        count = points.size(0)
        if count >= self.num_points:
            if self.training:
                chosen = torch.randperm(count)[: self.num_points]
            else:
                chosen = torch.linspace(0, count - 1, steps=self.num_points).round().long()
            chosen = chosen.clamp_(0, count - 1)
            points, labels = points[chosen], labels[chosen]
        else:
            indices = torch.arange(self.num_points) % count
            points, labels = points[indices], labels[indices]

        if self.training:
            scale = torch.empty(1).uniform_(0.8, 1.25)
            shift = torch.empty(3).uniform_(-0.1, 0.1)
            points = points * scale + shift
            points = points + torch.randn_like(points) * 0.02
        return points, labels, category
