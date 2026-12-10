"""读取 ScanNet v2 场景点云，按 1.5 m 立方块切出训练与评估样本。"""

import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


# 论文的 ScanNet 语义分割共 21 类，0 号是未标注区域。
CLASS_NAMES = [
    "unannotated", "wall", "floor", "chair", "table", "desk", "bed", "bookshelf",
    "sofa", "sink", "bathtub", "toilet", "curtain", "counter", "door", "window",
    "shower curtain", "refridgerator", "picture", "cabinet", "otherfurniture",
]
NUM_CLASSES = len(CLASS_NAMES)

DEFAULT_BLOCK_SIZE = 1.5


def read_split(path: Path) -> list[str]:
    """读取官方划分文件，每行一个场景名。"""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [line.strip().rstrip("/") for line in lines if line.strip()]


@lru_cache(maxsize=8)
def load_scene(path: str) -> np.ndarray:
    """读取一个场景的 (N, 8) 数组，列为 x y z r g b instance semantic。

    每个 DataLoader 进程各自缓存最近 8 个场景，避免把 1513 个场景全读进内存。
    """
    return np.load(path, mmap_mode="r")


def scene_xyz(scene: np.ndarray) -> np.ndarray:
    """取出场景坐标，numpy 视图不复制数据。"""
    return np.asarray(scene[:, :3])


def sample_block(
    scene: np.ndarray,
    origin: np.ndarray,
    num_points: int,
    rng: random.Random,
    block_size: float,
) -> tuple[Tensor, Tensor] | None:
    """取以 origin 为下角、边长为 block_size 的立方块，采样 num_points 个点。

    返回块内坐标 (num_points, 3)（已减去块质心）和逐点语义标签 (num_points,)。
    块内没有点时返回 None。
    """
    xyz = scene_xyz(scene)
    inside = np.all((xyz >= origin) & (xyz < origin + block_size), axis=1)
    index = np.flatnonzero(inside)
    if index.size == 0:
        return None
    candidates = index.tolist()
    if index.size >= num_points:
        picked = rng.sample(candidates, num_points)
    else:
        picked = rng.choices(candidates, k=num_points)
    block = np.asarray(scene[picked])
    coordinates = torch.from_numpy(np.ascontiguousarray(block[:, :3], dtype=np.float32))
    coordinates = coordinates - coordinates.mean(dim=0)
    labels = torch.from_numpy(np.ascontiguousarray(block[:, 7], dtype=np.int64))
    return coordinates, labels


def grid_origins(scene: np.ndarray, block_size: float) -> list[np.ndarray]:
    """把场景包围盒按 block_size 切成互不重叠的立方块，返回各块的下角坐标。"""
    xyz = scene_xyz(scene)
    lower = xyz.min(axis=0)
    span = np.floor((xyz.max(axis=0) - lower) / block_size).astype(int) + 1
    return [
        lower + np.array([i, j, k], dtype=np.float64) * block_size
        for i in range(span[0])
        for j in range(span[1])
        for k in range(span[2])
    ]


class ScanNetBlocks(Dataset):
    """训练用：每个场景抽取若干立方块，块的位置固定，块内的点每轮重新采样。"""

    def __init__(
        self,
        scene_dir: Path,
        scene_ids: list[str],
        num_points: int,
        *,
        blocks_per_scene: int = 4,
        block_size: float = DEFAULT_BLOCK_SIZE,
        seed: int = 42,
    ) -> None:
        """指定场景目录、场景列表、每场景块数、块边长和采样种子。"""
        self.scene_dir = Path(scene_dir)
        self.scene_ids = list(scene_ids)
        self.num_points = num_points
        self.blocks_per_scene = blocks_per_scene
        self.block_size = block_size
        self.rng = random.Random(seed)
        self.seed = seed
        # 各块以场景内随机一点为中心，第一次用到该场景时定好，之后只重新采样点。
        self._origins: dict[int, np.ndarray] = {}

    def _origins_of(self, scene_index: int) -> np.ndarray:
        """按种子为某个场景确定各块的下角坐标，避免启动时把所有场景读一遍。"""
        if scene_index not in self._origins:
            scene_id = self.scene_ids[scene_index]
            scene = load_scene(str(self.scene_dir / (scene_id + ".npy")))
            xyz = scene_xyz(scene)
            picker = np.random.default_rng(self.seed + scene_index)
            centers = xyz[picker.integers(0, len(xyz), self.blocks_per_scene)]
            self._origins[scene_index] = centers - self.block_size / 2
        return self._origins[scene_index]

    def __len__(self) -> int:
        return len(self.scene_ids) * self.blocks_per_scene

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        scene_index, block_index = divmod(index, self.blocks_per_scene)
        scene_id = self.scene_ids[scene_index]
        scene = load_scene(str(self.scene_dir / (scene_id + ".npy")))
        origin = self._origins_of(scene_index)[block_index]
        block_size = self.block_size
        # 少数块恰好落在空白处时会取不到点，沿坐标轴微移直到有采样点。
        for attempt in range(10):
            sampled = sample_block(scene, origin, self.num_points, self.rng, block_size)
            if sampled is not None:
                return sampled
            origin = origin + 0.1 * (attempt + 1)
        raise ValueError("该块连续 10 次没有采到点：" + scene_id)


class ScanNetGrid(Dataset):
    """评估用：把场景按固定网格切成互不重叠的块，块内用固定种子确定性采样。"""

    def __init__(
        self,
        scene_dir: Path,
        scene_ids: list[str],
        num_points: int,
        *,
        block_size: float = DEFAULT_BLOCK_SIZE,
        min_points: int = 64,
        seed: int = 42,
    ) -> None:
        """指定场景目录、场景列表、块边长、块内最少点数和采样种子。"""
        self.scene_dir = Path(scene_dir)
        self.num_points = num_points
        self.block_size = block_size
        self.seed = seed
        self.samples: list[tuple[str, np.ndarray]] = []
        for scene_id in scene_ids:
            scene = load_scene(str(self.scene_dir / (scene_id + ".npy")))
            xyz = scene_xyz(scene)
            for origin in grid_origins(scene, block_size):
                inside = np.all((xyz >= origin) & (xyz < origin + block_size), axis=1)
                if int(inside.sum()) >= min_points:
                    self.samples.append((scene_id, origin))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        scene_id, origin = self.samples[index]
        scene = load_scene(str(self.scene_dir / (scene_id + ".npy")))
        rng = random.Random(self.seed + index)
        sampled = sample_block(scene, origin, self.num_points, rng, self.block_size)
        if sampled is None:
            raise ValueError("评估块内没有点：" + scene_id)
        return sampled
