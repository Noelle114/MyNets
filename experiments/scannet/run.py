"""ScanNet v2 室内场景语义分割实验的训练、验证和测试入口。"""

import argparse
import logging
import sys
import time
from datetime import datetime
from importlib import import_module
from itertools import islice
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from scannet_data import (
    CLASS_NAMES,
    DEFAULT_BLOCK_SIZE,
    NUM_CLASSES,
    ScanNetBlocks,
    ScanNetGrid,
    read_split,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
DEFAULT_SCENE_DIR = PROJECT_ROOT / "data" / "scannet_scenes_npy"
DEFAULT_SPLIT_DIR = PROJECT_ROOT / "data" / "scannet_v2_raw"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ScanNet v2 语义分割实验")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--scene-dir", type=Path, help="场景 npy 目录")
    common.add_argument("--split-dir", type=Path, help="含 scannetv2_*.txt 的目录")
    common.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    common.add_argument("--batch-size", type=positive_int, default=16)
    common.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数")
    common.add_argument("--max-batches", type=positive_int, help="每个循环的批次数上限，用于快速试跑")
    common.add_argument(
        "--block-size", type=float, default=DEFAULT_BLOCK_SIZE, help="立方块边长（米），论文用 1.5"
    )

    modes = parser.add_subparsers(dest="mode", required=True)
    train_parser = modes.add_parser("train", parents=[common], help="训练并在若干轮后验证")
    train_parser.add_argument("--model", default="pointnet", help="模型名 pointnet 或提供 get_model 的模块")
    train_parser.add_argument("--epochs", type=positive_int, default=100)
    train_parser.add_argument("--num-points", type=positive_int, default=4096)
    train_parser.add_argument("--blocks-per-scene", type=positive_int, default=4, help="每个训练场景每轮的立方块数")
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--weight-decay", type=float, default=0.0)
    train_parser.add_argument(
        "--lr-decay-every", type=positive_int, default=20, help="每多少轮把学习率乘以 0.7，0 表示不衰减"
    )
    train_parser.add_argument("--val-every", type=positive_int, default=5, help="每多少轮做一次验证")
    train_parser.add_argument("--reg-weight", type=float, default=0.001)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--run-dir", type=Path, help="本次实验的输出目录")
    for mode, help_text in (("validate", "评估官方验证集"), ("test", "评估官方测试集")):
        eval_parser = modes.add_parser(mode, parents=[common], help=help_text)
        eval_parser.add_argument("--checkpoint", type=Path, required=True)

    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers 必须大于或等于 0")
    if args.mode == "train" and args.batch_size < 2:
        parser.error("训练时 --batch-size 至少为 2，供 BatchNorm 使用")
    if args.block_size <= 0:
        parser.error("--block-size 必须大于 0")
    return args


def build_model(name: str, num_classes: int) -> nn.Module:
    sys.path.insert(0, str(PROJECT_ROOT))
    if name == "pointnet":
        from pointnet import PointNetSegmenter

        return PointNetSegmenter(num_classes)

    module = import_module(name)
    return module.get_model(num_classes)


def make_loader(
    dataset, args: argparse.Namespace, device: torch.device, *, training: bool = False
) -> DataLoader:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        drop_last=training,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    if not len(loader):
        raise ValueError("该划分的样本不足，无法组成一批数据")
    return loader


def segmentation_loss(
    logits: Tensor, labels: Tensor, transform: Tensor | None, reg_weight: float
) -> Tensor:
    loss = nn.functional.cross_entropy(logits.transpose(1, 2), labels)
    if transform is not None:
        identity = torch.eye(transform.size(-1), dtype=transform.dtype, device=transform.device)
        difference = identity - transform @ transform.transpose(-1, -2)
        loss = loss + reg_weight * difference.square().sum(dim=(-2, -1)).mean()
    return loss


def mean_iou(confusion: Tensor) -> float:
    """逐类算 IoU 再对 20 个语义类取平均，0 号未标注类不参与。"""
    scores = []
    for part in range(1, NUM_CLASSES):
        true_positive = confusion[part, part].item()
        false_positive = confusion[part].sum().item() - true_positive
        false_negative = confusion[:, part].sum().item() - true_positive
        if true_positive + false_negative > 0:
            scores.append(true_positive / (true_positive + false_positive + false_negative))
    return sum(scores) / len(scores) if scores else 0.0


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    reg_weight: float,
    max_batches: int | None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_points = 0
    total_correct = 0
    confusion = torch.zeros((NUM_CLASSES, NUM_CLASSES), dtype=torch.long, device=device)
    start_time = time.time()

    with torch.set_grad_enabled(training):
        for points, labels in islice(loader, max_batches):
            points = points.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            output = model(points)
            logits, transform = (output, None) if isinstance(output, Tensor) else output
            loss = segmentation_loss(logits, labels, transform, reg_weight)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            predictions = logits.detach().argmax(dim=2)
            total_correct += predictions.eq(labels).sum().item()
            total_points += labels.numel()
            total_loss += loss.detach().item() * labels.numel()

            flat = (predictions * NUM_CLASSES + labels).reshape(-1)
            counts = torch.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES)
            confusion += counts.view(NUM_CLASSES, NUM_CLASSES)

    return {
        "samples": total_points,
        "loss": total_loss / total_points,
        "accuracy": total_correct / total_points,
        "miou": mean_iou(confusion),
        "epoch_time": "{:.2f}s".format(time.time() - start_time),
    }


def log_metrics(label: str, metrics: dict[str, float]) -> None:
    logging.info(
        "%s | samples=%d loss=%.4f accuracy=%.2f%% miou=%.2f%% time=%s",
        label, metrics["samples"], metrics["loss"],
        100 * metrics["accuracy"], 100 * metrics["miou"], metrics["epoch_time"],
    )


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    scene_dir = (args.scene_dir or DEFAULT_SCENE_DIR).resolve()
    split_dir = (args.split_dir or DEFAULT_SPLIT_DIR).resolve()
    for path, name in ((scene_dir, "场景目录"), (split_dir, "划分目录")):
        if not path.is_dir():
            raise FileNotFoundError(name + "不存在：" + str(path))
    return scene_dir, split_dir


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    scene_dir, split_dir = resolve_paths(args)
    train_ids = read_split(split_dir / "scannetv2_train.txt")
    val_ids = read_split(split_dir / "scannetv2_val.txt")

    train_data = ScanNetBlocks(
        scene_dir, train_ids, args.num_points,
        blocks_per_scene=args.blocks_per_scene, block_size=args.block_size, seed=args.seed,
    )
    val_data = ScanNetGrid(scene_dir, val_ids, args.num_points, block_size=args.block_size)
    train_loader = make_loader(train_data, args, device, training=True)
    val_loader = make_loader(val_data, args, device)

    model = build_model(args.model, NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = None
    if args.lr_decay_every > 0:
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_decay_every, gamma=0.7)

    run_dir = args.run_dir or (
        EXPERIMENT_DIR / "runs" / args.model / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(handler)
    logging.info(
        "model=%s device=%s train_scenes=%d val_blocks=%d points=%d block=%.2fm batch=%d epochs=%d",
        args.model, device, len(train_data.scene_ids), len(val_data), args.num_points,
        args.block_size, args.batch_size, args.epochs,
    )
    logging.info("scene_dir=%s", scene_dir)
    logging.info("run_dir=%s", run_dir.resolve())

    best_miou = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, args.reg_weight, args.max_batches, optimizer
        )
        log_metrics("epoch " + str(epoch) + "/" + str(args.epochs) + " train", train_metrics)

        val_metrics = None
        if epoch % args.val_every == 0 or epoch == args.epochs:
            val_metrics = run_epoch(model, val_loader, device, args.reg_weight, args.max_batches)
            log_metrics("epoch " + str(epoch) + "/" + str(args.epochs) + " val", val_metrics)

        if scheduler is not None:
            scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "class_names": CLASS_NAMES,
            "scene_dir": str(scene_dir),
            "split_dir": str(split_dir),
            "num_points": args.num_points,
            "block_size": args.block_size,
            "reg_weight": args.reg_weight,
            "validation_ids": val_ids,
            "validation_metrics": val_metrics,
        }
        save_checkpoint(checkpoints / "last_model.pth", checkpoint)
        if val_metrics is not None and val_metrics["miou"] > best_miou:
            best_miou = val_metrics["miou"]
            save_checkpoint(checkpoints / "best_model.pth", checkpoint)

    logging.info("best_checkpoint=%s", (checkpoints / "best_model.pth").resolve())


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    scene_dir = (args.scene_dir or Path(checkpoint["scene_dir"])).resolve()
    split_dir = (args.split_dir or Path(checkpoint["split_dir"])).resolve()
    if not scene_dir.is_dir():
        scene_dir = DEFAULT_SCENE_DIR.resolve()
        logging.info("使用当前项目的场景目录 %s", scene_dir)
    if not split_dir.is_dir():
        split_dir = DEFAULT_SPLIT_DIR.resolve()
        logging.info("使用当前项目的划分目录 %s", split_dir)
    if CLASS_NAMES != checkpoint["class_names"]:
        raise ValueError("类别顺序与检查点不同")

    if args.mode == "validate":
        scene_ids = checkpoint["validation_ids"]
    else:
        scene_ids = read_split(split_dir / "scannetv2_test.txt")
        missing = [name for name in scene_ids if not (scene_dir / (name + ".npy")).is_file()]
        if missing:
            raise FileNotFoundError(
                "官方测试集只有 " + str(len(missing)) + " 个场景缺少本地文件（ScanNet 测试标注未公开），"
                "请改用 validate 或自行提供带标签的测试场景；例如缺少 " + ", ".join(missing[:3])
            )

    dataset = ScanNetGrid(
        scene_dir, scene_ids, checkpoint["num_points"], block_size=checkpoint["block_size"]
    )
    model = build_model(checkpoint["model_name"], NUM_CLASSES).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader(dataset, args, device)
    metrics = run_epoch(model, loader, device, checkpoint["reg_weight"], args.max_batches)
    logging.info("checkpoint=%s epoch=%d device=%s", args.checkpoint.resolve(), checkpoint["epoch"], device)
    log_metrics(args.mode, metrics)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if args.mode == "train":
        train(args, device)
    else:
        evaluate(args, device)


if __name__ == "__main__":
    main()
