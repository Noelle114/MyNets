"""ShapeNetPart 分割实验的训练、验证和测试入口。"""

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

from shapenet_part_data import (
    NUM_PARTS,
    SEG_CLASSES,
    ShapeNetPart,
    read_categories,
    read_split,
)


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "shapenetcore_partanno_segmentation_benchmark_v0_normal"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ShapeNetPart 分割实验")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, help="ShapeNetPart 数据目录")
    common.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    common.add_argument("--batch-size", type=positive_int, default=16)
    common.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数")
    common.add_argument("--max-batches", type=positive_int, help="每个循环的批次数上限，用于快速试跑")
    common.add_argument("--amp", action="store_true", help="使用自动混合精度（fp16）加速")

    modes = parser.add_subparsers(dest="mode", required=True)
    train_parser = modes.add_parser("train", parents=[common], help="训练并在每个 epoch 后验证")
    train_parser.add_argument("--model", default="pointnet", help="模型名 pointnet 或提供 get_model 的模块")
    train_parser.add_argument("--epochs", type=positive_int, default=200)
    train_parser.add_argument("--num-points", type=positive_int, default=2048)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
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
    return args


def build_model(name: str, num_classes: int) -> nn.Module:
    sys.path.insert(0, str(PROJECT_ROOT))
    if name == "pointnet":
        from pointnet import PointNetSegmenter

        return PointNetSegmenter(num_classes)

    module = import_module(name)
    return module.get_model(num_classes)


def make_loader(
    dataset: ShapeNetPart, args: argparse.Namespace, device: torch.device, *, training: bool = False
) -> DataLoader:
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        drop_last=training,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )
    if not len(loader):
        raise ValueError("该划分的样本不足，无法组成一批数据")
    return loader


def segmentation_loss(
    logits: Tensor, labels: Tensor, transform: Tensor | None, reg_weight: float
) -> Tensor:
    # 损失一律在 fp32 下计算：混合精度下正交正则项的平方和会溢出成 inf。
    with torch.autocast(device_type=logits.device.type, enabled=False):
        logits = logits.float()
        loss = nn.functional.cross_entropy(logits.transpose(1, 2), labels)
        if transform is not None:
            transform = transform.float()
            identity = torch.eye(transform.size(-1), dtype=transform.dtype, device=transform.device)
            difference = identity - transform @ transform.transpose(-1, -2)
            loss = loss + reg_weight * difference.square().sum(dim=(-2, -1)).mean()
    return loss


def make_scaler(enabled: bool) -> torch.amp.GradScaler:
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # 兼容旧版 PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def mean_iou(confusions: Tensor, categories: list[str]) -> float:
    """按类别求各部件 IoU 的平均，再对类别取平均。"""
    scores = []
    for index, name in enumerate(categories):
        matrix = confusions[index]
        parts = []
        for part in SEG_CLASSES[name]:
            true_positive = matrix[part, part].item()
            false_positive = matrix[part].sum().item() - true_positive
            false_negative = matrix[:, part].sum().item() - true_positive
            if true_positive + false_negative > 0:
                parts.append(true_positive / (true_positive + false_positive + false_negative))
        if parts:
            scores.append(sum(parts) / len(parts))
    return sum(scores) / len(scores) if scores else 0.0


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    categories: list[str],
    reg_weight: float,
    max_batches: int | None,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_points = 0
    total_correct = 0
    confusions = torch.zeros(
        (len(categories), NUM_PARTS, NUM_PARTS), dtype=torch.long, device=device
    )
    start_time = time.time()

    mixed_precision = amp and device.type == "cuda"
    with torch.set_grad_enabled(training), torch.autocast(
        device_type=device.type, dtype=torch.float16, enabled=mixed_precision
    ):
        for points, labels, category in islice(loader, max_batches):
            points = points.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            category = category.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            output = model(points)
            logits, transform = (output, None) if isinstance(output, Tensor) else output
            loss = segmentation_loss(logits, labels, transform, reg_weight)

            if optimizer is not None:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            predictions = logits.detach().argmax(dim=2)
            total_correct += predictions.eq(labels).sum().item()
            total_points += labels.numel()
            total_loss += loss.detach().item() * labels.numel()

            # 每个类别单独累计混淆矩阵，便于按类别统计部件 IoU。
            for value in category.unique():
                selected = category == value
                flat = (predictions[selected] * NUM_PARTS + labels[selected]).reshape(-1)
                counts = torch.bincount(flat, minlength=NUM_PARTS * NUM_PARTS)
                confusions[value] += counts.view(NUM_PARTS, NUM_PARTS)

    return {
        "samples": total_points,
        "loss": total_loss / total_points,
        "accuracy": total_correct / total_points,
        "miou": mean_iou(confusions, categories),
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


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    data_root = (args.data_root or DEFAULT_DATA).resolve()
    categories, synsets = read_categories(data_root)
    splits = data_root / "train_test_split"
    train_samples = read_split(splits / "shuffled_train_file_list.json")
    val_samples = read_split(splits / "shuffled_val_file_list.json")
    train_data = ShapeNetPart(
        data_root, train_samples, categories, synsets, args.num_points, training=True
    )
    val_data = ShapeNetPart(data_root, val_samples, categories, synsets, args.num_points)
    train_loader = make_loader(train_data, args, device, training=True)
    val_loader = make_loader(val_data, args, device)

    model = build_model(args.model, NUM_PARTS).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.7)
    scaler = make_scaler(args.amp and device.type == "cuda")

    run_dir = args.run_dir or (
        EXPERIMENT_DIR / "runs" / args.model / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    checkpoints = run_dir / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=False)
    handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logging.getLogger().addHandler(handler)
    logging.info(
        "model=%s device=%s train=%d val=%d points=%d amp=%s",
        args.model, device, len(train_data), len(val_data), args.num_points, args.amp,
    )
    logging.info("data_root=%s", data_root)
    logging.info("run_dir=%s", run_dir.resolve())

    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, categories, args.reg_weight, args.max_batches,
            optimizer, amp=args.amp, scaler=scaler,
        )
        val_metrics = run_epoch(
            model, val_loader, device, categories, args.reg_weight, args.max_batches, amp=args.amp
        )
        log_metrics(f"epoch {epoch}/{args.epochs} train", train_metrics)
        log_metrics(f"epoch {epoch}/{args.epochs} val", val_metrics)
        scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "categories": categories,
            "synsets": synsets,
            "data_root": str(data_root),
            "num_points": args.num_points,
            "reg_weight": args.reg_weight,
            "validation_samples": val_samples,
            "validation_metrics": val_metrics,
        }
        save_checkpoint(checkpoints / "last_model.pth", checkpoint)
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            save_checkpoint(checkpoints / "best_model.pth", checkpoint)

    logging.info("best_checkpoint=%s", (checkpoints / "best_model.pth").resolve())


def evaluate(args: argparse.Namespace, device: torch.device) -> None:
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data_root = (args.data_root or Path(checkpoint["data_root"])).resolve()
    if (
        args.data_root is None
        and not data_root.is_dir()
        and data_root.parts[-3:] == DEFAULT_DATA.parts[-3:]
        and DEFAULT_DATA.is_dir()
    ):
        data_root = DEFAULT_DATA.resolve()
        logging.info("使用当前项目的数据目录 %s", data_root)
    categories, synsets = read_categories(data_root)
    if categories != checkpoint["categories"]:
        raise ValueError("数据集的类别顺序与检查点不同")

    if args.mode == "validate":
        samples = [tuple(sample) for sample in checkpoint["validation_samples"]]
    else:
        samples = read_split(data_root / "train_test_split" / "shuffled_test_file_list.json")

    dataset = ShapeNetPart(data_root, samples, categories, synsets, checkpoint["num_points"])
    model = build_model(checkpoint["model_name"], NUM_PARTS).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader(dataset, args, device)
    metrics = run_epoch(
        model, loader, device, categories, checkpoint["reg_weight"], args.max_batches, amp=args.amp
    )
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
