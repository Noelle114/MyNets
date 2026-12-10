"""ModelNet40 分类实验的训练、验证和测试入口。"""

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

from modelnet40_data import ModelNet40, read_lines, split_train_val


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data" / "modelnet40_normal_resampled"


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ModelNet40 分类实验")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", type=Path, help="ModelNet40 数据目录")
    common.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    common.add_argument("--batch-size", type=positive_int, default=16, help="每批点云数，论文用 16")
    common.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数")
    common.add_argument("--max-batches", type=positive_int, help="每个循环的批次数上限，用于快速试跑")

    modes = parser.add_subparsers(dest="mode", required=True)
    train_parser = modes.add_parser("train", parents=[common], help="训练并在每个 epoch 后评估监控集")
    train_parser.add_argument("--model", default="pointnet", help="模型名 pointnet 或提供 get_model 的模块")
    train_parser.add_argument("--epochs", type=positive_int, default=251, help="训练轮数，论文用 251")
    train_parser.add_argument("--num-points", type=positive_int, default=1024)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--weight-decay", type=float, default=0.0, help="Adam 的权重衰减，论文用 0")
    train_parser.add_argument(
        "--lr-decay-every",
        type=positive_int,
        default=0,
        help="每多少轮把学习率乘以 0.7，0 表示不衰减（论文按 200000 步衰减，251 轮内不触发）",
    )
    train_parser.add_argument("--reg-weight", type=float, default=0.001)
    train_parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.0,
        help="从官方训练集划出的验证比例；0 表示按论文口径不留验证集，训练全部样本",
    )
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--run-dir", type=Path, help="本次实验的输出目录")
    for mode, help_text in (("validate", "评估训练时使用的监控集"), ("test", "评估官方测试集")):
        eval_parser = modes.add_parser(mode, parents=[common], help=help_text)
        eval_parser.add_argument("--checkpoint", type=Path, required=True)

    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers 必须大于或等于 0")
    if args.mode == "train":
        if args.batch_size < 2:
            parser.error("训练时 --batch-size 至少为 2，供 BatchNorm 使用")
        if not 0.0 <= args.val_fraction < 1.0:
            parser.error("--val-fraction 必须大于或等于 0 且小于 1")
    return args


def build_model(name: str, num_classes: int) -> nn.Module:
    sys.path.insert(0, str(PROJECT_ROOT))
    if name == "pointnet":
        from pointnet import PointNetClassifier

        return PointNetClassifier(num_classes)

    module = import_module(name)
    return module.get_model(num_classes)


def make_loader(
    dataset: ModelNet40, args: argparse.Namespace, device: torch.device, *, training: bool = False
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


def classification_loss(
    logits: Tensor, labels: Tensor, transform: Tensor | None, reg_weight: float
) -> Tensor:
    loss = nn.functional.cross_entropy(logits, labels)
    if transform is not None:
        identity = torch.eye(transform.size(-1), dtype=transform.dtype, device=transform.device)
        difference = identity - transform @ transform.transpose(-1, -2)
        loss = loss + reg_weight * difference.square().sum(dim=(-2, -1)).mean()
    return loss


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    reg_weight: float,
    max_batches: int | None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    totals = torch.zeros(num_classes, dtype=torch.long, device=device)
    correct = torch.zeros_like(totals)
    start_time = time.time()

    with torch.set_grad_enabled(training):
        for points, labels in islice(loader, max_batches):
            points = points.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            output = model(points)
            logits, transform = (output, None) if isinstance(output, Tensor) else output
            loss = classification_loss(logits, labels, transform, reg_weight)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            matches = logits.detach().argmax(dim=1).eq(labels)
            totals += torch.bincount(labels, minlength=num_classes)
            correct += torch.bincount(labels[matches], minlength=num_classes)
            total_loss += loss.detach().item() * labels.size(0)

    samples = totals.sum().item()
    present = totals > 0
    return {
        "samples": samples,
        "loss": total_loss / samples,
        "accuracy": correct.sum().item() / samples,
        "class_accuracy": (correct[present] / totals[present]).mean().item(),
        "epoch_time": "{:.2f}s".format(time.time() - start_time),
    }


def log_metrics(label: str, metrics: dict[str, float]) -> None:
    logging.info(
        "%s | samples=%d loss=%.4f accuracy=%.2f%% class_accuracy=%.2f%% time=%s",
        label, metrics["samples"], metrics["loss"],
        100 * metrics["accuracy"], 100 * metrics["class_accuracy"], metrics["epoch_time"],
    )


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    data_root = (args.data_root or DEFAULT_DATA).resolve()
    classes = read_lines(data_root / "modelnet40_shape_names.txt")
    official_train = read_lines(data_root / "modelnet40_train.txt")
    official_test = read_lines(data_root / "modelnet40_test.txt")
    if args.val_fraction > 0:
        train_ids, val_ids = split_train_val(official_train, classes, args.val_fraction, args.seed)
        monitor = "holdout"
    else:
        # 论文口径：全部官方训练样本参与训练，用官方测试集做过程监控。
        train_ids, val_ids = official_train, official_test
        monitor = "official-test"
    train_data = ModelNet40(data_root, train_ids, classes, args.num_points, training=True)
    val_data = ModelNet40(data_root, val_ids, classes, args.num_points)
    train_loader = make_loader(train_data, args, device, training=True)
    val_loader = make_loader(val_data, args, device)

    model = build_model(args.model, len(classes)).to(device)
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
        "model=%s device=%s train=%d monitor=%s(%d) points=%d batch=%d epochs=%d lr=%.4g wd=%.4g",
        args.model, device, len(train_data), monitor, len(val_data), args.num_points,
        args.batch_size, args.epochs, args.learning_rate, args.weight_decay,
    )
    logging.info("data_root=%s", data_root)
    logging.info("run_dir=%s", run_dir.resolve())

    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, len(classes), args.reg_weight, args.max_batches, optimizer
        )
        val_metrics = run_epoch(model, val_loader, device, len(classes), args.reg_weight, args.max_batches)
        log_metrics(f"epoch {epoch}/{args.epochs} train", train_metrics)
        log_metrics(f"epoch {epoch}/{args.epochs} {monitor}", val_metrics)
        if scheduler is not None:
            scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "class_names": classes,
            "data_root": str(data_root),
            "num_points": args.num_points,
            "reg_weight": args.reg_weight,
            "monitor": monitor,
            "validation_ids": val_ids,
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
        and data_root.parts[-2:] == DEFAULT_DATA.parts[-2:]
        and DEFAULT_DATA.is_dir()
    ):
        data_root = DEFAULT_DATA.resolve()
        logging.info("使用当前项目的数据目录 %s", data_root)
    classes = read_lines(data_root / "modelnet40_shape_names.txt")
    if classes != checkpoint["class_names"]:
        raise ValueError("数据集的类别顺序与检查点不同")
    sample_ids = (
        checkpoint["validation_ids"]
        if args.mode == "validate"
        else read_lines(data_root / "modelnet40_test.txt")
    )
    dataset = ModelNet40(data_root, sample_ids, classes, checkpoint["num_points"])
    model = build_model(checkpoint["model_name"], len(classes)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    loader = make_loader(dataset, args, device)
    metrics = run_epoch(model, loader, device, len(classes), checkpoint["reg_weight"], args.max_batches)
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
