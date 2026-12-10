"""SHREC15 非刚性形状分类实验的训练、验证和测试入口。"""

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

from shrec15_data import Shrec15, read_classes, split_train_val


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
DEFAULT_MESH_DIR = PROJECT_ROOT / "data" / "shrec15" / "SHREC15NonRigidTestDB"
DEFAULT_LABEL_FILE = (
    PROJECT_ROOT / "data" / "shrec15" / "meta" / "SHREC15_Non-rigid_ToolKit" / "test.cla"
)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("需要正整数")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SHREC15 非刚性形状分类实验")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--mesh-dir", type=Path, help="SHREC15 网格目录（.off）")
    common.add_argument("--label-file", type=Path, help="PSB 格式分类文件 test.cla")
    common.add_argument("--device", default="auto", help="auto、cpu、cuda 或 cuda:0")
    common.add_argument("--batch-size", type=positive_int, default=16)
    common.add_argument("--workers", type=int, default=0, help="DataLoader 工作进程数")
    common.add_argument("--max-batches", type=positive_int, help="每个循环的批次数上限，用于快速试跑")

    modes = parser.add_subparsers(dest="mode", required=True)
    train_parser = modes.add_parser("train", parents=[common], help="训练并在每个 epoch 后验证")
    train_parser.add_argument("--model", default="pointnet", help="模型名 pointnet 或提供 get_model 的模块")
    train_parser.add_argument("--epochs", type=positive_int, default=100)
    train_parser.add_argument("--num-points", type=positive_int, default=1024)
    train_parser.add_argument("--learning-rate", type=float, default=0.001)
    train_parser.add_argument("--weight-decay", type=float, default=0.0)
    train_parser.add_argument(
        "--lr-decay-every", type=positive_int, default=20, help="每多少轮把学习率乘以 0.7，0 表示不衰减"
    )
    train_parser.add_argument("--reg-weight", type=float, default=0.001)
    train_parser.add_argument("--val-fraction", type=float, default=0.2, help="按类别划出的验证比例")
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--run-dir", type=Path, help="本次实验的输出目录")
    for mode, help_text in (("validate", "评估留出的验证集"), ("test", "评估留出的验证集（本数据集无官方测试划分）")):
        eval_parser = modes.add_parser(mode, parents=[common], help=help_text)
        eval_parser.add_argument("--checkpoint", type=Path, required=True)

    args = parser.parse_args()
    if args.workers < 0:
        parser.error("--workers 必须大于或等于 0")
    if args.mode == "train":
        if args.batch_size < 2:
            parser.error("训练时 --batch-size 至少为 2，供 BatchNorm 使用")
        if not 0.0 < args.val_fraction < 1.0:
            parser.error("--val-fraction 必须在 0 和 1 之间")
    return args


def build_model(name: str, num_classes: int) -> nn.Module:
    sys.path.insert(0, str(PROJECT_ROOT))
    if name == "pointnet":
        from pointnet import PointNetClassifier

        return PointNetClassifier(num_classes)

    module = import_module(name)
    return module.get_model(num_classes)


def make_loader(
    dataset: Shrec15, args: argparse.Namespace, device: torch.device, *, training: bool = False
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


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    mesh_dir = (args.mesh_dir or DEFAULT_MESH_DIR).resolve()
    label_file = (args.label_file or DEFAULT_LABEL_FILE).resolve()
    for path, name in ((mesh_dir, "网格目录"), (label_file, "分类文件")):
        if not path.exists():
            raise FileNotFoundError(name + "不存在：" + str(path))
    return mesh_dir, label_file


def train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    mesh_dir, label_file = resolve_paths(args)
    classes, labels = read_classes(label_file)
    sample_ids = sorted(labels)
    train_ids, val_ids = split_train_val(sample_ids, labels, len(classes), args.val_fraction, args.seed)

    train_data = Shrec15(mesh_dir, train_ids, labels, args.num_points, training=True, seed=args.seed)
    val_data = Shrec15(mesh_dir, val_ids, labels, args.num_points, seed=args.seed)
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
        "model=%s device=%s train=%d val=%d classes=%d points=%d batch=%d epochs=%d",
        args.model, device, len(train_data), len(val_data), len(classes), args.num_points,
        args.batch_size, args.epochs,
    )
    logging.info("mesh_dir=%s", mesh_dir)
    logging.info("run_dir=%s", run_dir.resolve())

    best_accuracy = -1.0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, device, len(classes), args.reg_weight, args.max_batches, optimizer
        )
        val_metrics = run_epoch(model, val_loader, device, len(classes), args.reg_weight, args.max_batches)
        log_metrics("epoch " + str(epoch) + "/" + str(args.epochs) + " train", train_metrics)
        log_metrics("epoch " + str(epoch) + "/" + str(args.epochs) + " val", val_metrics)
        if scheduler is not None:
            scheduler.step()

        checkpoint = {
            "epoch": epoch,
            "model_name": args.model,
            "model_state_dict": model.state_dict(),
            "class_names": classes,
            "mesh_dir": str(mesh_dir),
            "label_file": str(label_file),
            "num_points": args.num_points,
            "reg_weight": args.reg_weight,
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
    mesh_dir = (args.mesh_dir or Path(checkpoint["mesh_dir"])).resolve()
    label_file = (args.label_file or Path(checkpoint["label_file"])).resolve()
    if not mesh_dir.is_dir():
        mesh_dir = DEFAULT_MESH_DIR.resolve()
        logging.info("使用当前项目的网格目录 %s", mesh_dir)
    if not label_file.is_file():
        label_file = DEFAULT_LABEL_FILE.resolve()
        logging.info("使用当前项目的分类文件 %s", label_file)
    classes, labels = read_classes(label_file)
    if classes != checkpoint["class_names"]:
        raise ValueError("类别顺序与检查点不同")

    if args.mode == "test":
        logging.info("SHREC15 没有官方测试划分，test 与 validate 一样评估训练时留出的样本")

    dataset = Shrec15(
        mesh_dir, checkpoint["validation_ids"], labels, checkpoint["num_points"], seed=42
    )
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
