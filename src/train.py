"""Script huấn luyện GG-CNN và GR-ConvNet trên Cornell Grasping Dataset.

Chia tập mặc định theo Object-wise Split:
- Train: 01/–07/ (700 ảnh)
- Test : 08/–10/ (185 ảnh)
Bật check_boundary=True để kiểm tra ranh giới giữa 07/ và 08/.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import CornellGraspDataset  # noqa: E402
from src.metrics import evaluate_grasp_prediction, post_process_output  # noqa: E402
from src.models import (  # noqa: E402
    GGCNN,
    GRConvNet,
    compute_loss,
    count_trainable_parameters,
)

TRAIN_FOLDERS: tuple[str, ...] = ("01", "02", "03", "04", "05", "06", "07")
TEST_FOLDERS: tuple[str, ...] = ("08", "09", "10")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(model_name: str) -> torch.nn.Module:
    name = model_name.lower()
    if name == "ggcnn":
        return GGCNN(input_channels=3)
    if name == "grconvnet":
        return GRConvNet(input_channels=3)
    raise ValueError(f"Mô hình không được hỗ trợ: {model_name}. Chọn 'ggcnn' hoặc 'grconvnet'.")


def eval_collate_fn(batch):
    """Collate tùy chỉnh cho tập đánh giá khi mỗi ảnh có số lượng khung cpos khác nhau."""
    rgbs = torch.stack([item[0] for item in batch], dim=0)
    qs = torch.stack([item[1][0] for item in batch], dim=0)
    coss = torch.stack([item[1][1] for item in batch], dim=0)
    sins = torch.stack([item[1][2] for item in batch], dim=0)
    ws = torch.stack([item[1][3] for item in batch], dim=0)
    metas = [item[2] for item in batch]
    return rgbs, (qs, coss, sins, ws), metas


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> dict[str, float]:
    model.train()
    running = {"total": 0.0, "q": 0.0, "cos": 0.0, "sin": 0.0, "width": 0.0}
    n_batches = 0

    for rgbs, targets in loader:
        rgbs = rgbs.to(device, non_blocking=True)
        targets = tuple(t.to(device, non_blocking=True) for t in targets)

        optimizer.zero_grad(set_to_none=True)
        preds = model(rgbs)
        loss, loss_dict = compute_loss(preds, targets)
        loss.backward()
        optimizer.step()

        for k in running:
            running[k] += loss_dict[k]
        n_batches += 1

    return {k: v / max(1, n_batches) for k, v in running.items()}


@torch.no_grad()
def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    n_batches = 0
    correct = 0
    total_samples = 0
    ious: list[float] = []
    ang_errs: list[float] = []

    for rgbs, targets, metas in loader:
        rgbs = rgbs.to(device, non_blocking=True)
        targets = tuple(t.to(device, non_blocking=True) for t in targets)

        preds = model(rgbs)
        _, loss_dict = compute_loss(preds, targets)
        total_loss += loss_dict["total"]
        n_batches += 1

        q_pred, cos_pred, sin_pred, w_pred = [p.detach().cpu().numpy() for p in preds]
        batch_size = rgbs.shape[0]
        for i in range(batch_size):
            pred_info = post_process_output(
                q_pred[i, 0], cos_pred[i, 0], sin_pred[i, 0], w_pred[i, 0], sigma=2.0
            )
            ok, iou, ang_err = evaluate_grasp_prediction(pred_info["box"], metas[i]["boxes"])
            if ok:
                correct += 1
            total_samples += 1
            ious.append(iou)
            ang_errs.append(ang_err)

    return {
        "loss": total_loss / max(1, n_batches),
        "acc": 100.0 * correct / max(1, total_samples),
        "correct": correct,
        "total": total_samples,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "mean_angle_err": float(np.mean(ang_errs)) if ang_errs else 90.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện GG-CNN hoặc GR-ConvNet trên Cornell Grasping Dataset."
    )
    parser.add_argument(
        "--model", type=str, required=True, choices=["ggcnn", "grconvnet"], help="Tên mô hình"
    )
    parser.add_argument("--data_dir", type=str, default="data", help="Thư mục dữ liệu Cornell")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Thư mục lưu checkpoint & log")
    parser.add_argument("--epochs", type=int, default=50, help="Số epoch huấn luyện")
    parser.add_argument("--batch_size", type=int, default=16, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate ban đầu cho Adam")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay cho Adam")
    parser.add_argument("--num_workers", type=int, default=0, help="Số worker cho DataLoader")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--resume", type=str, default=None, help="Đường dẫn last_checkpoint.pth để huấn luyện tiếp"
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Giới hạn số mẫu train và test (dùng để chạy test nhanh)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = CornellGraspDataset(
        data_dir=args.data_dir,
        split="train",
        split_mode="object",
        train_folders=TRAIN_FOLDERS,
        test_folders=TEST_FOLDERS,
        augment=True,
        check_boundary=True,
        return_meta=False,
    )
    test_ds = CornellGraspDataset(
        data_dir=args.data_dir,
        split="test",
        split_mode="object",
        train_folders=TRAIN_FOLDERS,
        test_folders=TEST_FOLDERS,
        augment=False,
        check_boundary=False,
        return_meta=True,
    )

    if args.max_samples is not None:
        train_ds.samples = train_ds.samples[: args.max_samples]
        test_ds.samples = test_ds.samples[: args.max_samples]

    print("=" * 72)
    print(f"HUẤN LUYỆN MÔ HÌNH: {args.model.upper()} | Thiết bị: {device}")
    print("=" * 72)
    print(f"Object-wise Split : Train {TRAIN_FOLDERS} ({len(train_ds)} ảnh) | Test {TEST_FOLDERS} ({len(test_ds)} ảnh)")
    if train_ds.boundary_info:
        b = train_ds.boundary_info
        print(
            f"Kiểm tra biên 07/–08/: cặp {b['boundary_pair']} | "
            f"HSV corr = {b['center_hsv_corr']:.4f}"
        )

    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        collate_fn=eval_collate_fn,
    )

    model = build_model(args.model).to(device)
    n_params = count_trainable_parameters(model)
    print(f"Số tham số huấn luyện : {n_params:,} ({n_params / 1e6:.4f}M)")

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )

    start_epoch = 1
    best_acc = -1.0
    best_loss = float("inf")

    if args.resume:
        ckpt_path = Path(args.resume)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Không tìm thấy checkpoint resume: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_acc = float(ckpt.get("best_acc", -1.0))
        best_loss = float(ckpt.get("best_loss", float("inf")))
        print(f"Đã khôi phục từ {ckpt_path} (tiếp tục từ epoch {start_epoch}, best_acc={best_acc:.2f}%)")

    history_path = output_dir / "history.csv"
    fieldnames = [
        "epoch",
        "lr",
        "train_loss",
        "train_loss_q",
        "train_loss_cos",
        "train_loss_sin",
        "train_loss_width",
        "test_loss",
        "test_acc",
        "test_mean_iou",
        "test_mean_angle_err",
        "epoch_time_sec",
    ]
    write_header = not (args.resume and history_path.exists())
    if write_header:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    best_model_path = output_dir / "best_model.pth"
    last_ckpt_path = output_dir / "last_checkpoint.pth"

    print(f"Lưu đầu ra tại    : {output_dir.resolve()}")
    print("-" * 72)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_metrics = train_one_epoch(model, train_loader, optimizer, device)
        test_metrics = evaluate_epoch(model, test_loader, device)
        scheduler.step()

        elapsed = time.perf_counter() - t0
        is_best = (test_metrics["acc"] > best_acc) or (
            test_metrics["acc"] == best_acc and test_metrics["loss"] < best_loss
        )
        if is_best:
            best_acc = test_metrics["acc"]
            best_loss = test_metrics["loss"]

        ckpt_payload = {
            "model_name": args.model,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_acc": best_acc,
            "best_loss": best_loss,
            "test_acc": test_metrics["acc"],
            "test_loss": test_metrics["loss"],
            "args": vars(args),
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if is_best:
            torch.save(ckpt_payload, best_model_path)

        row = {
            "epoch": epoch,
            "lr": f"{current_lr:.6e}",
            "train_loss": f"{train_metrics['total']:.6f}",
            "train_loss_q": f"{train_metrics['q']:.6f}",
            "train_loss_cos": f"{train_metrics['cos']:.6f}",
            "train_loss_sin": f"{train_metrics['sin']:.6f}",
            "train_loss_width": f"{train_metrics['width']:.6f}",
            "test_loss": f"{test_metrics['loss']:.6f}",
            "test_acc": f"{test_metrics['acc']:.4f}",
            "test_mean_iou": f"{test_metrics['mean_iou']:.4f}",
            "test_mean_angle_err": f"{test_metrics['mean_angle_err']:.2f}",
            "epoch_time_sec": f"{elapsed:.2f}",
        }
        with history_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)

        mark = " *BEST*" if is_best else ""
        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"lr={current_lr:.2e} | "
            f"train_loss={train_metrics['total']:.4f} | "
            f"test_loss={test_metrics['loss']:.4f} | "
            f"test_acc={test_metrics['acc']:6.2f}% ({test_metrics['correct']}/{test_metrics['total']}) | "
            f"IoU={test_metrics['mean_iou']:.3f} | {elapsed:.1f}s{mark}"
        )

    print("=" * 72)
    print(f"Hoàn tất huấn luyện {args.model.upper()}! Best Test Acc: {best_acc:.2f}%")
    print(f"  - Best model      : {best_model_path}")
    print(f"  - Last checkpoint : {last_ckpt_path}")
    print(f"  - Lịch sử log     : {history_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
