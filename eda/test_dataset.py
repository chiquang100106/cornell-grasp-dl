"""Script kiểm thử nhanh src/dataset.py và xuất ảnh trực quan 2 mẫu
(1 mẫu Test không augment, 1 mẫu Train có augment) vào eda_outputs/test_dataset_sample.png.
"""

from pathlib import Path
import random
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.dataset import CornellGraspDataset  # noqa: E402

DATA_DIR = ROOT_DIR / "data"
OUTPUT_PATH = ROOT_DIR / "eda_outputs" / "test_dataset_sample.png"


def plot_sample_row(axes_row, rgb_tensor, targets, meta, row_label: str) -> None:
    """Vẽ 1 hàng gồm 5 cột: RGB + cpos boxes, Q, cos(2*theta), sin(2*theta), W."""
    img = rgb_tensor.permute(1, 2, 0).numpy()
    q_map, cos_map, sin_map, w_map = [t.squeeze(0).numpy() for t in targets]
    boxes = meta["boxes"]
    aug = meta["aug_params"]

    # Cột 0: Ảnh RGB + khung cpos vẽ đè
    ax = axes_row[0]
    ax.imshow(img)
    for box in boxes:
        # Cạnh 1-2 và 3-4: độ mở (xanh lá); Cạnh 2-3 và 4-1: má kẹp (xanh dương)
        ax.plot([box[0, 0], box[1, 0]], [box[0, 1], box[1, 1]], color="#00ff44", linewidth=1.6)
        ax.plot([box[2, 0], box[3, 0]], [box[2, 1], box[3, 1]], color="#00ff44", linewidth=1.6)
        ax.plot([box[1, 0], box[2, 0]], [box[1, 1], box[2, 1]], color="#00bfff", linewidth=1.6)
        ax.plot([box[3, 0], box[0, 0]], [box[3, 1], box[0, 1]], color="#00bfff", linewidth=1.6)
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_title(
        f"{row_label}\n{meta['sample_id']} ({len(boxes)} cpos)\n"
        f"rot={aug['angle_deg']:.1f}°, zoom={aug['zoom']:.2f}, "
        f"shift=({aug['shift_xy'][0]:+.0f},{aug['shift_xy'][1]:+.0f})",
        fontsize=9.5,
        fontweight="bold",
    )
    ax.axis("off")

    # Cột 1: Q map [0, 1]
    ax = axes_row[1]
    im_q = ax.imshow(q_map, cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_title("Q (Grasp Quality)\n[0, 1]", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_q, ax=ax, fraction=0.046, pad=0.03)

    # Cột 2: cos(2*theta) [-1, 1]
    ax = axes_row[2]
    im_c = ax.imshow(cos_map, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_title("cos(2θ)\n[-1, 1]", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_c, ax=ax, fraction=0.046, pad=0.03)

    # Cột 3: sin(2*theta) [-1, 1]
    ax = axes_row[3]
    im_s = ax.imshow(sin_map, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_title("sin(2θ)\n[-1, 1]", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_s, ax=ax, fraction=0.046, pad=0.03)

    # Cột 4: W map (width / 150.0) [0, 1]
    ax = axes_row[4]
    im_w = ax.imshow(w_map, cmap="magma", vmin=0.0, vmax=1.0)
    ax.set_title("W (width / 150.0)\n[0, 1]", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_w, ax=ax, fraction=0.046, pad=0.03)


def main() -> None:
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    train_ds = CornellGraspDataset(
        data_dir=DATA_DIR,
        split="train",
        split_mode="object",
        augment=True,
        check_boundary=True,
        return_meta=True,
    )
    test_ds = CornellGraspDataset(
        data_dir=DATA_DIR,
        split="test",
        split_mode="object",
        augment=False,
        return_meta=True,
    )

    print("=" * 64)
    print("KIỂM THỬ CornellGraspDataset (Object-wise Split)")
    print("=" * 64)
    print(f"Số mẫu Train (01/–08/) : {len(train_ds)}")
    print(f"Số mẫu Test  (09/–10/) : {len(test_ds)}")
    print(f"Tổng số mẫu            : {len(train_ds) + len(test_ds)} (kỳ vọng: 885)")

    if train_ds.boundary_info:
        b = train_ds.boundary_info
        print("\nKiểm tra ranh giới giữa 08/ và 09/:")
        print(f"  - Ảnh cuối 08/       : {b['train_tail']}")
        print(f"  - Ảnh đầu 09/        : {b['test_head']}")
        print(f"  - Cặp ranh giới      : {b['boundary_pair']}")
        print(f"  - Tương đồng HSV tâm : {b['center_hsv_corr']:.4f}")

    # Kiểm tra riêng mẫu pcd0165 (có cụm 4 dòng NaN)
    idx_165 = next(i for i, s in enumerate(train_ds.samples) if s["sample_id"] == "01/pcd0165")
    rgb_165, targets_165, meta_165 = train_ds[idx_165]
    has_nan = any(torch.isnan(t).any().item() for t in (rgb_165, *targets_165))
    print(f"\nKiểm tra mẫu lỗi NaN (01/pcd0165):")
    print(f"  - Số khung cpos hợp lệ giữ lại : {len(meta_165['boxes'])}")
    print(f"  - Tensor có chứa NaN không     : {has_nan}")
    assert not has_nan, "Phát hiện NaN trong tensor đầu ra của pcd0165!"

    # Lấy 1 mẫu Test (không augment) và 1 mẫu Train (có augment) để trực quan hóa
    test_idx = 15
    train_idx = 42
    test_rgb, test_targets, test_meta = test_ds[test_idx]
    train_rgb, train_targets, train_meta = train_ds[train_idx]

    print(f"\nKiểm tra shape & dải giá trị:")
    print(f"  - Test RGB  : {tuple(test_rgb.shape)}, min={test_rgb.min():.3f}, max={test_rgb.max():.3f}")
    print(f"  - Test Q    : {tuple(test_targets[0].shape)}, min={test_targets[0].min():.3f}, max={test_targets[0].max():.3f}")
    print(f"  - Test cos  : {tuple(test_targets[1].shape)}, min={test_targets[1].min():.3f}, max={test_targets[1].max():.3f}")
    print(f"  - Test sin  : {tuple(test_targets[2].shape)}, min={test_targets[2].min():.3f}, max={test_targets[2].max():.3f}")
    print(f"  - Test W    : {tuple(test_targets[3].shape)}, min={test_targets[3].min():.3f}, max={test_targets[3].max():.3f}")

    fig, axes = plt.subplots(2, 5, figsize=(20, 8.8), dpi=150)
    fig.suptitle(
        "Kiểm thử CornellGraspDataset: Ảnh RGB + Khung cpos & 4 Bản đồ nhãn (300×300)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    plot_sample_row(axes[0], test_rgb, test_targets, test_meta, "TEST (Không Augment)")
    plot_sample_row(axes[1], train_rgb, train_targets, train_meta, "TRAIN (Có Augment)")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150)
    plt.close(fig)
    print(f"\nĐã lưu ảnh kiểm thử tại: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
