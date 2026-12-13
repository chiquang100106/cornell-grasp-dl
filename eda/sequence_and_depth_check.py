"""Kiểm tra trực quan:
1. Ghép 10 ảnh liên tiếp đầu tiên (pcd0100r.png -> pcd0109r.png) thành lưới 2x5
   và lưu tại eda_outputs/sequence_check.png.
2. Đọc file pcd0100.txt để tái tạo ảnh độ sâu (Depth map) chưa qua xử lý (raw,
   không inpaint lỗ khuyết) và lưu tại eda_outputs/depth_raw.png.
"""

from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_01_DIR = ROOT_DIR / "data" / "01"
OUTPUT_DIR = ROOT_DIR / "eda_outputs"

IMG_HEIGHT = 480
IMG_WIDTH = 640


def create_sequence_grid() -> Path:
    """Ghép 10 ảnh pcd0100r.png -> pcd0109r.png thành lưới 2x5."""
    fig, axes = plt.subplots(2, 5, figsize=(18, 7.6), dpi=150)
    fig.suptitle(
        "Kiểm tra chuỗi 10 ảnh liên tiếp đầu tiên (pcd0100r.png → pcd0109r.png)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for idx, ax in enumerate(axes.flat):
        filename = f"pcd{100 + idx:04d}r.png"
        img_path = DATA_01_DIR / filename
        if not img_path.exists():
            raise FileNotFoundError(f"Không tìm thấy file ảnh: {img_path}")

        img_bgr = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb)
        ax.set_title(filename, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = OUTPUT_DIR / "sequence_check.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def load_raw_depth_from_pcd(pcd_path: Path) -> tuple[np.ndarray, int]:
    """Đọc file PCD ASCII (FIELDS x y z rgb index) và tái tạo ảnh depth 480x640 chưa xử lý.

    Trong Cornell Grasping Dataset, tọa độ (x, y, z) tính theo mm và khoảng cách
    độ sâu tương ứng với ||(x, y, z)|| / 1000.0 (đơn vị mét). Các pixel không có
    trong file PCD được giữ là NaN (chưa nội suy / inpaint).
    """
    skip_rows = 0
    with pcd_path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, start=1):
            if line.strip().startswith("DATA"):
                skip_rows = line_no
                break

    data = np.loadtxt(str(pcd_path), skiprows=skip_rows, dtype=np.float64)
    xyz = data[:, :3]
    indices = data[:, 4].astype(np.int64)

    valid_idx = (indices >= 0) & (indices < IMG_HEIGHT * IMG_WIDTH)
    xyz = xyz[valid_idx]
    indices = indices[valid_idx]

    rows = indices // IMG_WIDTH
    cols = indices % IMG_WIDTH

    depth_raw = np.full((IMG_HEIGHT, IMG_WIDTH), np.nan, dtype=np.float32)
    depth_raw[rows, cols] = (np.linalg.norm(xyz, axis=1) / 1000.0).astype(np.float32)
    return depth_raw, len(indices)


def save_raw_depth_visualization(pcd_path: Path) -> Path:
    """Lưu ảnh depth map chưa qua xử lý ra eda_outputs/depth_raw.png."""
    depth_raw, valid_points = load_raw_depth_from_pcd(pcd_path)
    total_pixels = IMG_HEIGHT * IMG_WIDTH
    missing_pixels = int(np.isnan(depth_raw).sum())
    missing_pct = 100.0 * missing_pixels / total_pixels

    valid_vals = depth_raw[~np.isnan(depth_raw)]
    vmin, vmax = float(np.percentile(valid_vals, 1)), float(np.percentile(valid_vals, 99))

    cmap = plt.get_cmap("turbo").copy()
    cmap.set_bad(color="black")  # Pixel bị khuyết (NaN) hiển thị màu đen

    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=150)
    im = ax.imshow(depth_raw, cmap=cmap, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Độ sâu (mét)", fontsize=10)

    ax.set_title(
        f"Raw Depth Map tái tạo từ {pcd_path.name} (chưa xử lý)\n"
        f"Điểm hợp lệ: {valid_points:,}/{total_pixels:,} | "
        f"Pixel thiếu (đen): {missing_pixels:,} ({missing_pct:.2f}%)",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("X (pixel)")
    ax.set_ylabel("Y (pixel)")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "depth_raw.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    print(f"Thông số Raw Depth ({pcd_path.name}):")
    print(f"  - Kích thước ảnh        : {IMG_WIDTH} x {IMG_HEIGHT} ({total_pixels:,} pixels)")
    print(f"  - Số điểm hợp lệ        : {valid_points:,} ({100.0 - missing_pct:.2f}%)")
    print(f"  - Số pixel thiếu (NaN)  : {missing_pixels:,} ({missing_pct:.2f}%)")
    print(f"  - Giá trị depth (mét)   : min={valid_vals.min():.3f}, max={valid_vals.max():.3f}, "
          f"mean={valid_vals.mean():.3f}")
    return out_path


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    seq_path = create_sequence_grid()
    print(f"Đã lưu lưới 10 ảnh liên tiếp tại: {seq_path}")

    pcd_path = DATA_01_DIR / "pcd0100.txt"
    depth_path = save_raw_depth_visualization(pcd_path)
    print(f"Đã lưu ảnh độ sâu chưa xử lý tại: {depth_path}")


if __name__ == "__main__":
    main()
