"""Tính toán thống kê EDA trên toàn bộ khung gắp cpos hợp lệ (bỏ qua box chứa NaN)
và lưu 4 biểu đồ tổng hợp vào eda_outputs/stats.png.
"""

import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_PATH = ROOT_DIR / "eda_outputs" / "stats.png"


def load_valid_cpos_boxes(label_path: Path) -> tuple[list[np.ndarray], int]:
    """Đọc file *cpos.txt, trả về (danh sách box hợp lệ shape (4, 2), số box bị bỏ qua do NaN/lỗi)."""
    points: list[tuple[float, float]] = []
    with label_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            parts = stripped.split()
            if len(parts) != 2:
                points.append((math.nan, math.nan))
                continue
            try:
                x, y = float(parts[0]), float(parts[1])
            except ValueError:
                x, y = math.nan, math.nan
            points.append((x, y))

    boxes = []
    skipped = 0
    for i in range(0, len(points) - (len(points) % 4), 4):
        quad = points[i : i + 4]
        if any(math.isnan(x) or math.isnan(y) for x, y in quad):
            skipped += 1
            continue
        boxes.append(np.array(quad, dtype=np.float64))
    return boxes, skipped


def box_to_params(box: np.ndarray) -> tuple[float, float, float, float, float]:
    """Chuyển 4 đỉnh (p1, p2, p3, p4) sang (cx, cy, width, height, angle_deg).

    Quy ước Cornell Grasping Dataset:
    - Cạnh 1-2 và 3-4: độ mở ngàm kẹp (width)
    - Cạnh 2-3 và 4-1: bề rộng má kẹp (height)
    - Góc xoay theta: hướng cạnh 1-2 theo atan2(y2-y1, x2-x1), chuẩn hóa về [-90, 90] độ.
    """
    cx, cy = box.mean(axis=0)

    w1 = float(np.linalg.norm(box[1] - box[0]))
    w2 = float(np.linalg.norm(box[2] - box[3]))
    width = 0.5 * (w1 + w2)

    h1 = float(np.linalg.norm(box[2] - box[1]))
    h2 = float(np.linalg.norm(box[0] - box[3]))
    height = 0.5 * (h1 + h2)

    dx = box[1, 0] - box[0, 0]
    dy = box[1, 1] - box[0, 1]
    angle_deg = math.degrees(math.atan2(dy, dx))
    # Đối xứng 180 độ -> đưa về [-90, 90]
    if angle_deg >= 90.0:
        angle_deg -= 180.0
    elif angle_deg < -90.0:
        angle_deg += 180.0

    return cx, cy, width, height, angle_deg


def main() -> None:
    cpos_files = sorted(DATA_DIR.rglob("*cpos.txt"))
    if not cpos_files:
        print(f"[LỖI] Không tìm thấy file *cpos.txt nào trong {DATA_DIR}")
        sys.exit(1)

    centers_x = []
    centers_y = []
    widths = []
    heights = []
    angles = []
    boxes_per_image = []
    total_skipped = 0

    for cpos_path in cpos_files:
        boxes, skipped = load_valid_cpos_boxes(cpos_path)
        total_skipped += skipped
        boxes_per_image.append(len(boxes))
        for box in boxes:
            cx, cy, w, h, theta = box_to_params(box)
            centers_x.append(cx)
            centers_y.append(cy)
            widths.append(w)
            heights.append(h)
            angles.append(theta)

    centers_x = np.array(centers_x)
    centers_y = np.array(centers_y)
    widths = np.array(widths)
    heights = np.array(heights)
    angles = np.array(angles)
    boxes_per_image = np.array(boxes_per_image)

    # In tóm tắt số liệu ra terminal
    print("=" * 64)
    print("THỐNG KÊ TOÀN BỘ KHUNG GẮP CPOS HỢP LỆ")
    print("=" * 64)
    print(f"Tổng số ảnh có cpos.txt      : {len(cpos_files)}")
    print(f"Tổng khung cpos hợp lệ       : {len(widths)} (đã bỏ qua {total_skipped} box chứa NaN)")
    print(f"Tâm X (px)                   : mean={centers_x.mean():.1f}, std={centers_x.std():.1f}, "
          f"min={centers_x.min():.1f}, max={centers_x.max():.1f}")
    print(f"Tâm Y (px)                   : mean={centers_y.mean():.1f}, std={centers_y.std():.1f}, "
          f"min={centers_y.min():.1f}, max={centers_y.max():.1f}")
    print(f"Width - độ mở ngàm (px)      : mean={widths.mean():.1f}, median={np.median(widths):.1f}, "
          f"std={widths.std():.1f}, min={widths.min():.1f}, max={widths.max():.1f}")
    print(f"Height - bề rộng má kẹp (px) : mean={heights.mean():.1f}, median={np.median(heights):.1f}, "
          f"std={heights.std():.1f}, min={heights.min():.1f}, max={heights.max():.1f}")
    print(f"Góc xoay theta (độ)          : mean={angles.mean():.1f}, std={angles.std():.1f}, "
          f"min={angles.min():.1f}, max={angles.max():.1f}")
    print(f"Số khung cpos / ảnh          : mean={boxes_per_image.mean():.2f}, "
          f"median={np.median(boxes_per_image):.1f}, std={boxes_per_image.std():.2f}, "
          f"min={boxes_per_image.min()}, max={boxes_per_image.max()}")
    print("=" * 64)

    # Vẽ 4 biểu đồ trong layout 2x2
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), dpi=150)
    fig.suptitle(
        f"Cornell Grasping Dataset — Thống kê khung gắp cpos hợp lệ "
        f"(N = {len(widths):,} boxes / {len(cpos_files)} ảnh)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # 1. Scatter plot tọa độ tâm (x, y) trên khung hình 640x480
    ax = axes[0, 0]
    ax.scatter(centers_x, centers_y, s=8, alpha=0.35, color="#1f77b4", edgecolors="none")
    ax.axvline(centers_x.mean(), color="#d62728", linestyle="--", linewidth=1.2,
               label=f"Mean X = {centers_x.mean():.1f}")
    ax.axhline(centers_y.mean(), color="#2ca02c", linestyle="--", linewidth=1.2,
               label=f"Mean Y = {centers_y.mean():.1f}")
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)  # Đảo trục Y theo hệ tọa độ ảnh (gốc trên-trái)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("1. Phân bố tọa độ tâm (x, y) trên khung hình 640×480", fontsize=11, fontweight="bold")
    ax.set_xlabel("Tọa độ X (pixel)")
    ax.set_ylabel("Tọa độ Y (pixel)")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    # 2. Phân bố width và height
    ax = axes[0, 1]
    max_dim = max(float(np.percentile(widths, 99.5)), float(np.percentile(heights, 99.5)))
    bins_wh = np.linspace(0, max(max_dim, 160), 40)
    ax.hist(widths, bins=bins_wh, alpha=0.6, color="#2ca02c", edgecolor="white",
            label=f"Width / độ mở (mean={widths.mean():.1f}px)")
    ax.hist(heights, bins=bins_wh, alpha=0.6, color="#ff7f0e", edgecolor="white",
            label=f"Height / má kẹp (mean={heights.mean():.1f}px)")
    ax.axvline(widths.mean(), color="#1b7a1b", linestyle="--", linewidth=1.3)
    ax.axvline(heights.mean(), color="#c45a00", linestyle="--", linewidth=1.3)
    ax.set_title("2. Phân bố độ rộng (width) và chiều cao (height)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Kích thước (pixel)")
    ax.set_ylabel("Số lượng khung gắp")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    # 3. Phân bố góc xoay theta (-90 đến 90 độ)
    ax = axes[1, 0]
    bins_theta = np.linspace(-90, 90, 37)  # mỗi bin 5 độ
    ax.hist(angles, bins=bins_theta, color="#9467bd", alpha=0.8, edgecolor="white")
    ax.axvline(angles.mean(), color="#d62728", linestyle="--", linewidth=1.4,
               label=f"Mean = {angles.mean():.1f}°")
    ax.set_xlim(-90, 90)
    ax.set_xticks(np.arange(-90, 91, 30))
    ax.set_title("3. Phân bố góc xoay θ (từ -90° đến 90°)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Góc xoay θ (độ)")
    ax.set_ylabel("Số lượng khung gắp")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    # 4. Số lượng khung cpos trên mỗi ảnh (và giá trị trung bình)
    ax = axes[1, 1]
    min_cnt, max_cnt = int(boxes_per_image.min()), int(boxes_per_image.max())
    bins_cnt = np.arange(min_cnt, max_cnt + 2) - 0.5
    ax.hist(boxes_per_image, bins=bins_cnt, color="#17becf", alpha=0.85, edgecolor="white")
    mean_cnt = float(boxes_per_image.mean())
    median_cnt = float(np.median(boxes_per_image))
    ax.axvline(mean_cnt, color="#d62728", linestyle="--", linewidth=1.6,
               label=f"Trung bình (Mean) = {mean_cnt:.2f} khung/ảnh")
    ax.axvline(median_cnt, color="#ff7f0e", linestyle=":", linewidth=1.6,
               label=f"Trung vị (Median) = {median_cnt:.1f} khung/ảnh")
    ax.set_title("4. Phân bố số lượng khung cpos trên mỗi ảnh", fontsize=11, fontweight="bold")
    ax.set_xlabel("Số khung cpos trong 1 ảnh")
    ax.set_ylabel("Số lượng ảnh")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150)
    plt.close(fig)
    print(f"\nĐã lưu biểu đồ tại: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
