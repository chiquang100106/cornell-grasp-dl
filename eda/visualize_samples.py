"""Chọn ngẫu nhiên 6 ảnh trong data/, vẽ khung gắp cpos (xanh lá) & cneg (đỏ)
và lưu vào eda_outputs/samples/.

Riêng ảnh đầu tiên chỉ vẽ 1 khung cpos và đánh số 4 đỉnh 1, 2, 3, 4 để kiểm tra
quy ước cạnh ngàm kẹp (gripper plate) và độ mở (opening width).
"""

import argparse
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_DIR = ROOT_DIR / "eda_outputs" / "samples"

# Màu theo định dạng BGR của OpenCV
COLOR_CPOS = (40, 210, 40)    # Xanh lá
COLOR_CNEG = (40, 40, 230)    # Đỏ
COLOR_VERTEX = (0, 215, 255)  # Vàng cam nổi bật cho các đỉnh


def load_grasp_boxes(label_path: Path) -> list[np.ndarray]:
    """Đọc file nhãn cpos/cneg, trả về danh sách các box hợp lệ (shape (4, 2))."""
    points = []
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
    for i in range(0, len(points) - (len(points) % 4), 4):
        quad = points[i : i + 4]
        if any(math.isnan(x) or math.isnan(y) for x, y in quad):
            continue
        boxes.append(np.array(quad, dtype=np.float32))
    return boxes


def draw_box(img: np.ndarray, box: np.ndarray, color: tuple[int, int, int], thickness: int = 2) -> None:
    """Vẽ 1 khung gắp (tứ giác 4 đỉnh)."""
    pts = np.round(box).astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def draw_label_with_bg(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    text_color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (20, 20, 20),
    font_scale: float = 0.55,
    thickness: int = 1,
    pad: int = 4,
) -> None:
    """Vẽ chữ có nền tối phía sau để dễ đọc trên ảnh."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = org
    h, w = img.shape[:2]
    x = max(pad, min(x, w - tw - pad - 1))
    y = max(th + pad, min(y, h - baseline - pad - 1))
    cv2.rectangle(
        img,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad),
        bg_color,
        thickness=-1,
    )
    cv2.putText(img, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_single_cpos_with_vertices(img: np.ndarray, box: np.ndarray, sample_name: str) -> np.ndarray:
    """Vẽ duy nhất 1 khung cpos và đánh số 4 đỉnh 1, 2, 3, 4."""
    vis = img.copy()
    draw_box(vis, box, COLOR_CPOS, thickness=2)

    center = box.mean(axis=0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.7
    thickness = 2
    h, w = vis.shape[:2]

    for idx, pt in enumerate(box, start=1):
        px, py = int(round(pt[0])), int(round(pt[1]))
        # Vẽ chấm tròn tại đỉnh
        cv2.circle(vis, (px, py), 5, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 3, COLOR_VERTEX, -1, cv2.LINE_AA)

        # Đẩy nhãn số ra phía ngoài tâm khung một chút để không đè lên cạnh
        vec = pt - center
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            offset = (vec / norm) * 20.0
        else:
            offset = np.array([12.0, -12.0])

        label = str(idx)
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        tx = int(round(px + offset[0] - tw / 2))
        ty = int(round(py + offset[1] + th / 2))
        tx = max(6, min(tx, w - tw - 6))
        ty = max(th + 6, min(ty, h - baseline - 6))

        # Viền đen + chữ vàng sáng cho số đỉnh
        cv2.putText(vis, label, (tx, ty), font, font_scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
        cv2.putText(vis, label, (tx, ty), font, font_scale, COLOR_VERTEX, thickness, cv2.LINE_AA)

    # Thông tin độ dài cạnh 1-2 và 2-3 để tham khảo nhanh
    len_12 = float(np.linalg.norm(box[1] - box[0]))
    len_23 = float(np.linalg.norm(box[2] - box[1]))
    draw_label_with_bg(
        vis,
        f"{sample_name} | 1 cpos box (vertices 1-4) | |1-2|={len_12:.1f}px, |2-3|={len_23:.1f}px",
        (10, 24),
        text_color=(180, 255, 180),
    )
    return vis


def draw_all_grasps(
    img: np.ndarray,
    cpos_boxes: list[np.ndarray],
    cneg_boxes: list[np.ndarray],
    sample_name: str,
) -> np.ndarray:
    """Vẽ toàn bộ khung cneg (đỏ) và cpos (xanh lá) lên ảnh."""
    vis = img.copy()
    for box in cneg_boxes:
        draw_box(vis, box, COLOR_CNEG, thickness=2)
    for box in cpos_boxes:
        draw_box(vis, box, COLOR_CPOS, thickness=2)

    draw_label_with_bg(
        vis,
        f"{sample_name} | cpos (green): {len(cpos_boxes)} | cneg (red): {len(cneg_boxes)}",
        (10, 24),
    )
    return vis


def collect_valid_samples() -> list[tuple[Path, Path, Path]]:
    """Thu thập toàn bộ bộ 3 (r.png, cpos.txt, cneg.txt) hợp lệ trong data/."""
    samples = []
    for rgb_path in sorted(DATA_DIR.rglob("*r.png")):
        rel = rgb_path.relative_to(DATA_DIR)
        if "backgrounds" in rel.parts:
            continue
        prefix = rgb_path.name[: -len("r.png")]
        cpos_path = rgb_path.with_name(f"{prefix}cpos.txt")
        cneg_path = rgb_path.with_name(f"{prefix}cneg.txt")
        if cpos_path.exists() and cneg_path.exists():
            samples.append((rgb_path, cpos_path, cneg_path))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize 6 random Cornell grasp samples.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--num", type=int, default=6, help="Số ảnh chọn ngẫu nhiên (default: 6)")
    args = parser.parse_args()

    samples = collect_valid_samples()
    if len(samples) < args.num:
        print(f"[LỖI] Chỉ tìm thấy {len(samples)} mẫu hợp lệ, cần ít nhất {args.num}.")
        sys.exit(1)

    rng = random.Random(args.seed)
    chosen = rng.sample(samples, args.num)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    # Xóa các ảnh cũ trong thư mục samples nếu chạy lại
    for old_file in OUTPUT_DIR.glob("*.png"):
        old_file.unlink()

    print(f"Đã chọn ngẫu nhiên {len(chosen)} ảnh (seed={args.seed}), lưu vào: {OUTPUT_DIR}\n")

    for i, (rgb_path, cpos_path, cneg_path) in enumerate(chosen, start=1):
        img = cv2.imread(str(rgb_path))
        if img is None:
            print(f"[CẢNH BÁO] Không đọc được ảnh: {rgb_path}")
            continue

        cpos_boxes = load_grasp_boxes(cpos_path)
        cneg_boxes = load_grasp_boxes(cneg_path)
        rel_dir = rgb_path.parent.relative_to(DATA_DIR).as_posix()
        sample_id = rgb_path.name[: -len("r.png")]
        sample_name = f"{rel_dir}/{sample_id}"

        if i == 1:
            if not cpos_boxes:
                print(f"[CẢNH BÁO] Mẫu đầu tiên {sample_name} không có khung cpos hợp lệ.")
                continue
            vis = draw_single_cpos_with_vertices(img, cpos_boxes[0], sample_name)
            out_name = f"01_{rel_dir}_{sample_id}_single_cpos_vertices.png"
            note = "1 khung cpos + đánh số đỉnh 1, 2, 3, 4"
        else:
            vis = draw_all_grasps(img, cpos_boxes, cneg_boxes, sample_name)
            out_name = f"{i:02d}_{rel_dir}_{sample_id}_all_grasps.png"
            note = f"{len(cpos_boxes)} cpos (xanh lá), {len(cneg_boxes)} cneg (đỏ)"

        out_path = OUTPUT_DIR / out_name
        cv2.imwrite(str(out_path), vis)
        print(f"  [{i}] {sample_name} -> {out_path.name} ({note})")


if __name__ == "__main__":
    main()
