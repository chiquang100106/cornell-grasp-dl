"""Hậu xử lý bản đồ dự đoán và tính toán độ chính xác Rectangle Metric (Jaccard IoU + góc xoay)
cho bài toán Robotic Grasp Detection (Cornell Grasping Dataset).

Triển khai theo đặc tả kỹ thuật trong notes.md:
1. Hậu xử lý:
   - Làm mượt bản đồ Q bằng Gaussian filter (sigma = 2.0).
   - Tìm tọa độ đỉnh cực đại (x*, y*) = argmax(Q_smooth).
   - Đọc cos(2*theta), sin(2*theta), W tại (x*, y*) -> tính theta, w = W * 150.0, h = w / 2.
   - Dựng lại hình chữ nhật xoay 4 đỉnh (1 -> 2 -> 3 -> 4).
2. Rectangle Metric:
   - Dùng shapely tính IoU giữa 2 hình chữ nhật xoay.
   - Dự đoán đúng khi tồn tại ít nhất 1 khung cpos có IoU >= 0.25 và sai lệch góc <= 30 độ.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from shapely.geometry import Polygon
import torch

MAX_WIDTH: float = 150.0


def _to_2d_numpy(arr: torch.Tensor | np.ndarray) -> np.ndarray:
    """Chuyển tensor/ndarray dạng (1, 1, H, W), (1, H, W) hoặc (H, W) về mảng 2D float32."""
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr, dtype=np.float32)
    return np.squeeze(arr)


def grasp_params_to_box(
    center_xy: tuple[float, float],
    angle_rad: float,
    width: float,
    height: float | None = None,
) -> np.ndarray:
    """Dựng hình chữ nhật xoay 4 đỉnh (shape (4, 2)) từ (center_xy, angle_rad, width, height).

    Quy ước đỉnh 1 -> 2 -> 3 -> 4 khớp với src/dataset.py và notes.md:
    - Cạnh 1-2 và 3-4: phương độ mở ngàm kẹp (width), hướng (cos(theta), sin(theta)).
    - Cạnh 2-3 và 4-1: phương má kẹp (height), vuông góc (-sin(theta), cos(theta)).
    """
    if height is None:
        height = width / 2.0

    cx, cy = float(center_xy[0]), float(center_xy[1])
    cos_t = math.cos(angle_rad)
    sin_t = math.sin(angle_rad)

    ux, uy = cos_t, sin_t
    vx, vy = -sin_t, cos_t

    hw = width / 2.0
    hh = height / 2.0

    p1 = (cx - hw * ux - hh * vx, cy - hw * uy - hh * vy)
    p2 = (cx + hw * ux - hh * vx, cy + hw * uy - hh * vy)
    p3 = (cx + hw * ux + hh * vx, cy + hw * uy + hh * vy)
    p4 = (cx - hw * ux + hh * vx, cy - hw * uy + hh * vy)

    return np.array([p1, p2, p3, p4], dtype=np.float32)


def post_process_output(
    q_img: torch.Tensor | np.ndarray,
    cos_img: torch.Tensor | np.ndarray,
    sin_img: torch.Tensor | np.ndarray,
    width_img: torch.Tensor | np.ndarray,
    sigma: float = 2.0,
    max_width: float = MAX_WIDTH,
) -> dict:
    """Hậu xử lý 4 bản đồ (Q, cos, sin, W) để trích xuất khung gắp tốt nhất.

    Args:
        q_img: Bản đồ chất lượng gắp Q, shape (H, W) hoặc (1, H, W).
        cos_img: Bản đồ cos(2*theta).
        sin_img: Bản đồ sin(2*theta).
        width_img: Bản đồ độ mở chuẩn hóa W = width / max_width.
        sigma: Độ lệch chuẩn cho Gaussian filter làm mượt bản đồ Q (mặc định 2.0).
        max_width: Hằng số quy đổi ngược width (mặc định 150.0 px).

    Returns:
        dict chứa:
        - 'center': (x*, y*)
        - 'angle_rad': góc xoay theta trong [-pi/2, pi/2]
        - 'angle_deg': góc xoay theta theo độ trong [-90, 90]
        - 'width': độ mở ngàm kẹp w (px)
        - 'height': chiều cao má kẹp h = w / 2 (px)
        - 'q_value': giá trị đỉnh cực đại trên Q sau làm mượt
        - 'q_smooth': bản đồ Q sau làm mượt (H, W)
        - 'box': np.ndarray shape (4, 2) là 4 đỉnh hình chữ nhật xoay
    """
    q = _to_2d_numpy(q_img)
    cos_map = _to_2d_numpy(cos_img)
    sin_map = _to_2d_numpy(sin_img)
    w_map = _to_2d_numpy(width_img)

    q_smooth = gaussian_filter(q, sigma=sigma) if sigma > 0 else q.copy()

    flat_idx = int(np.argmax(q_smooth))
    y_star, x_star = divmod(flat_idx, q_smooth.shape[1])

    cos_val = float(cos_map[y_star, x_star])
    sin_val = float(sin_map[y_star, x_star])
    w_val = float(w_map[y_star, x_star])

    angle_rad = 0.5 * math.atan2(sin_val, cos_val)
    angle_deg = math.degrees(angle_rad)
    width = float(np.clip(w_val, 0.0, 1.0) * max_width)
    height = width / 2.0

    box = grasp_params_to_box(
        center_xy=(float(x_star), float(y_star)),
        angle_rad=angle_rad,
        width=width,
        height=height,
    )

    return {
        "center": (float(x_star), float(y_star)),
        "angle_rad": angle_rad,
        "angle_deg": angle_deg,
        "width": width,
        "height": height,
        "q_value": float(q_smooth[y_star, x_star]),
        "q_smooth": q_smooth,
        "box": box,
    }


def box_angle_deg(box: np.ndarray) -> float:
    """Tính góc xoay của hình chữ nhật 4 đỉnh (cạnh 1-2), chuẩn hóa về [-90, 90] độ."""
    dx = float(box[1, 0] - box[0, 0])
    dy = float(box[1, 1] - box[0, 1])
    deg = math.degrees(math.atan2(dy, dx))
    if deg > 90.0:
        deg -= 180.0
    elif deg < -90.0:
        deg += 180.0
    return deg


def angle_diff_deg(angle1_deg: float, angle2_deg: float) -> float:
    """Tính sai lệch góc nhỏ nhất (theo độ, trong [0, 90]) có tính đối xứng 180 độ."""
    diff = abs(angle1_deg - angle2_deg) % 180.0
    if diff > 90.0:
        diff = 180.0 - diff
    return diff


def compute_rotated_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Tính Jaccard Index (IoU) giữa 2 hình chữ nhật xoay bằng thư viện shapely."""
    poly1 = Polygon(box1)
    poly2 = Polygon(box2)

    if not poly1.is_valid:
        poly1 = poly1.buffer(0)
    if not poly2.is_valid:
        poly2 = poly2.buffer(0)

    if poly1.is_empty or poly2.is_empty or poly1.area <= 0.0 or poly2.area <= 0.0:
        return 0.0

    inter_area = poly1.intersection(poly2).area
    if inter_area <= 0.0:
        return 0.0

    union_area = poly1.area + poly2.area - inter_area
    if union_area <= 0.0:
        return 0.0
    return float(inter_area / union_area)


def evaluate_grasp_prediction(
    pred_box: np.ndarray,
    gt_boxes: Sequence[np.ndarray] | np.ndarray,
    iou_threshold: float = 0.25,
    angle_threshold_deg: float = 30.0,
) -> tuple[bool, float, float]:
    """Chấm điểm Rectangle Metric cho 1 khung gắp dự đoán so với tập khung Ground Truth cpos.

    Dự đoán được tính là ĐÚNG khi tồn tại ít nhất 1 khung cpos thỏa mãn đồng thời:
    - Sai lệch góc xoay <= angle_threshold_deg (mặc định 30 độ)
    - IoU hình chữ nhật xoay >= iou_threshold (mặc định 0.25)

    Returns:
        (is_correct, best_iou, matched_angle_diff_deg)
    """
    if len(gt_boxes) == 0:
        return False, 0.0, 90.0

    pred_ang = box_angle_deg(pred_box)
    best_valid_iou = -1.0
    best_valid_angle = 90.0
    best_any_iou = 0.0
    best_any_angle = 90.0
    is_correct = False

    for gt_box in gt_boxes:
        ang_diff = angle_diff_deg(pred_ang, box_angle_deg(gt_box))
        iou = compute_rotated_iou(pred_box, gt_box)

        if iou > best_any_iou:
            best_any_iou = iou
            best_any_angle = ang_diff

        if ang_diff <= angle_threshold_deg and iou >= iou_threshold:
            is_correct = True
            if iou > best_valid_iou:
                best_valid_iou = iou
                best_valid_angle = ang_diff

    if is_correct:
        return True, best_valid_iou, best_valid_angle
    return False, best_any_iou, best_any_angle


if __name__ == "__main__":
    from pathlib import Path
    import sys

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    root_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root_dir))

    from src.dataset import CornellGraspDataset  # noqa: E402

    test_ds = CornellGraspDataset(
        data_dir=root_dir / "data",
        split="test",
        split_mode="object",
        augment=False,
        return_meta=True,
    )

    n_eval = min(20, len(test_ds))
    correct_count = 0
    ious: list[float] = []
    ang_diffs: list[float] = []
    failed_samples: list[tuple[str, float, float]] = []

    for idx in range(n_eval):
        _, targets, meta = test_ds[idx]
        q_gt, cos_gt, sin_gt, w_gt = targets
        gt_boxes = meta["boxes"]

        pred = post_process_output(q_gt, cos_gt, sin_gt, w_gt, sigma=2.0)
        ok, iou, ang_err = evaluate_grasp_prediction(pred["box"], gt_boxes)

        ious.append(iou)
        ang_diffs.append(ang_err)
        if ok:
            correct_count += 1
        else:
            failed_samples.append((meta["sample_id"], iou, ang_err))

    acc = 100.0 * correct_count / n_eval
    print("=" * 64)
    print(f"SANITY CHECK: Ground Truth Maps -> Post-processing -> Metric")
    print("=" * 64)
    print(f"Số ảnh Test kiểm tra     : {n_eval}")
    print(f"Số dự đoán đúng          : {correct_count}/{n_eval}")
    print(f"Tỷ lệ chính xác          : {acc:.2f}%")
    print(f"IoU trung bình           : {np.mean(ious):.4f} (min={np.min(ious):.4f}, max={np.max(ious):.4f})")
    print(f"Sai lệch góc trung bình  : {np.mean(ang_diffs):.2f}° (max={np.max(ang_diffs):.2f}°)")
    if failed_samples:
        print("Các mẫu chưa đạt:")
        for sid, iou, ang in failed_samples:
            print(f"  - {sid}: IoU={iou:.4f}, angle_diff={ang:.2f}°")
    print("=" * 64)
