"""PyTorch Dataset cho bài toán Robotic Grasp Detection trên Cornell Grasping Dataset.

Triển khai theo đặc tả trong notes.md:
- Chỉ đọc ảnh RGB trong các thư mục 01/–10/ (bỏ qua backgrounds/).
- Lọc bỏ cụm 4 dòng chứa NaN trong file *cpos.txt (ví dụ pcd0165cpos.txt), không xóa ảnh.
- Hỗ trợ chia tập Object-wise (01/–08/ Train, 09/–10/ Test; có tùy chọn tách Validation
  và kiểm tra ranh giới giữa 08/ và 09/) và Image-wise.
- Center Crop 300x300 quanh tâm phân bố (302, 273) và Data Augmentation đồng bộ
  (Random Rotation 0–360°, Random Shift ±40px, Random Zoom 0.8–1.2) bằng ma trận Affine.
- Sinh 4 bản đồ nhãn Ground Truth 300x300: Q, cos(2*theta), sin(2*theta), W (width/150.0)
  với vùng 1/3 trung tâm mỗi khung cpos.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

# Hằng số hình học theo kết quả EDA trong notes.md
DEFAULT_CROP_CENTER: tuple[float, float] = (302.0, 273.0)
DEFAULT_OUTPUT_SIZE: int = 300
MAX_WIDTH: float = 150.0

ALL_DATA_FOLDERS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 11))
DEFAULT_TRAIN_FOLDERS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 9))
DEFAULT_TEST_FOLDERS: tuple[str, ...] = ("09", "10")


def load_cpos_boxes(cpos_path: str | Path) -> np.ndarray:
    """Đọc file *cpos.txt, bỏ qua các cụm 4 dòng chứa NaN hoặc lỗi định dạng.

    Returns:
        np.ndarray shape (N, 4, 2), dtype float32 theo thứ tự 4 đỉnh 1 -> 2 -> 3 -> 4
        trong hệ tọa độ ảnh (x=cột, y=hàng).
    """
    cpos_path = Path(cpos_path)
    points: list[tuple[float, float]] = []

    with cpos_path.open("r", encoding="utf-8", errors="replace") as f:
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

    valid_boxes: list[list[tuple[float, float]]] = []
    usable_len = len(points) - (len(points) % 4)
    for i in range(0, usable_len, 4):
        quad = points[i : i + 4]
        if any(math.isnan(x) or math.isnan(y) for x, y in quad):
            continue
        valid_boxes.append(quad)

    if not valid_boxes:
        return np.zeros((0, 4, 2), dtype=np.float32)
    return np.asarray(valid_boxes, dtype=np.float32)


def collect_cornell_samples(
    data_dir: str | Path,
    folders: Iterable[str] = ALL_DATA_FOLDERS,
) -> list[dict]:
    """Thu thập danh sách mẫu (rgb_path, cpos_path, folder, sample_id) từ các thư mục chỉ định.

    Tự động bỏ qua backgrounds/ và chỉ giữ các cặp có đầy đủ *r.png và *cpos.txt.
    """
    data_path = Path(data_dir)
    samples: list[dict] = []

    for folder in folders:
        if folder == "backgrounds":
            continue
        folder_path = data_path / folder
        if not folder_path.is_dir():
            continue
        for rgb_path in sorted(folder_path.glob("*r.png")):
            prefix = rgb_path.name[: -len("r.png")]
            cpos_path = folder_path / f"{prefix}cpos.txt"
            if not cpos_path.exists():
                continue
            samples.append(
                {
                    "sample_id": f"{folder}/{prefix}",
                    "folder": folder,
                    "rgb_path": rgb_path,
                    "cpos_path": cpos_path,
                }
            )
    return samples


def check_train_test_boundary(
    data_dir: str | Path,
    train_last_folder: str = "08",
    test_first_folder: str = "09",
    window: int = 3,
) -> dict:
    """Kiểm tra điểm ranh giới giữa ảnh cuối của 08/ và ảnh đầu của 09/.

    Tính độ tương đồng histogram màu HSV trên vùng trung tâm 300x300 để cảnh báo
    nếu có khả năng cắt ngang cùng một vật thể.
    """
    train_tail = collect_cornell_samples(data_dir, folders=[train_last_folder])[-window:]
    test_head = collect_cornell_samples(data_dir, folders=[test_first_folder])[:window]

    info = {
        "train_tail": [s["sample_id"] for s in train_tail],
        "test_head": [s["sample_id"] for s in test_head],
        "boundary_pair": None,
        "center_hsv_corr": None,
    }

    if train_tail and test_head:
        last_train = train_tail[-1]
        first_test = test_head[0]
        info["boundary_pair"] = (last_train["sample_id"], first_test["sample_id"])

        img_a = cv2.imread(str(last_train["rgb_path"]))
        img_b = cv2.imread(str(first_test["rgb_path"]))
        if img_a is not None and img_b is not None:
            cx, cy = int(DEFAULT_CROP_CENTER[0]), int(DEFAULT_CROP_CENTER[1])
            half = DEFAULT_OUTPUT_SIZE // 2
            crop_a = cv2.cvtColor(img_a[cy - half : cy + half, cx - half : cx + half], cv2.COLOR_BGR2HSV)
            crop_b = cv2.cvtColor(img_b[cy - half : cy + half, cx - half : cx + half], cv2.COLOR_BGR2HSV)
            hist_a = cv2.calcHist([crop_a], [0, 1], None, [30, 32], [0, 180, 0, 256])
            hist_b = cv2.calcHist([crop_b], [0, 1], None, [30, 32], [0, 180, 0, 256])
            cv2.normalize(hist_a, hist_a)
            cv2.normalize(hist_b, hist_b)
            corr = float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))
            info["center_hsv_corr"] = corr

    return info


def build_affine_matrix(
    crop_center: tuple[float, float],
    output_size: int = DEFAULT_OUTPUT_SIZE,
    angle_deg: float = 0.0,
    zoom: float = 1.0,
    shift_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Tạo ma trận Affine 2x3 ánh xạ từ ảnh gốc (640x480) sang ảnh crop (output_size x output_size).

    Thực hiện đồng thời dịch tâm cắt (shift), xoay (angle_deg) và phóng to/thu nhỏ (zoom)
    trong một phép biến đổi duy nhất để tránh nội suy nhiều lần và giữ khớp tuyệt đối với 4 đỉnh.
    """
    cx = crop_center[0] + shift_xy[0]
    cy = crop_center[1] + shift_xy[1]

    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, zoom)
    mat[0, 2] += (output_size / 2.0) - cx
    mat[1, 2] += (output_size / 2.0) - cy
    return mat


def transform_image_and_boxes(
    img_rgb: np.ndarray,
    boxes: np.ndarray,
    affine_mat: np.ndarray,
    output_size: int = DEFAULT_OUTPUT_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Áp dụng ma trận Affine 2x3 đồng thời cho ảnh RGB và tọa độ 4 đỉnh các khung gắp."""
    warped_img = cv2.warpAffine(
        img_rgb,
        affine_mat,
        (output_size, output_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if boxes.shape[0] == 0:
        return warped_img, boxes.copy()

    # boxes: (N, 4, 2), affine_mat: (2, 3) -> x' = M[:, :2] @ x + M[:, 2]
    linear = affine_mat[:, :2].astype(np.float32)
    trans = affine_mat[:, 2].astype(np.float32)
    warped_boxes = np.einsum("nij,kj->nik", boxes.astype(np.float32), linear) + trans
    return warped_img, warped_boxes


def boxes_to_grasp_maps(
    boxes: np.ndarray,
    output_size: int = DEFAULT_OUTPUT_SIZE,
    max_width: float = MAX_WIDTH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chuyển đổi các khung cpos (N, 4, 2) thành 4 bản đồ nhãn (Q, cos_2theta, sin_2theta, width).

    Quy ước theo notes.md:
    - Cạnh 1-2 và 3-4 là độ mở ngàm kẹp (width), cạnh 2-3 và 4-1 là độ dày má kẹp (height).
    - Thu nhỏ chiều rộng (width) về 1/3 vùng trung tâm (giữ nguyên tâm, góc xoay và height).
    - Góc xoay theta = atan2(y2 - y1, x2 - x1), quy về [-pi/2, pi/2].
    - Chuẩn hóa width về [0, 1] bằng min(width / max_width, 1.0).
    """
    q_map = np.zeros((output_size, output_size), dtype=np.float32)
    cos_map = np.zeros((output_size, output_size), dtype=np.float32)
    sin_map = np.zeros((output_size, output_size), dtype=np.float32)
    w_map = np.zeros((output_size, output_size), dtype=np.float32)

    for box in boxes:
        p1, p2, p3, p4 = box[0], box[1], box[2], box[3]

        # Độ mở ngàm kẹp (cạnh 1-2 và 3-4)
        w1 = float(np.linalg.norm(p2 - p1))
        w2 = float(np.linalg.norm(p3 - p4))
        width = 0.5 * (w1 + w2)
        if width < 1e-3:
            continue

        # Góc xoay theta từ vector cạnh 1-2, quy về [-pi/2, pi/2]
        dx = float(p2[0] - p1[0])
        dy = float(p2[1] - p1[1])
        theta = math.atan2(dy, dx)
        if theta > math.pi / 2.0:
            theta -= math.pi
        elif theta < -math.pi / 2.0:
            theta += math.pi

        cos_2t = float(math.cos(2.0 * theta))
        sin_2t = float(math.sin(2.0 * theta))
        w_norm = float(min(width / max_width, 1.0))

        # Thu nhỏ chiều rộng (cạnh 1-2 và 4-3) về 1/3 ở giữa, giữ nguyên tâm & height
        q1 = (2.0 / 3.0) * p1 + (1.0 / 3.0) * p2
        q2 = (1.0 / 3.0) * p1 + (2.0 / 3.0) * p2
        q3 = (1.0 / 3.0) * p4 + (2.0 / 3.0) * p3
        q4 = (2.0 / 3.0) * p4 + (1.0 / 3.0) * p3

        poly = np.round(np.stack([q1, q2, q3, q4], axis=0)).astype(np.int32)
        cv2.fillPoly(q_map, [poly], 1.0)
        cv2.fillPoly(cos_map, [poly], cos_2t)
        cv2.fillPoly(sin_map, [poly], sin_2t)
        cv2.fillPoly(w_map, [poly], w_norm)

    return q_map, cos_map, sin_map, w_map


class CornellGraspDataset(Dataset):
    """PyTorch Dataset cho Cornell Grasping Dataset (chỉ dùng ảnh RGB + nhãn cpos)."""

    def __init__(
        self,
        data_dir: str | Path = "data",
        split: str = "train",
        split_mode: str = "object",
        train_folders: Sequence[str] = DEFAULT_TRAIN_FOLDERS,
        test_folders: Sequence[str] = DEFAULT_TEST_FOLDERS,
        val_ratio: float = 0.0,
        output_size: int = DEFAULT_OUTPUT_SIZE,
        crop_center: tuple[float, float] = DEFAULT_CROP_CENTER,
        augment: bool | None = None,
        max_shift: float = 40.0,
        zoom_range: tuple[float, float] = (0.8, 1.2),
        max_width: float = MAX_WIDTH,
        check_boundary: bool = False,
        seed: int = 42,
        return_meta: bool = False,
    ) -> None:
        super().__init__()
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split phải là 'train', 'val', 'test' hoặc 'all', nhận: {split}")
        if split_mode not in ("object", "image"):
            raise ValueError(f"split_mode phải là 'object' hoặc 'image', nhận: {split_mode}")

        self.data_dir = Path(data_dir)
        self.split = split
        self.split_mode = split_mode
        self.output_size = int(output_size)
        self.crop_center = (float(crop_center[0]), float(crop_center[1]))
        self.augment = (split == "train") if augment is None else bool(augment)
        self.max_shift = float(max_shift)
        self.zoom_range = (float(zoom_range[0]), float(zoom_range[1]))
        self.max_width = float(max_width)
        self.return_meta = bool(return_meta)
        self.boundary_info: dict | None = None

        if check_boundary and split_mode == "object":
            self.boundary_info = check_train_test_boundary(
                self.data_dir,
                train_last_folder=train_folders[-1],
                test_first_folder=test_folders[0],
            )

        self.samples = self._build_split_samples(
            train_folders=train_folders,
            test_folders=test_folders,
            val_ratio=val_ratio,
            seed=seed,
        )

    def _build_split_samples(
        self,
        train_folders: Sequence[str],
        test_folders: Sequence[str],
        val_ratio: float,
        seed: int,
    ) -> list[dict]:
        if self.split == "all":
            return collect_cornell_samples(self.data_dir, folders=ALL_DATA_FOLDERS)

        if self.split_mode == "object":
            if self.split == "test":
                return collect_cornell_samples(self.data_dir, folders=test_folders)

            train_pool = collect_cornell_samples(self.data_dir, folders=train_folders)
            if val_ratio <= 0.0:
                if self.split == "val":
                    return []
                return train_pool

            # Tách phần cuối tập Train làm Validation (giữ nguyên tính cụm vật thể)
            n_val = max(1, int(round(len(train_pool) * val_ratio)))
            if self.split == "val":
                return train_pool[-n_val:]
            return train_pool[:-n_val]

        # Image-wise split (80/20 ngẫu nhiên, tùy chọn thêm val_ratio từ tập train)
        all_samples = collect_cornell_samples(self.data_dir, folders=ALL_DATA_FOLDERS)
        rng = random.Random(seed)
        shuffled = list(all_samples)
        rng.shuffle(shuffled)
        n_test = int(round(len(shuffled) * 0.2))
        test_samples = shuffled[:n_test]
        train_pool = shuffled[n_test:]

        if self.split == "test":
            return test_samples
        if val_ratio <= 0.0:
            return [] if self.split == "val" else train_pool
        n_val = max(1, int(round(len(train_pool) * val_ratio)))
        return train_pool[-n_val:] if self.split == "val" else train_pool[:-n_val]

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_affine_matrix(self, boxes: np.ndarray) -> tuple[np.ndarray, dict]:
        """Sinh ma trận Affine cho mẫu hiện tại (có hoặc không có augmentation)."""
        if not self.augment:
            mat = build_affine_matrix(
                crop_center=self.crop_center,
                output_size=self.output_size,
                angle_deg=0.0,
                zoom=1.0,
                shift_xy=(0.0, 0.0),
            )
            return mat, {"angle_deg": 0.0, "zoom": 1.0, "shift_xy": (0.0, 0.0)}

        # Thử tối đa 5 lần để đảm bảo sau augment vẫn còn ít nhất 1 khung có tâm trong khung hình
        for _ in range(5):
            angle_deg = random.uniform(0.0, 360.0)
            zoom = random.uniform(self.zoom_range[0], self.zoom_range[1])
            shift_x = random.uniform(-self.max_shift, self.max_shift)
            shift_y = random.uniform(-self.max_shift, self.max_shift)
            mat = build_affine_matrix(
                crop_center=self.crop_center,
                output_size=self.output_size,
                angle_deg=angle_deg,
                zoom=zoom,
                shift_xy=(shift_x, shift_y),
            )
            if boxes.shape[0] == 0:
                return mat, {"angle_deg": angle_deg, "zoom": zoom, "shift_xy": (shift_x, shift_y)}

            centers = boxes.mean(axis=1)  # (N, 2)
            warped_centers = centers @ mat[:, :2].T + mat[:, 2]
            in_bounds = (
                (warped_centers[:, 0] >= 0)
                & (warped_centers[:, 0] < self.output_size)
                & (warped_centers[:, 1] >= 0)
                & (warped_centers[:, 1] < self.output_size)
            )
            if np.any(in_bounds):
                return mat, {"angle_deg": angle_deg, "zoom": zoom, "shift_xy": (shift_x, shift_y)}

        # Fallback: giữ nguyên xoay & zoom nhưng không dịch tâm
        angle_deg = random.uniform(0.0, 360.0)
        zoom = random.uniform(self.zoom_range[0], self.zoom_range[1])
        mat = build_affine_matrix(
            crop_center=self.crop_center,
            output_size=self.output_size,
            angle_deg=angle_deg,
            zoom=zoom,
            shift_xy=(0.0, 0.0),
        )
        return mat, {"angle_deg": angle_deg, "zoom": zoom, "shift_xy": (0.0, 0.0)}

    def __getitem__(self, idx: int):
        sample = self.samples[idx]

        img_bgr = cv2.imread(str(sample["rgb_path"]))
        if img_bgr is None:
            raise RuntimeError(f"Không thể đọc ảnh RGB: {sample['rgb_path']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        boxes = load_cpos_boxes(sample["cpos_path"])
        affine_mat, aug_params = self._sample_affine_matrix(boxes)
        img_crop, boxes_crop = transform_image_and_boxes(
            img_rgb, boxes, affine_mat, output_size=self.output_size
        )

        q_map, cos_map, sin_map, w_map = boxes_to_grasp_maps(
            boxes_crop, output_size=self.output_size, max_width=self.max_width
        )

        # Chuyển sang Tensor PyTorch: RGB -> (3, H, W) trong [0, 1], nhãn -> (1, H, W)
        rgb_tensor = torch.from_numpy(img_crop.astype(np.float32) / 255.0).permute(2, 0, 1)
        targets = (
            torch.from_numpy(q_map).unsqueeze(0),
            torch.from_numpy(cos_map).unsqueeze(0),
            torch.from_numpy(sin_map).unsqueeze(0),
            torch.from_numpy(w_map).unsqueeze(0),
        )

        if self.return_meta:
            meta = {
                "sample_id": sample["sample_id"],
                "boxes": boxes_crop,
                "aug_params": aug_params,
            }
            return rgb_tensor, targets, meta

        return rgb_tensor, targets
