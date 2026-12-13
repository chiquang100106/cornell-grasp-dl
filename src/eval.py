"""Script đánh giá GG-CNN / GR-ConvNet từ checkpoint best_model.pth trên tập Test (08/–10/).

Thực hiện:
- Chấm độ chính xác Rectangle Metric (IoU >= 0.25 và sai lệch góc <= 30 độ).
- Đo thời gian suy luận trung bình (ms/ảnh và FPS) cho phần forward + post-processing.
- Đo tổng số tham số và dung lượng file trọng số (MB).
- Lưu 6 ảnh trực quan hóa (RGB + khung dự đoán/khung thật + 3 heatmap Q, Angle, Width,
  bao gồm cả ca dự đoán đúng và ca dự đoán sai nếu có) vào --output_dir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import CornellGraspDataset  # noqa: E402
from src.metrics import MAX_WIDTH, evaluate_grasp_prediction, post_process_output  # noqa: E402
from src.models import GGCNN, GRConvNet, count_trainable_parameters  # noqa: E402

TRAIN_FOLDERS: tuple[str, ...] = ("01", "02", "03", "04", "05", "06", "07")
TEST_FOLDERS: tuple[str, ...] = ("08", "09", "10")


def build_model(model_name: str) -> torch.nn.Module:
    name = model_name.lower()
    if name == "ggcnn":
        return GGCNN(input_channels=3)
    if name == "grconvnet":
        return GRConvNet(input_channels=3)
    raise ValueError(f"Mô hình không được hỗ trợ: {model_name}")


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device) -> dict:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
        return ckpt
    model.load_state_dict(ckpt)
    return {}


def select_visualization_records(records: list[dict], num_vis: int = 6) -> list[dict]:
    """Chọn tối đa num_vis mẫu bao gồm cả ca dự đoán đúng (PASS) và ca dự đoán sai (FAIL)."""
    passed = [r for r in records if r["is_correct"]]
    failed = [r for r in records if not r["is_correct"]]

    # Ưu tiên cân bằng PASS/FAIL (ví dụ 3 PASS + 3 FAIL nếu đủ cả hai)
    n_fail = min(len(failed), num_vis // 2)
    n_pass = min(len(passed), num_vis - n_fail)
    if n_pass + n_fail < num_vis:
        n_fail = min(len(failed), num_vis - n_pass)

    selected: list[dict] = []
    if n_pass > 0:
        idx_p = np.linspace(0, len(passed) - 1, n_pass, dtype=int)
        selected.extend(passed[i] for i in idx_p)
    if n_fail > 0:
        idx_f = np.linspace(0, len(failed) - 1, n_fail, dtype=int)
        selected.extend(failed[i] for i in idx_f)
    return selected[:num_vis]


def save_sample_visualization(record: dict, out_path: Path, model_name: str) -> None:
    """Lưu ảnh trực quan gồm 4 panel: RGB + khung dự đoán/khung thật, Q, Angle, Width."""
    img = record["rgb"]  # (300, 300, 3) float in [0, 1]
    gt_boxes = record["gt_boxes"]
    pred = record["pred"]
    pred_box = pred["box"]
    q_smooth = pred["q_smooth"]
    angle_map_deg = np.degrees(0.5 * np.arctan2(record["sin_map"], record["cos_map"]))
    width_map_px = np.clip(record["w_map"], 0.0, 1.0) * MAX_WIDTH

    status = "PASS" if record["is_correct"] else "FAIL"
    status_color = "#1b8a2f" if record["is_correct"] else "#c92a2a"

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), dpi=150)
    fig.suptitle(
        f"{model_name.upper()} | {record['sample_id']} | {status} "
        f"(IoU={record['iou']:.3f}, Δθ={record['angle_err']:.1f}°, w={pred['width']:.1f}px)",
        fontsize=12.5,
        fontweight="bold",
        color=status_color,
        y=0.98,
    )

    # Panel 1: Ảnh RGB + khung Ground Truth (nét đứt xanh lá) + khung dự đoán (ngàm xanh dương, mở đỏ)
    ax = axes[0]
    ax.imshow(img)
    for gt in gt_boxes:
        closed = np.vstack([gt, gt[0]])
        ax.plot(closed[:, 0], closed[:, 1], color="#2ecc71", linestyle="--", linewidth=1.2, alpha=0.8)

    # Khung dự đoán: cạnh 1-2 & 3-4 là độ mở (đỏ), cạnh 2-3 & 4-1 là ngàm kẹp (xanh dương)
    ax.plot([pred_box[0, 0], pred_box[1, 0]], [pred_box[0, 1], pred_box[1, 1]], color="#ff2b2b", linewidth=2.4)
    ax.plot([pred_box[2, 0], pred_box[3, 0]], [pred_box[2, 1], pred_box[3, 1]], color="#ff2b2b", linewidth=2.4)
    ax.plot([pred_box[1, 0], pred_box[2, 0]], [pred_box[1, 1], pred_box[2, 1]], color="#0066ff", linewidth=2.4)
    ax.plot([pred_box[3, 0], pred_box[0, 0]], [pred_box[3, 1], pred_box[0, 1]], color="#0066ff", linewidth=2.4)
    ax.plot(pred["center"][0], pred["center"][1], marker="+", color="yellow", markersize=9, markeredgewidth=2)
    ax.set_xlim(0, img.shape[1])
    ax.set_ylim(img.shape[0], 0)
    ax.set_title("RGB + Pred (đỏ/xanh) & GT (nét đứt)", fontsize=10, fontweight="bold")
    ax.axis("off")

    # Panel 2: Heatmap Q (đã làm mượt Gaussian)
    ax = axes[1]
    im_q = ax.imshow(q_smooth, cmap="viridis")
    ax.plot(pred["center"][0], pred["center"][1], marker="+", color="red", markersize=10, markeredgewidth=2)
    ax.set_title(f"Q Heatmap (max={pred['q_value']:.3f})", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_q, ax=ax, fraction=0.046, pad=0.03)

    # Panel 3: Heatmap Angle (độ, [-90, 90])
    ax = axes[2]
    im_a = ax.imshow(angle_map_deg, cmap="hsv", vmin=-90.0, vmax=90.0)
    ax.set_title(f"Angle θ Heatmap (độ, pred={pred['angle_deg']:.1f}°)", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_a, ax=ax, fraction=0.046, pad=0.03)

    # Panel 4: Heatmap Width (pixel)
    ax = axes[3]
    im_w = ax.imshow(width_map_px, cmap="magma", vmin=0.0, vmax=MAX_WIDTH)
    ax.set_title(f"Width Heatmap (px, pred={pred['width']:.1f}px)", fontsize=10, fontweight="bold")
    ax.axis("off")
    plt.colorbar(im_w, ax=ax, fraction=0.046, pad=0.03)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Đánh giá GG-CNN hoặc GR-ConvNet trên tập Test Cornell Grasping Dataset."
    )
    parser.add_argument(
        "--model", type=str, required=True, choices=["ggcnn", "grconvnet"], help="Tên mô hình"
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True, help="Đường dẫn tới file trọng số best_model.pth"
    )
    parser.add_argument("--data_dir", type=str, default="data", help="Thư mục dữ liệu Cornell")
    parser.add_argument(
        "--output_dir", type=str, default="outputs/eval", help="Thư mục lưu báo cáo & 6 ảnh trực quan"
    )
    parser.add_argument("--num_vis", type=int, default=6, help="Số ảnh trực quan hóa cần lưu (mặc định 6)")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Giới hạn số mẫu test (dùng để chạy test nhanh trên CPU)",
    )
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {ckpt_path}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    test_ds = CornellGraspDataset(
        data_dir=args.data_dir,
        split="test",
        split_mode="object",
        train_folders=TRAIN_FOLDERS,
        test_folders=TEST_FOLDERS,
        augment=False,
        check_boundary=True,
        return_meta=True,
    )
    if args.max_samples is not None:
        test_ds.samples = test_ds.samples[: args.max_samples]

    model = build_model(args.model).to(device)
    load_checkpoint(model, ckpt_path, device)
    model.eval()

    n_params = count_trainable_parameters(model)
    weight_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    # Warm-up trước khi đo thời gian suy luận
    dummy = torch.zeros(1, 3, 300, 300, device=device)
    for _ in range(3):
        _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    records: list[dict] = []
    infer_times_sec: list[float] = []
    correct_count = 0

    for idx in range(len(test_ds)):
        rgb_tensor, _, meta = test_ds[idx]
        x = rgb_tensor.unsqueeze(0).to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        q_out, cos_out, sin_out, w_out = model(x)
        q_np = q_out[0, 0].detach().cpu().numpy()
        cos_np = cos_out[0, 0].detach().cpu().numpy()
        sin_np = sin_out[0, 0].detach().cpu().numpy()
        w_np = w_out[0, 0].detach().cpu().numpy()
        pred = post_process_output(q_np, cos_np, sin_np, w_np, sigma=2.0)

        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_times_sec.append(time.perf_counter() - t0)

        is_correct, iou, angle_err = evaluate_grasp_prediction(pred["box"], meta["boxes"])
        if is_correct:
            correct_count += 1

        records.append(
            {
                "sample_id": meta["sample_id"],
                "is_correct": is_correct,
                "iou": iou,
                "angle_err": angle_err,
                "rgb": rgb_tensor.permute(1, 2, 0).numpy(),
                "gt_boxes": meta["boxes"],
                "pred": pred,
                "cos_map": cos_np,
                "sin_map": sin_np,
                "w_map": w_np,
            }
        )

    n_total = len(records)
    accuracy = 100.0 * correct_count / max(1, n_total)
    mean_iou = float(np.mean([r["iou"] for r in records])) if records else 0.0
    mean_angle_err = float(np.mean([r["angle_err"] for r in records])) if records else 90.0
    avg_time_ms = float(np.mean(infer_times_sec) * 1000.0) if infer_times_sec else 0.0
    fps = 1000.0 / avg_time_ms if avg_time_ms > 0 else 0.0

    # Lưu 6 ảnh trực quan hóa (gồm cả PASS và FAIL nếu có)
    selected = select_visualization_records(records, num_vis=args.num_vis)
    saved_vis_paths: list[str] = []
    for i, rec in enumerate(selected, start=1):
        tag = "PASS" if rec["is_correct"] else "FAIL"
        safe_id = rec["sample_id"].replace("/", "_")
        vis_path = output_dir / f"eval_vis_{i:02d}_{tag}_{safe_id}.png"
        save_sample_visualization(rec, vis_path, args.model)
        saved_vis_paths.append(vis_path.name)

    summary = {
        "model": args.model,
        "device": str(device),
        "checkpoint": str(ckpt_path),
        "num_test_samples": n_total,
        "correct": correct_count,
        "accuracy_pct": round(accuracy, 4),
        "mean_iou": round(mean_iou, 4),
        "mean_angle_err_deg": round(mean_angle_err, 2),
        "avg_inference_ms": round(avg_time_ms, 3),
        "fps": round(fps, 2),
        "trainable_params": n_params,
        "checkpoint_size_mb": round(weight_size_mb, 3),
        "visualizations": saved_vis_paths,
    }
    summary_path = output_dir / "eval_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=" * 72)
    print(f"KẾT QUẢ ĐÁNH GIÁ: {args.model.upper()} | Thiết bị: {device}")
    print("=" * 72)
    if test_ds.boundary_info:
        b = test_ds.boundary_info
        print(
            f"Kiểm tra biên 07/–08/    : cặp {b['boundary_pair']} | "
            f"HSV corr = {b['center_hsv_corr']:.4f}"
        )
    print(f"Số mẫu Test              : {n_total} (thư mục {TEST_FOLDERS})")
    print(f"Độ chính xác (Rect.)     : {accuracy:.2f}% ({correct_count}/{n_total})")
    print(f"IoU trung bình           : {mean_iou:.4f}")
    print(f"Sai lệch góc trung bình  : {mean_angle_err:.2f}°")
    print(f"Thời gian suy luận TB    : {avg_time_ms:.2f} ms/ảnh ({fps:.1f} FPS)")
    print(f"Số tham số huấn luyện    : {n_params:,} ({n_params / 1e6:.4f}M)")
    print(f"Dung lượng file trọng số : {weight_size_mb:.3f} MB")
    print(f"Đã lưu {len(saved_vis_paths)} ảnh trực quan  : {', '.join(saved_vis_paths)}")
    print(f"Báo cáo JSON             : {summary_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
