"""Script kiểm tra tính toàn vẹn dữ liệu trong thư mục data/ (Cornell Grasping Dataset)."""

from collections import defaultdict
import math
from pathlib import Path
import sys

# Đảm bảo hiển thị tiếng Việt ổn định trên Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


DATA_DIR = Path(__file__).resolve().parent / "data"


def extract_sample_id(path: Path, suffix: str) -> str:
    """Lấy định danh mẫu dạng '<relative_dir>/<prefix>' bằng cách bỏ hậu tố."""
    rel = path.relative_to(DATA_DIR)
    name = rel.name
    prefix = name[: -len(suffix)]
    return str(rel.parent / prefix).replace("\\", "/")


def inspect_label_file(path: Path) -> dict:
    """Kiểm tra một file nhãn (*cpos.txt hoặc *cneg.txt)."""
    nan_lines = []
    invalid_lines = []
    empty_lines = []
    non_empty_count = 0

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, raw_line in enumerate(f, start=1):
            stripped = raw_line.strip()
            if not stripped:
                empty_lines.append(line_no)
                continue

            non_empty_count += 1
            tokens = stripped.split()
            has_nan = False
            has_invalid = False

            for tok in tokens:
                try:
                    val = float(tok)
                    if math.isnan(val):
                        has_nan = True
                except ValueError:
                    if tok.lower() == "nan":
                        has_nan = True
                    else:
                        has_invalid = True

            if has_nan:
                nan_lines.append(line_no)
            if has_invalid or len(tokens) != 2:
                if not has_nan:
                    invalid_lines.append((line_no, stripped))

    return {
        "non_empty_lines": non_empty_count,
        "not_divisible_by_4": (non_empty_count % 4) != 0,
        "nan_lines": nan_lines,
        "invalid_lines": invalid_lines,
        "empty_lines": empty_lines,
    }


def main() -> None:
    if not DATA_DIR.exists():
        print(f"[LỖI] Không tìm thấy thư mục: {DATA_DIR}")
        sys.exit(1)

    rgb_files = sorted(DATA_DIR.rglob("*r.png"))
    cpos_files = sorted(DATA_DIR.rglob("*cpos.txt"))
    cneg_files = sorted(DATA_DIR.rglob("*cneg.txt"))

    # Tách riêng thư mục backgrounds (nếu có) để báo cáo thiếu cặp rõ ràng
    rgb_bg = [p for p in rgb_files if "backgrounds" in p.relative_to(DATA_DIR).parts]
    rgb_main = [p for p in rgb_files if p not in set(rgb_bg)]

    rgb_all_ids = {extract_sample_id(p, "r.png"): p for p in rgb_files}
    rgb_main_ids = {extract_sample_id(p, "r.png"): p for p in rgb_main}
    cpos_ids = {extract_sample_id(p, "cpos.txt"): p for p in cpos_files}
    cneg_ids = {extract_sample_id(p, "cneg.txt"): p for p in cneg_files}

    # Kiểm tra thiếu cặp trên toàn bộ data/ (trừ backgrounds) và kiểm tra backgrounds riêng
    main_all_keys = sorted(set(rgb_main_ids) | set(cpos_ids) | set(cneg_ids))
    missing_pairs_main = defaultdict(list)
    for key in main_all_keys:
        missing = []
        if key not in rgb_main_ids:
            missing.append("r.png")
        if key not in cpos_ids:
            missing.append("cpos.txt")
        if key not in cneg_ids:
            missing.append("cneg.txt")
        if missing:
            missing_pairs_main[tuple(missing)].append(key)

    bg_without_labels = [
        extract_sample_id(p, "r.png")
        for p in rgb_bg
        if extract_sample_id(p, "r.png") not in cpos_ids
        and extract_sample_id(p, "r.png") not in cneg_ids
    ]

    # Kiểm tra nội dung tất cả file nhãn
    label_stats = {
        "cpos": {
            "files": cpos_files,
            "nan_files": [],
            "bad_mod4_files": [],
            "invalid_format_files": [],
            "empty_line_files": [],
            "total_boxes": 0,
        },
        "cneg": {
            "files": cneg_files,
            "nan_files": [],
            "bad_mod4_files": [],
            "invalid_format_files": [],
            "empty_line_files": [],
            "total_boxes": 0,
        },
    }

    for kind, info in label_stats.items():
        for path in info["files"]:
            res = inspect_label_file(path)
            rel = str(path.relative_to(DATA_DIR)).replace("\\", "/")
            if res["nan_lines"]:
                info["nan_files"].append((rel, res["nan_lines"]))
            if res["not_divisible_by_4"]:
                info["bad_mod4_files"].append((rel, res["non_empty_lines"]))
            if res["invalid_lines"]:
                info["invalid_format_files"].append((rel, res["invalid_lines"]))
            if res["empty_lines"]:
                info["empty_line_files"].append((rel, res["empty_lines"]))
            info["total_boxes"] += res["non_empty_lines"] // 4

    # In báo cáo gọn ra terminal
    print("=" * 60)
    print(f"BÁO CÁO KIỂM TRA DỮ LIỆU: {DATA_DIR}")
    print("=" * 60)

    print("\n1. THỐNG KÊ SỐ LƯỢNG FILE")
    print(f"  - Tổng ảnh RGB (*r.png)       : {len(rgb_files)} "
          f"(chính: {len(rgb_main)}, backgrounds: {len(rgb_bg)})")
    print(f"  - Tổng file nhãn (*cpos.txt)  : {len(cpos_files)} "
          f"(tổng ~{label_stats['cpos']['total_boxes']} grasp boxes)")
    print(f"  - Tổng file nhãn (*cneg.txt)  : {len(cneg_files)} "
          f"(tổng ~{label_stats['cneg']['total_boxes']} grasp boxes)")

    print("\n2. KIỂM TRA THIẾU CẶP (r.png / cpos.txt / cneg.txt)")
    if not missing_pairs_main:
        print(f"  - Trong các thư mục dữ liệu chính ({len(main_all_keys)} mẫu): OK (không thiếu cặp nào)")
    else:
        total_missing_main = sum(len(v) for v in missing_pairs_main.values())
        print(f"  - Trong các thư mục dữ liệu chính: PHÁT HIỆN {total_missing_main} mẫu thiếu cặp:")
        for missing_types, keys in sorted(missing_pairs_main.items()):
            preview = ", ".join(keys[:10])
            more = f" ... (+{len(keys) - 10} mẫu khác)" if len(keys) > 10 else ""
            print(f"    * Thiếu {', '.join(missing_types)} ({len(keys)} mẫu): {preview}{more}")

    if rgb_bg:
        print(f"  - Trong thư mục backgrounds/: {len(bg_without_labels)}/{len(rgb_bg)} ảnh RGB "
              f"không có file nhãn cpos/cneg (ảnh nền).")

    print("\n3. KIỂM TRA GIÁ TRỊ NaN TRONG FILE NHÃN")
    total_nan_files = len(label_stats["cpos"]["nan_files"]) + len(label_stats["cneg"]["nan_files"])
    if total_nan_files == 0:
        print("  - Kết quả: OK (không có file nhãn nào chứa NaN)")
    else:
        print(f"  - PHÁT HIỆN {total_nan_files} file nhãn chứa giá trị NaN "
              f"(cpos: {len(label_stats['cpos']['nan_files'])}, "
              f"cneg: {len(label_stats['cneg']['nan_files'])}):")
        for kind in ("cpos", "cneg"):
            nan_list = label_stats[kind]["nan_files"]
            if nan_list:
                print(f"    * [{kind}] {len(nan_list)} file:")
                for rel, lines in nan_list[:10]:
                    line_preview = ", ".join(map(str, lines[:8]))
                    if len(lines) > 8:
                        line_preview += f", ... (tổng {len(lines)} dòng)"
                    print(f"      - {rel}: dòng {line_preview}")
                if len(nan_list) > 10:
                    print(f"      ... (+{len(nan_list) - 10} file {kind} khác)")

    print("\n4. KIỂM TRA SỐ DÒNG KHÔNG CHIA HẾT CHO 4")
    total_bad_mod4 = (
        len(label_stats["cpos"]["bad_mod4_files"])
        + len(label_stats["cneg"]["bad_mod4_files"])
    )
    if total_bad_mod4 == 0:
        print("  - Kết quả: OK (tất cả file nhãn đều có số dòng chia hết cho 4)")
    else:
        print(f"  - PHÁT HIỆN {total_bad_mod4} file nhãn có số dòng không chia hết cho 4:")
        for kind in ("cpos", "cneg"):
            for rel, n_lines in label_stats[kind]["bad_mod4_files"][:15]:
                print(f"    * {rel}: {n_lines} dòng (dư {n_lines % 4})")
            if len(label_stats[kind]["bad_mod4_files"]) > 15:
                print(f"    ... (+{len(label_stats[kind]['bad_mod4_files']) - 15} file {kind} khác)")

    # Kiểm tra phụ: định dạng dòng bất thường hoặc dòng rỗng (nếu có)
    total_invalid = (
        len(label_stats["cpos"]["invalid_format_files"])
        + len(label_stats["cneg"]["invalid_format_files"])
    )
    total_empty = (
        len(label_stats["cpos"]["empty_line_files"])
        + len(label_stats["cneg"]["empty_line_files"])
    )
    if total_invalid > 0 or total_empty > 0:
        print("\n5. CẢNH BÁO ĐỊNH DẠNG KHÁC")
        if total_invalid > 0:
            print(f"  - File có dòng không phải cặp số (x y): {total_invalid} file")
        if total_empty > 0:
            print(f"  - File có dòng trống xen giữa/cuối file: {total_empty} file")

    print("=" * 60)


if __name__ == "__main__":
    main()
