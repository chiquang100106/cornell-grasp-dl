# Đặc tả Kỹ thuật Dự án: Robotic Grasp Detection (Cornell Dataset)

Tài liệu này tổng hợp toàn bộ kết quả khám phá dữ liệu (EDA) và yêu cầu kỹ thuật để triển khai pipeline huấn luyện, đánh giá và so sánh 2 mô hình Deep Learning (**GG-CNN** vs. **GR-ConvNet**) trên bộ dữ liệu Cornell Grasping Dataset.

---

## 1. Tổng quan bài toán & Phạm vi
- **Bài toán:** Dự đoán tư thế gắp 2D cho tay gắp song song 2 ngàm (parallel-plate gripper) theo hướng **Pixel-wise Heatmap** (Encoder–Decoder).
- **Đầu vào:** Chỉ sử dụng **ảnh màu RGB (3 kênh)** kích thước đầu vào mạng là $300 \times 300$ (không dùng kênh Depth).
- **Cặp mô hình so sánh:**
  1. **GG-CNN** (~66K tham số — siêu nhẹ, tối ưu tốc độ).
  2. **GR-ConvNet** (~1.9M tham số — có BatchNorm và 5 Residual Blocks, tối ưu độ chính xác).

---

## 2. Dữ liệu & Quy tắc làm sạch (Kết quả EDA)
- **Nguồn dữ liệu:** Thư mục `data/`, **chỉ đọc 885 mẫu chính trong các thư mục `01/` đến `10/`**.
- **Loại trừ:** Bỏ qua hoàn toàn thư mục `backgrounds/` (11 ảnh nền không có nhãn).
- **Xử lý lỗi `NaN`:**
  - Phát hiện duy nhất 1 file lỗi là `pcd0165cpos.txt` (chứa `NaN` tại dòng 9 và dòng 12, thuộc khung gắp thứ 3).
  - **Quy tắc:** Khi đọc file `*cpos.txt`, lọc bỏ đúng cụm 4 dòng chứa `NaN`, **không xóa ảnh `pcd0165`**, vẫn giữ lại các khung gắp hợp lệ khác trong ảnh.
- **Nhãn sử dụng:** Chỉ dùng `*cpos.txt` (tổng cộng 5.110 khung hợp lệ, trung bình 5,77 khung/ảnh). Không sử dụng `*cneg.txt` trong quá trình huấn luyện.

---

## 3. Quy ước hình học & Hệ tọa độ
Mỗi cụm 4 dòng liên tiếp trong `*cpos.txt` biểu diễn 4 đỉnh `1 → 2 → 3 → 4` theo hệ tọa độ ảnh `(x = cột, y = hàng)`:
- **Độ mở ngàm kẹp (`width`, $w$):** Độ dài cạnh `1–2` (và `3–4`). Trung bình $49.7\text{ px}$.
  - Hằng số chuẩn hóa: `MAX_WIDTH = 150.0` (đưa $W$ về khoảng $[0, 1]$ bằng $\min(w / 150.0, 1.0)$).
- **Độ dày má kẹp (`height`, $h$):** Độ dài cạnh `2–3` (và `4–1`). Trung bình $29.2\text{ px}$.
- **Tâm khung gắp $(x_c, y_c)$:** Trung bình tọa độ 4 đỉnh.
- **Góc xoay end-effector ($\theta$):**
  - Tính từ vector cạnh `1–2`: $\theta = \text{atan2}(y_2 - y_1, x_2 - x_1)$, quy đổi về khoảng $[-\pi/2, \pi/2]$ (tức $[-90^\circ, +90^\circ]$).
  - Mã hóa thành 2 thành phần liên tục: $\cos(2\theta)$ và $\sin(2\theta)$ để tránh đứt gãy tại biên $\pm 90^\circ$.

---

## 4. Chiến lược chia tập dữ liệu (Data Split)
- **Kịch bản chính — Object-wise Split (OW):**
  - Do dữ liệu được đánh số tuần tự theo từng cụm vật thể, chia theo thư mục: **`01/`–`08/` làm tập Train (~80%)** và **`09/`–`10/` làm tập Test (~20%)**.
  - Lưu ý: Kiểm tra nhanh điểm ranh giới giữa ảnh cuối `08/` và ảnh đầu `09/` để đảm bảo không cắt ngang cùng một vật thể.
  - Có thể tách 10–15% cụm vật thể cuối của tập Train làm tập Validation để chọn checkpoint tốt nhất.
- **Kịch bản bổ sung (tùy chọn nếu còn thời gian):** Image-wise Split (IW) 80/20 ngẫu nhiên để so sánh độ tổng quát hóa giữa IW và OW.

---

## 5. Tiền xử lý & Data Augmentation
- **Cắt ảnh (Center Crop):**
  - Tâm phân bố toàn bộ khung `cpos` nằm tại `(Mean X = 302.0, Mean Y = 273.0)` trên ảnh gốc $640 \times 480$.
  - Cắt vùng trung tâm kích thước **$300 \times 300$** quanh tâm `(302, 273)` (kích thước 300 chia hết cho cả tỷ lệ nén 12 của GG-CNN và 4 của GR-ConvNet).
- **Data Augmentation (chỉ áp dụng cho tập Train, biến đổi đồng thời ảnh RGB và tọa độ 4 đỉnh):**
  - **Random Rotation ($0^\circ \text{–} 360^\circ$):** Bắt buộc để khắc phục tình trạng mất cân bằng góc xoay (dữ liệu gốc tập trung dày ở $0^\circ$ và $\pm 90^\circ$).
  - **Random Translation (Crop Shift):** Dịch chuyển tâm cắt ngẫu nhiên trong khoảng $\pm 40\text{ px}$ để tránh mô hình học vẹt vị trí giữa ảnh.
  - **Random Zoom:** Phóng to/thu nhỏ nhẹ trong khoảng tỷ lệ $[0.8, 1.2]$.
- **Chuẩn hóa ảnh RGB:** Đưa giá trị pixel về $[0, 1]$ (hoặc chuẩn hóa theo mean/std của tập Train).

---

## 6. Tạo 4 bản đồ nhãn Ground Truth ($300 \times 300$)
Khởi tạo 4 ma trận toàn số `0` kích thước $300 \times 300$: `Q`, `cos`, `sin`, `W`.
Với từng khung `cpos` hợp lệ trong ảnh (sau khi đã crop/augment):
1. Thu nhỏ chiều rộng `width` của khung về **$1/3$ ở vùng trung tâm** (giữ nguyên tâm, góc xoay và `height`).
2. Dùng `cv2.fillPoly` tô vùng đa giác $1/3$ này lên cả 4 bản đồ:
   - `Q`: gán `1.0`
   - `cos`: gán $\cos(2\theta)$
   - `sin`: gán $\sin(2\theta)$
   - `W`: gán $\min(w / 150.0, 1.0)$
*(Nếu các vùng $1/3$ giao nhau, cho phép khung vẽ sau ghi đè).*

---

## 7. Kiến trúc 2 mô hình & Cấu hình huấn luyện

### Mô hình 1: GG-CNN (~66K params)
- **Encoder:** 3 lớp `Conv2d` + ReLU: `(3→32, k=9, s=3)` → `(32→16, k=5, s=2)` → `(16→8, k=3, s=2)` (nén $1/12$, xuống $25 \times 25$).
- **Decoder:** 3 lớp `ConvTranspose2d` + ReLU đối xứng ngược lại về $300 \times 300$.
- **Heads:** 4 lớp `Conv2d(32→1, k=2)` xuất ra 4 bản đồ $(\hat{Q}, \widehat{\cos 2\theta}, \widehat{\sin 2\theta}, \hat{W})$.

### Mô hình 2: GR-ConvNet (~1.9M params)
- **Encoder:** 3 lớp `Conv2d + BatchNorm + ReLU`: `(3→32, k=9, s=1)` → `(32→64, k=4, s=2)` → `(64→128, k=4, s=2)` (nén $1/4$, xuống $75 \times 75$).
- **Bottleneck:** 5 khối **Residual Blocks** (`Conv 3×3 + BN + ReLU + Conv 3×3 + BN` + skip connection) giữ nguyên 128 kênh và kích thước $75 \times 75$.
- **Decoder:** 2 lớp `ConvTranspose2d + BN + ReLU` (`128→64, k=4, s=2` → `64→32, k=4, s=2`) + 1 lớp `ConvTranspose2d(32→32, k=9, s=1)`.
- **Heads:** 4 lớp `Conv2d(32→1, k=2)` xuất ra 4 bản đồ đầu ra.

### Cấu hình huấn luyện chung (đảm bảo công bằng khi so sánh)
- **Hàm mất mát (Loss):** Tổng `SmoothL1Loss` trên cả 4 bản đồ:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_Q + \mathcal{L}_{\cos} + \mathcal{L}_{\sin} + \mathcal{L}_W$$
- **Optimizer:** `Adam` (`lr = 1e-3`, `weight_decay = 1e-4`).
- **Scheduler:** `CosineAnnealingLR` hoặc `StepLR`.
- **Batch size & Epochs:** Batch size 16 hoặc 32; 50–100 epochs (lưu best checkpoint theo độ chính xác trên tập Validation).

---

## 8. Suy luận (Inference) & Tiêu chí đánh giá

### Hậu xử lý (Post-processing)
1. Làm mượt bản đồ $\hat{Q}$ bằng bộ lọc Gaussian Blur (`sigma = 2.0`).
2. Tìm tọa độ pixel có giá trị lớn nhất: $(x^*, y^*) = \arg\max(\hat{Q})$.
3. Đọc giá trị tại $(x^*, y^*)$ trên 3 bản đồ còn lại và quy đổi ngược:
   - $\theta = \frac{1}{2}\text{atan2}(\widehat{\sin 2\theta}, \widehat{\cos 2\theta})$
   - $w = \hat{W} \times 150.0$
   - $h = w / 2$ (hoặc cố định $30.0\text{ px}$).

### Tiêu chí đánh giá & So sánh 2 mô hình
1. **Độ chính xác — Rectangle Metric (%):** Một dự đoán đúng khi khớp với **ít nhất 1** khung `cpos` của ảnh đó thỏa mãn đồng thời:
   - Sai lệch góc xoay $\le 30^\circ$.
   - Độ chồng lấp **Jaccard Index (IoU) $\ge 0.25$** giữa hai hình chữ nhật xoay (tính bằng thư viện `shapely`).
2. **Tốc độ suy luận:** Thời gian chạy trung bình (ms/ảnh) và FPS (chỉ đo phần forward + post-processing).
3. **Độ phức tạp:** Tổng số tham số (Parameters) và dung lượng file trọng số (MB).
4. **Trực quan hóa:** Xuất ảnh ghép gồm ảnh RGB có vẽ khung gắp dự đoán (2 màu: ngàm kẹp xanh dương, độ mở đỏ) kèm 3 bản đồ nhiệt ($Q$, $\theta$, $W$) để đưa vào báo cáo.