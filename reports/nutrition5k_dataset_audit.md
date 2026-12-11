# Báo cáo Dataset Audit — Nutrition5k (RGB-only MVP)

- **Thời điểm tạo báo cáo (UTC):** `2026-12-11T13:11:19Z`
- **Nguồn manifest:** `C:\Users\Asus\.gemini\antigravity\brain\3304a2e7-f4b9-4ed8-8cf1-419309234789\scratch\n5k_test\manifests\nutrition5k_rgb_manifest.csv`
- **Tổng số dòng manifest:** **5,006**
- **Tổng số ảnh RGB hợp lệ (đọc được):** **3,490**

---

## 1. Thống kê số lượng mẫu theo Cafe và Split

| Cafe | Split | Tổng metadata | Có overhead RGB | RGB hợp lệ | Thiếu RGB |
|---|---|---:|---:|---:|---:|
| `cafe1` | `test` | 709 | 507 | 507 | 202 |
| `cafe1` | `train` | 4,059 | 2,755 | 2,755 | 1,304 |
| `cafe2` | `unassigned` | 238 | 228 | 228 | 10 |

> **Lưu ý:** Toàn bộ **228 ảnh overhead của Cafe 2** nằm ở trạng thái `unassigned` (không thuộc `rgb_train_ids.txt` hay `rgb_test_ids.txt`). Theo quy tắc dự án, **không gộp Cafe 2 vào train/validation**.

---

## 2. Kiểm tra nhãn dinh dưỡng (`calories`, `total_mass`, `protein`, `carbohydrate`, `fat`)

### 2.1. Giá trị thiếu, bằng 0 và âm

| Trường dinh dưỡng | Thiếu (NaN) | Giá trị = 0 (toàn bộ 5,006) | Giá trị = 0 (3,490 RGB hợp lệ) | Giá trị < 0 |
|---|---:|---:|---:|---:|
| `calories` | 0 | 240 | 230 | 0 |
| `total_mass` | 0 | 0 | 0 | 0 |
| `protein` | 0 | 240 | 230 | 0 |
| `carbohydrate` | 0 | 306 | 241 | 0 |
| `fat` | 0 | 271 | 241 | 0 |

### 2.2. Thống kê phân phối trên tập Cafe 1 RGB hợp lệ (`calories > 0`, `total_mass > 0`)

| Trường | Count | Min | Median | Mean | Std | P95 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `calories` | 3,260 | 1.15 | 209.2858 | 255.1692 | 219.6141 | 646.8387 | 3943.3252 |
| `total_mass` | 3,260 | 5.0 | 177.0 | 215.0853 | 161.4876 | 500.05 | 3051.0 |
| `protein` | 3,260 | 0.072 | 11.5172 | 18.0155 | 20.0457 | 55.195 | 147.4918 |
| `carbohydrate` | 3,260 | 0.0 | 15.3612 | 19.398 | 21.6065 | 51.3745 | 844.5686 |
| `fat` | 3,260 | 0.0 | 8.8689 | 12.7354 | 13.5269 | 39.197 | 106.343 |

### 2.3. Đối chiếu tổng dinh dưỡng cấp món ăn vs tổng thành phần nguyên liệu

- Số món có sai lệch `|dish - sum(ingr)| > 1.0` theo cafe: `{'cafe1': 268, 'cafe2': 238}`
- Số món có `dish_calories == 0` nhưng `sum(ingr_calories) > 0` theo cafe: `{'cafe2': 238}`

> **Phát hiện quan trọng:** Trong `dish_metadata_cafe2.csv`, nhiều bản ghi có nhãn cấp món ăn (`calories`, `fat`, `carbohydrate`, `protein`) bằng `0.0` dù các cột thành phần nguyên liệu phía sau có giá trị dinh dưỡng khác 0. Không dùng trực tiếp các nhãn cấp món ăn bằng 0 của Cafe 2 cho bài toán hồi quy dinh dưỡng.

---

## 3. Phân tích phân bố Ingredient

- Số tên nguyên liệu gốc duy nhất (raw): **249**
- Số tên nguyên liệu sau chuẩn hóa (`lowercase + trim + collapse spaces`): **249**
- Số mã `ingr_id` duy nhất xuất hiện trong dish metadata: **256**
- Số lớp được gộp nhờ chuẩn hóa chuỗi: **0**
- Số món có `num_ingredients == 0`: **0** (trong RGB hợp lệ: **0**)
- Số nguyên liệu/món trên Cafe 1 RGB hợp lệ: min = `1.0`, median = `4.0`, mean = `7.3133`, max = `34.0`

### Độ phủ theo ngưỡng tần suất trên Cafe 1 RGB Train

- Xuất hiện `>= 100` món: **66** lớp
- Xuất hiện `>= 50` món: **86** lớp
- Xuất hiện `>= 20` món: **133** lớp
- Xuất hiện `>= 10` món: **158** lớp
- Xuất hiện `>= 5` món: **174** lớp
- Xuất hiện đồng thời ở cả train và test (`>= 1` mẫu mỗi tập): **156** lớp

### Top 15 nguyên liệu phổ biến nhất (toàn bộ dataset)

| # | Nguyên liệu (normalized) | Tổng số món | Cafe1 RGB Train | Cafe1 RGB Test | Cafe2 RGB |
|---:|---|---:|---:|---:|---:|
| 1 | `olive oil` | 1,734 | 1,338 | 223 | 78 |
| 2 | `salt` | 1,515 | 1,182 | 197 | 81 |
| 3 | `garlic` | 1,012 | 813 | 134 | 29 |
| 4 | `vinegar` | 752 | 592 | 121 | 14 |
| 5 | `pepper` | 752 | 626 | 97 | 5 |
| 6 | `onions` | 749 | 586 | 100 | 35 |
| 7 | `lemon juice` | 613 | 491 | 81 | 23 |
| 8 | `broccoli` | 546 | 350 | 48 | 20 |
| 9 | `carrot` | 526 | 367 | 65 | 15 |
| 10 | `arugula` | 524 | 427 | 79 | 8 |
| 11 | `parsley` | 523 | 411 | 82 | 10 |
| 12 | `cherry tomatoes` | 503 | 416 | 65 | 2 |
| 13 | `spinach (raw)` | 460 | 360 | 77 | 9 |
| 14 | `cucumbers` | 424 | 283 | 46 | 14 |
| 15 | `shallots` | 420 | 346 | 56 | 8 |

---

## 4. Kiểm tra trùng lặp, bất thường và nguy cơ Data Leakage

- Trùng `dish_id` trong manifest: **0**
- Trùng `image_path` trong manifest: **0**
- Số món có mật độ năng lượng bất thường (`calories / total_mass > 9.5 kcal/g`): **4**
- Trùng `dish_id` giữa `train` và `test`: **0**

> **Lưu ý chống rò rỉ dữ liệu:** Official split (`rgb_train_ids.txt`, `rgb_test_ids.txt`) đã giữ các lần quét tăng dần (incremental scans) của cùng một đĩa trong cùng một split. Khi tách tập `validation` từ `rgb_train_ids` ở bước tiếp theo, cần nhóm các `dish_id` cùng chuỗi quét/thời gian gần nhau thay vì random split ngẫu nhiên theo ảnh.

---

## 5. Số mẫu thực tế khả dụng cho từng nhiệm vụ

| Nhiệm vụ | Cafe 1 Train | Cafe 1 Test | Tổng Cafe 1 khả dụng | Ghi chú |
|---|---:|---:|---:|---|
| **Food/Ingredient Recognition** | 2,755 | 507 | 3,262 | RGB hợp lệ + có `>= 1` ingredient; Cafe 2 (228) giữ riêng ngoài train/val |
| **Nutrition Estimation** | 2,754 | 506 | 3,260 | RGB hợp lệ + đủ 5 nhãn & `calories > 0`, `total_mass > 0`; Cafe 2 có nhãn tổng = 0 ở nhiều mẫu |
| **Food Semantic Segmentation** | 0 (chưa có mask) | 0 (chưa có mask) | 0 (chưa có mask) | Dataset không có pixel-level mask; có 2,755 ảnh train & 507 ảnh test sẵn sàng để chọn subset annotate |
