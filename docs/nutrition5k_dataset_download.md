# Tài liệu xác minh nguồn dữ liệu Nutrition5k (RGB-only MVP)

## 1. Nguồn dữ liệu chính thức đã xác minh

- **Repository chính thức:** `https://github.com/google-research-datasets/Nutrition5k`
- **Google Cloud Storage Bucket:** `gs://nutrition5k_dataset` (public, không cần API key / credentials)
- **Public HTTPS Base URL:** `https://storage.googleapis.com/nutrition5k_dataset`
- **GCS JSON API (liệt kê object & metadata `size`, `md5Hash`):** `https://storage.googleapis.com/storage/v1/b/nutrition5k_dataset/o`

### Cấu trúc thư mục thực tế trên GCS (`nutrition5k_dataset/`)

- `nutrition5k_dataset/README`
- `nutrition5k_dataset/metadata/`
  - `dish_metadata_cafe1.csv` (2,206,282 bytes)
  - `dish_metadata_cafe2.csv` (101,817 bytes)
  - `ingredients_metadata.csv` (21,540 bytes)
- `nutrition5k_dataset/dish_ids/`
  - `README`
  - `dish_ids_all.txt` (5,006 IDs)
  - `dish_ids_cafe1.txt` (4,768 IDs)
  - `dish_ids_cafe2.txt` (238 IDs)
  - `splits/rgb_train_ids.txt` (4,059 IDs)
  - `splits/rgb_test_ids.txt` (709 IDs)
  - `splits/depth_train_ids.txt`
  - `splits/depth_test_ids.txt`
- `nutrition5k_dataset/imagery/realsense_overhead/<dish_id>/`
  - `rgb.png` (**tải trong MVP** — 3,490 ảnh, tổng ~1.354 GB / 1,386.8 MB)
  - `depth_raw.png` (loại trừ trong MVP)
  - `depth_color.png` (loại trừ trong MVP)
- `nutrition5k_dataset/imagery/side_angles/` (video quay góc nghiêng — loại trừ trong MVP)
- `nutrition5k_dataset.tar.gz` (181.4 GB — không tải)

## 2. Sai khác phát hiện giữa README và dữ liệu thực tế

1. **Tên file ingredient metadata:** README ghi `ingredient_metadata.csv` (số ít), nhưng trên GCS thực tế là `ingredients_metadata.csv` (số nhiều).
2. **Schema `dish_metadata_cafe1.csv` và `dish_metadata_cafe2.csv`:**
   - **Không có header row.**
   - **Không có cột `num_ingrs`** như README mô tả.
   - Thực tế mỗi dòng gồm **6 cột cấp món ăn** (`dish_id, total_calories, total_mass, total_fat, total_carb, total_protein`), theo sau là các bộ lặp **7 cột cho mỗi nguyên liệu** (`ingr_id, ingr_name, ingr_grams, ingr_calories, ingr_fat, ingr_carb, ingr_protein`).
3. **Giá trị 0 ở cấp món ăn trong Cafe 2:** Một số dòng trong `dish_metadata_cafe2.csv` có `total_calories = 0.0`, `total_fat = 0.0`, `total_carb = 0.0`, `total_protein = 0.0` dù các cột nguyên liệu phía sau có giá trị dinh dưỡng khác 0. Cần kiểm tra kỹ trong bước Dataset Audit.

## 3. Kiến trúc lưu trữ trên Google Drive

Thư mục lưu trữ lâu dài trên Google Drive (mount tại `/content/drive`):

```text
/content/drive/MyDrive/CV_project/
├── dataset/
│   └── nutrition5k/
│       ├── rgb/
│       │   └── <dish_id>/
│       │       └── rgb.png
│       ├── metadata/
│       │   ├── dish_metadata_cafe1.csv
│       │   ├── dish_metadata_cafe2.csv
│       │   └── ingredients_metadata.csv
│       ├── splits/
│       │   ├── dish_ids_README.txt
│       │   ├── dish_ids_all.txt
│       │   ├── dish_ids_cafe1.txt
│       │   ├── dish_ids_cafe2.txt
│       │   ├── rgb_train_ids.txt
│       │   ├── rgb_test_ids.txt
│       │   ├── depth_train_ids.txt
│       │   └── depth_test_ids.txt
│       ├── manifests/
│       │   └── nutrition5k_rgb_manifest.csv
│       └── download_logs/
│           ├── metadata_and_splits_<timestamp>.json
│           └── rgb_overhead_<timestamp>.json
├── annotations/
├── checkpoints/
├── logs/
└── reports/
```

Thư mục repository trên Colab runtime: `/content/CV_project`.
Thư mục tạm trên Colab runtime: `/content/cache` (và `/content/cache/nutrition5k`).

## 4. Số liệu đối chiếu split & tránh rò rỉ dữ liệu (Data Leakage)

Kết quả đối chiếu trực tiếp trên GCS bucket:
- `dish_ids_all.txt`: **5,006** dishes (`cafe1`: 4,768; `cafe2`: 238).
- `rgb_train_ids.txt`: **4,059** dishes; `rgb_test_ids.txt`: **709** dishes (tổng 4,768 = toàn bộ Cafe 1).
- Tổng số ảnh `realsense_overhead/*/rgb.png`: **3,490** ảnh:
  - Thuộc `rgb_train_ids.txt`: **2,755** ảnh.
  - Thuộc `rgb_test_ids.txt`: **507** ảnh.
  - Ngoài `rgb_train`/`rgb_test`: **228** ảnh (đều thuộc Cafe 2).
- **Quy tắc chống leakage cho giai đoạn sau:**
  - Tuyệt đối không chia ngẫu nhiên ở cấp độ ảnh.
  - Giữ nguyên `rgb_test_ids.txt` làm tập test cố định; chỉ tách validation từ `rgb_train_ids.txt` theo nhóm incremental scan / plate sequence.
  - Cafe 2 (228 ảnh overhead) không nằm trong official split của paper; cần quyết định rõ trong Dataset Audit (dùng làm external evaluation hoặc loại khỏi benchmark chuẩn Cafe 1).

## 5. Vấn đề mở cần xử lý ở giai đoạn Dataset Audit (`02_dataset_audit.ipynb`)

1. Kiểm tra nguyên nhân một số dòng `dish_metadata_cafe2.csv` có `total_calories/fat/carb/protein = 0` nhưng thành phần nguyên liệu khác 0.
2. Xác định các `dish_id` có trong `dish_ids_cafe1.txt` (1,506 món) nhưng không có ảnh `realsense_overhead/*/rgb.png` (chỉ có video `side_angles/`).
3. Phân nhóm các `dish_id` thuộc cùng một chuỗi incremental scan trước khi tách `val` từ `rgb_train_ids.txt`.
4. Kiểm tra và chuẩn hóa danh sách tên nguyên liệu từ `ingredient_information` để thiết kế taxonomy multi-label cho Module Recognition.
