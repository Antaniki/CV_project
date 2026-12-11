# Báo cáo kiểm tra PyTorch Dataset & DataLoader — Nutrition5k (RGB-only MVP)

## 1. Kiến trúc & cấu hình đã triển khai

- **Cấu hình:** `configs/dataloader.yaml`
  - Đường dẫn mặc định: `/content/drive/MyDrive/CV_project/dataset/nutrition5k/rgb` và `/content/drive/MyDrive/CV_project/dataset/nutrition5k/prepared` (hỗ trợ local cache `/content/cache/nutrition5k/rgb`).
  - Input resolution: `224 x 224`, chuẩn hóa ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
  - Augmentation (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`): **chỉ áp dụng cho `train`**; `val`/`test` resize tất định (`Resize(224, 224)`).
- **Modules tái sử dụng trong `src/data/`:**
  - `src/data/transforms.py`: `build_rgb_transforms(...)` (dùng `torchvision.transforms` khi có sẵn, kèm fallback PIL/PyTorch thuần).
  - `src/data/datasets.py`: `Nutrition5kRecognitionDataset`, `Nutrition5kRegressionDataset`, `NutritionTargetScaler`, `resolve_dish_image_path(...)`.
  - `src/data/dataloaders.py`: `create_recognition_dataloaders(...)`, `create_nutrition_dataloaders(...)`.
- **Notebook kiểm tra trên Colab:** `notebooks/04_dataloader_validation.ipynb` (9 cells, JSON & AST hợp lệ).

## 2. Thống kê tập dữ liệu & Target Scaler (fit chỉ trên `train`)

### A. Recognition (`recognition_cafe1_index.csv`, 89 classes multi-label)
- `train`: **2,260** mẫu
- `val`: **395** mẫu
- `test`: **474** mẫu
- Tensor batch: `image` shape `(B, 3, 224, 224)` (`torch.float32`), `labels` shape `(B, 89)` (`torch.float32`, giá trị `{0.0, 1.0}`).

### B. Nutrition Estimation (`nutrition_cafe1_index.csv`, 5 regression targets)
- `train`: **2,334** mẫu
- `val`: **420** mẫu
- `test`: **506** mẫu
- Tensor batch: `image` shape `(B, 3, 224, 224)` (`torch.float32`), `targets` & `raw_targets` shape `(B, 5)` (`torch.float32`).

Thống kê `NutritionTargetScaler` fit **chỉ trên tập `train`** (lưu tại `data/prepared/nutrition_target_scaler.json`):

| Target | Train Mean | Train Std |
|---|---:|---:|
| `calories` | 259.8503 | 219.8131 |
| `total_mass` | 220.7455 | 163.2405 |
| `protein` | 18.7528 | 20.4917 |
| `carbohydrate` | 19.4195 | 23.0339 |
| `fat` | 12.9664 | 13.2509 |

## 3. Kết quả Unit & Smoke Tests (`tests/test_dataloaders.py`)

Chạy `python -m unittest tests/test_dataloaders.py -v` — **5/5 tests PASSED (0.891s)**:
1. `test_split_counts_and_disjointness`: Xác nhận đúng số lượng `train`/`val`/`test` cho Recognition (2,260/395/474) và Nutrition (2,334/420/506), không trùng `dish_id` giữa các split, và scaler chuẩn hóa tập `train` về `mean ≈ 0`, `std ≈ 1`.
2. `test_recognition_batch_shape_dtype_and_multihot`: Xác nhận shape `(4, 3, 224, 224)`, `(4, 89)`, `torch.float32`, giá trị nhị phân `{0.0, 1.0}`, khớp chính xác chỉ số lớp trong `recognition_taxonomy.json`.
3. `test_nutrition_batch_shape_dtype_and_scaler_roundtrip`: Xác nhận shape `(4, 3, 224, 224)`, `(4, 5)`, lưu/nạp `nutrition_scaler.json`, và `inverse_transform_tensor` khôi phục chính xác `raw_targets`.
4. `test_missing_image_raises_file_not_found`: Xác nhận báo lỗi `FileNotFoundError` rõ ràng khi thiếu file ảnh RGB.
5. `test_train_augments_and_val_is_deterministic`: Xác nhận `val` trả về kết quả tất định còn `train` có augmentation ngẫu nhiên.
