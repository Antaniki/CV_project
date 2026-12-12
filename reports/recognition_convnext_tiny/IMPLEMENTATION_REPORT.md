# Báo cáo triển khai ConvNeXt-Tiny cho Food Ingredient Recognition

## 1. Các file mới và file đã sửa

### File mới
- `configs/recognition_convnext_tiny.yaml` — Cấu hình độc lập cho thí nghiệm ConvNeXt-Tiny.
- `src/recognition/trainer_convnext.py` — Pipeline huấn luyện, gradient clipping, AMP, T4-safe gradient accumulation, resume, threshold ablation trên validation, tính mAP, và đánh giá test một lần.
- `src/evaluation/compare_recognition_three_way.py` — Module so sánh độc lập 3 mô hình (`EfficientNet-B0`, `EfficientNet-B2`, `ConvNeXt-Tiny`) trên cùng val/test split và cùng quy trình threshold tuning.
- `notebooks/10_recognition_convnext_tiny.ipynb` — Notebook huấn luyện & đánh giá gồm 12 phần, tương thích Google Colab.
- `tests/test_recognition_convnext_tiny.py` — Unit tests và smoke test cho ConvNeXt-Tiny và three-way comparison.
- `reports/recognition_convnext_tiny/IMPLEMENTATION_REPORT.md` — Báo cáo này.

### File đã sửa
- `src/recognition/model.py` — Bổ sung `build_convnext_tiny_backbone` và `ConvNeXtTinyRecognition` (yêu cầu `timm`, không sử dụng fallback backbone).

## 2. Kiến trúc và Pretrained Weights
- **Architecture:** `ConvNeXtTinyRecognition` (classification head: `Dropout(0.2) -> Linear(feat_dim, 89)`).
- **Backbone:** `convnext_tiny` từ `timm` (`num_classes=0, global_pool="avg"`), pretrained ImageNet khi bắt đầu train mới (`pretrained=True`), tự động đặt `pretrained=False` khi resume từ checkpoint.
- **No silent fallback:** Nếu thiếu `timm` hoặc không khởi tạo được backbone, hàm `build_convnext_tiny_backbone` sẽ raise `ImportError` / `RuntimeError` rõ ràng.
- **Checkpoint metadata:** Lưu đầy đủ `architecture_name`, `backbone_name`, `backbone_source`, `num_classes`, `class_mapping`, `taxonomy_reference`, `image_size`, `preprocessing`, `training_config`, `model_config` trong `extra` và `config`.

## 3. Training Configuration (`configs/recognition_convnext_tiny.yaml`)
- **Taxonomy & Splits:** Giữ nguyên 89 classes và `train/val/test` splits từ `data/prepared/`.
- **Input resolution & Preprocessing:** `224x224` (giống baseline EfficientNet-B0), ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`.
- **Loss function:** `BCEWithLogitsLoss` (`loss_type: "bce"`, `use_pos_weight: false`, nhất quán với baseline EfficientNet-B0).
- **Optimizer & Scheduler:** `AdamW` (`lr=1.5e-4`, `weight_decay=1e-4`), `CosineAnnealingLR` (`epochs=20`), `grad_clip_norm=1.0`, `early_stopping_patience=5`.
- **Batch size & AMP:** `effective_batch_size=32`, tự động dùng `micro_batch_size=16` và `grad_accum_steps=2` khi GPU có VRAM <= 16.5 GB (như Colab T4), bật AMP (`bfloat16`/`float16`).

## 4. Checkpoint và Output Paths
- **Checkpoints:** `checkpoints/recognition_convnext_tiny/best.pt` và `latest.pt`.
- **Reports:** `reports/recognition_convnext_tiny/` (`history.csv`, `history.json`, `val_threshold_ablation.csv`, `selected_thresholds.json`, `val_metrics.json`, `test_metrics.json`, `per_class_metrics.csv`, `training_summary.json`, `config_used.yaml`, `runtime_env.json`, `training_curves.png`, và `comparison/`).

## 5. Cách chạy Notebook
1. Mở `notebooks/10_recognition_convnext_tiny.ipynb` trên Google Colab (GPU T4/L4/A100).
2. Chạy Phần 1–5 để setup `timm`, mount Google Drive (nếu chưa mount), nạp DataLoader và kiểm tra kiến trúc `ConvNeXtTinyRecognition`.
3. Tại Phần 6, đổi `RUN_TRAINING = True` (và giữ `RESUME_PATH` nếu resume từ `latest.pt`) để bắt đầu huấn luyện.
4. Chạy tiếp Phần 8–12 để nạp `best.pt`, chạy threshold ablation trên `val`, đánh giá `test` một lần duy nhất, so sánh 3 mô hình và xuất toàn bộ báo cáo.

## 6. Kết quả Unit Tests & Smoke Test
- `python -m unittest tests/test_recognition_convnext_tiny.py -v`: **4/4 tests pass** (kiểm tra chặn fallback khi thiếu `timm`, output shape `[B, 89]`, sigmoid trong `[0, 1]`, BCE backward, tính mAP an toàn, smoke test 1 epoch + lưu metadata + resume epoch 2 với `pretrained=False`, và tương thích `run_three_way_recognition_comparison`).
- `python -m unittest discover -s tests -q`: **29/29 tests pass** (tổng hợp toàn bộ test suite hiện có).
- Notebook JSON & AST check trên `notebooks/10_recognition_convnext_tiny.ipynb`: hợp lệ `nbformat 4`, `23` cells (`11` code cells), parse `ast.parse` sạch 100%.

## 7. Vấn đề còn tồn tại & Lưu ý
- Môi trường Windows local hiện tại không cài `timm` và `torchvision` và không có GPU CUDA, nên việc kiểm tra khởi tạo pretrained weights thực tế từ `timm` và chạy full training 20 epochs cần thực hiện trên Google Colab (hoặc máy có `timm` + GPU).
- Chưa chạy toàn bộ quá trình huấn luyện ConvNeXt-Tiny (đang chờ xác nhận từ người dùng).

## 8. Xác nhận giữ nguyên Baseline
- Các checkpoint hiện có (`checkpoints/recognition_effb0/*`, `checkpoints/recognition_effb2/*`, `checkpoints/nutrition_effb0/*`) và toàn bộ báo cáo cũ (`reports/recognition_comparison/*`, v.v.) cùng các notebook `01`–`08` đều được giữ nguyên, không bị sửa đổi hay ghi đè.
