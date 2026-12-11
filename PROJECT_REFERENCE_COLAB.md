# FoodVision --- Computer Vision Project Reference

> **Mục đích tài liệu:** Đây là tài liệu định hướng kiến trúc và quy ước
> triển khai cho AI coding agent. Agent cần đọc tài liệu này trước khi
> tạo/sửa code để giữ đúng phạm vi, dữ liệu, kiến trúc và thứ tự ưu tiên
> của đồ án.

## 1. Tổng quan đồ án

### 1.1. Tên đề tài

**FoodVision: Food Recognition, Semantic Segmentation and Calorie
Estimation using Nutrition5k**

### 1.2. Mục tiêu

Xây dựng một hệ thống computer vision phân tích ảnh món ăn, gồm ba nhiệm
vụ:

1.  **Food/Ingredient Recognition:** nhận diện các thành phần/nguyên
    liệu xuất hiện trong món ăn.
2.  **Food Semantic Segmentation:** phân đoạn ảnh theo vùng nguyên
    liệu/thành phần thực phẩm.
3.  **Nutrition Estimation:** ước tính calories và các chỉ số dinh dưỡng
    từ ảnh món ăn.

Dataset chính: **Nutrition5k**.

Môi trường triển khai hiện tại: **Google Colab Pro**, sử dụng Python và
PyTorch. Google Drive dùng cho lưu trữ lâu dài; ổ đĩa cục bộ của Colab dùng
làm cache trong phiên chạy.

### 1.3. Nguyên tắc thiết kế

-   Xây dựng từng nhiệm vụ thành module độc lập, có thể train/evaluate
    riêng.
-   Ưu tiên hoàn thiện pipeline RGB trước.
-   Dùng pretrained weights khi phù hợp; ghi rõ nguồn và cấu hình
    pretrained.
-   Có baseline đơn giản trước khi thử kiến trúc phức tạp.
-   Không giả định dataset có annotation mà thực tế không cung cấp.
-   Không dùng test set để tuning hoặc lựa chọn mô hình.
-   Mọi kết quả phải tái lập được: lưu seed, split, config, checkpoint
    và metrics.
-   Chỉ tích hợp các nhánh sau khi từng nhánh đã có kết quả đánh giá độc
    lập.

------------------------------------------------------------------------

## 2. Dataset: Nutrition5k

### 2.1. Dữ liệu và supervision

Nutrition5k cung cấp dữ liệu món ăn với thông tin dinh dưỡng chi tiết.
Theo paper gốc, dataset có 5.066 dish/unique scan records trong thống kê
mô tả; mỗi scan có thể bao gồm:

-   Ảnh RGB và video từ nhiều góc.
-   Ảnh RGB-D nhìn từ trên xuống.
-   Thông tin ingredient/item được thêm vào đĩa.
-   Khối lượng tăng thêm theo từng lần thêm item.
-   Ground-truth dinh dưỡng được tính từ thành phần và khối lượng, gồm
    calories, mass, fat, carbohydrates và protein.

Paper mô tả trung bình khoảng 5,7 ingredients mỗi đĩa và tối đa 35
ingredients trong một số đĩa. Cần xác minh lại số lượng record thực tế
sau khi tải và giải nén dataset, vì các con số có thể khác nhau tùy cách
đếm scan, dish và file ảnh.

### 2.2. Những gì dataset KHÔNG trực tiếp cung cấp

Nutrition5k **không cung cấp pixel-level semantic segmentation masks cho
từng ingredient** như một bộ segmentation được annotate sẵn.

Do đó: - Ingredient labels có thể được khai thác từ metadata để tạo nhãn
recognition, sau khi kiểm tra schema và chuẩn hóa tên. - Segmentation
cần tự annotate một subset ảnh hoặc tìm nguồn mask bổ sung có taxonomy
tương thích. - Không được gán nhãn mask giả từ ingredient list.
Ingredient list chỉ cho biết thành phần có mặt, không cho biết pixel nào
thuộc thành phần đó. - Không được coi dish-level nutrition total là nhãn
dinh dưỡng của từng ingredient riêng lẻ.

### 2.3. Data split và tránh leakage

Nutrition5k có quy trình incremental scanning: một đĩa có thể được scan
nhiều lần khi lần lượt thêm nguyên liệu. Paper gốc giữ các scan thuộc
cùng incremental sequence trong cùng một split.

Quy tắc bắt buộc: - Chia train/validation/test theo
group/plate/incremental scan, không random split từng ảnh độc lập. - Các
ảnh của cùng một đĩa hoặc cùng incremental sequence không được xuất hiện
ở nhiều split. - Lưu danh sách ID của từng split ra file để mọi model
dùng chung. - Nếu dùng split có sẵn của dataset, cần xác minh mapping ID
và giữ đúng grouping trong quá trình tạo manifest.

### 2.4. Dataset audit trước khi train

AI agent phải tạo bước kiểm tra dữ liệu trước khi xây model:

1.  Liệt kê cấu trúc thư mục và file metadata.
2.  Đếm số dish, scan, ảnh RGB, depth image và record dinh dưỡng.
3.  Kiểm tra missing/corrupt files.
4.  Kiểm tra phân phối calories, mass, protein, carbs, fat.
5.  Thống kê ingredient names và tần suất.
6.  Kiểm tra các scan/ảnh có quan hệ incremental.
7.  Tạo manifest CSV/JSON thống nhất, có dish/group ID và đường dẫn
    file.
8.  Hiển thị một số sample RGB, depth và metadata để xác minh bằng mắt.

Không hard-code đường dẫn dataset theo Kaggle. Dùng cấu hình đường dẫn
có thể thay đổi giữa Google Drive và ổ đĩa cục bộ `/content/` của Colab.

------------------------------------------------------------------------

## 3. Kiến trúc tổng thể

Hệ thống gồm ba nhánh chính:

``` text
                         ┌──────────────────────────┐
                         │     Nutrition5k RGB      │
                         │       Food Image         │
                         └────────────┬─────────────┘
                                      │
                ┌─────────────────────┼─────────────────────┐
                │                     │                     │
                ▼                     ▼                     ▼
      ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
      │   Recognition   │  │   Segmentation   │  │ Nutrition        │
      │                  │  │                  │  │ Estimation       │
      │ EfficientNet-B0  │  │ U-Net            │  │ Regression       │
      │ EfficientNetV2   │  │ Encoder:         │  │                  │
      │                  │  │ EfficientNet-B0   │  │ Model A/B/C      │
      └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
               │                     │                     │
               ▼                     ▼                     ▼
      Ingredient labels       Pixel-level masks      Nutrition values
               │                     │                     │
               └─────────────────────┴─────────────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │     Food Analysis UI     │
                         │ labels + masks + kcal    │
                         └──────────────────────────┘
```

**Quan trọng:** Sơ đồ thể hiện các module trong hệ thống, không có nghĩa
ba nhánh phải được huấn luyện end-to-end cùng lúc. Trong phiên bản đầu,
từng nhánh train và đánh giá độc lập. Tích hợp chỉ dùng output đã được
kiểm chứng.

------------------------------------------------------------------------

## 4. Module 1 --- Food/Ingredient Recognition

### 4.1. Nhiệm vụ

Bài toán chính là **multi-label classification**, vì một đĩa thức ăn có
thể chứa nhiều ingredient cùng lúc.

Đầu vào: - RGB image.

Đầu ra: - Vector xác suất có kích thước `num_classes`. - Mỗi phần tử
biểu thị xác suất ingredient tương ứng xuất hiện trong ảnh.

Ví dụ:

``` text
{
  "chicken": 0.94,
  "rice": 0.97,
  "broccoli": 0.81,
  "tomato": 0.12
}
```

Ngưỡng chuyển xác suất thành nhãn phải được chọn trên validation set,
không mặc định luôn dùng 0.5 nếu phân phối lớp mất cân bằng.

### 4.2. Hai backbone cần triển khai

**Model R1 --- EfficientNet-B0** - Dùng pretrained EfficientNet-B0. -
Thay classifier cuối bằng linear layer có `num_classes` outputs. -
Activation khi inference: sigmoid. - Loss: `BCEWithLogitsLoss`; cân nhắc
class weights/positive weights nếu imbalance lớn.

**Model R2 --- EfficientNetV2** - Dùng một biến thể cụ thể và ghi rõ
tên, ví dụ `EfficientNetV2-S`. - Thay classifier cuối bằng linear layer
có `num_classes` outputs. - Dùng cùng dataset split, preprocessing,
augmentation và evaluation protocol với R1. - Không coi EfficientNetV2-S
và EfficientNet-B0 là hai model cùng kích thước; báo cáo cả parameter
count, training time và VRAM.

### 4.3. Tạo nhãn recognition

-   Đọc ingredient/component metadata của Nutrition5k.
-   Chuẩn hóa tên ingredient (lowercase, trim, alias mapping).
-   Xây taxonomy lớp có kiểm soát.
-   Tạo multi-hot vector cho từng dish/scan theo quy tắc được ghi rõ.
-   Chỉ giữ các lớp có đủ dữ liệu; báo cáo số lớp và tần suất.
-   Không gộp các ingredient khác nhau nếu chưa có lý do rõ ràng.
-   Nếu metadata của một prepared item không cho phép xác định
    ingredient chi tiết, giữ nguyên item label hoặc loại khỏi taxonomy
    ingredient-level; không tự suy diễn.

### 4.4. Metrics

-   Macro F1
-   Micro F1
-   Per-class precision, recall, F1
-   mAP (nếu phù hợp)
-   Confusion/error analysis theo lớp

------------------------------------------------------------------------

## 5. Module 2 --- Food Semantic Segmentation

### 5.1. Mô hình phiên bản đầu

**U-Net + EfficientNet-B0 encoder**

-   Encoder: EfficientNet-B0 pretrained.
-   Decoder: U-Net decoder với skip connections.
-   Output: `H × W × num_seg_classes` logits.
-   Task: semantic segmentation, không phải instance segmentation.

### 5.2. Annotation strategy

Nutrition5k không có ingredient-level pixel masks sẵn. Cần tạo
segmentation subset:

1.  Chọn một tập ảnh đại diện, có nhiều món và ingredient phổ biến.
2.  Xác định taxonomy segmentation giới hạn, dự kiến 5--10 nhóm/lớp ở
    phiên bản đầu.
3.  Annotate bằng CVAT, Label Studio hoặc công cụ tương đương.
4.  Xuất mask với class ID nhất quán.
5.  Kiểm tra mask bằng overlay trên RGB.
6.  Chia train/validation/test theo dish/group ID, không chia ngẫu nhiên
    các ảnh cùng đĩa.

Ví dụ taxonomy ban đầu (chỉ là đề xuất, cần kiểm tra dữ liệu trước khi
chốt):

``` text
0: background
1: rice_or_grain
2: meat_or_poultry
3: vegetable
4: fruit
5: sauce_or_dressing
6: other_food
```

Nếu không thể phân biệt một lớp đáng tin cậy bằng ảnh, không ép
annotator gán nhãn chi tiết hơn. Có thể dùng `ignore_index` cho vùng
không rõ hoặc lớp quá mơ hồ.

### 5.3. Loss và metrics

-   Loss baseline: CrossEntropyLoss.
-   Có thể thử kết hợp CrossEntropy + Dice Loss nếu mất cân bằng pixel.
-   Metrics: mean IoU, per-class IoU, Dice score, pixel accuracy.
-   Báo cáo cả macro metric và từng lớp; pixel accuracy đơn lẻ không đủ
    vì background có thể chiếm diện tích lớn.

### 5.4. Augmentation

-   Resize/crop, horizontal flip, rotation ở mức hợp lý.
-   Color jitter chỉ áp dụng cho RGB image.
-   Mọi geometric transform phải áp dụng đồng bộ cho RGB và mask.
-   Mask dùng nearest-neighbor interpolation; không dùng bilinear
    interpolation cho class-ID mask.

### 5.5. Hướng phát triển sau

**SegFormer-B0** là hướng mở rộng sau khi U-Net baseline chạy ổn định.

-   Dùng pretrained SegFormer MiT-B0.
-   Fine-tune trên đúng segmentation subset và taxonomy đã định nghĩa
    cho Nutrition5k.
-   So sánh với U-Net trên cùng split, resolution, augmentation và
    metrics.
-   Không so sánh trực tiếp kết quả trên FoodSeg103/UEC-FoodPix với kết
    quả trên Nutrition5k nếu khác dataset/split/taxonomy.

FoodSeg103 hoặc UEC-FoodPix có thể được dùng để thử nghiệm pipeline hoặc
pretraining/domain adaptation, nhưng cần kiểm tra mapping nhãn và domain
gap. Chúng không thay thế annotation Nutrition5k nếu mục tiêu đánh giá
cuối là segmentation trên Nutrition5k.

------------------------------------------------------------------------

## 6. Module 3 --- Calorie and Nutrition Estimation

### 6.1. Mục tiêu

Dự đoán các giá trị dinh dưỡng ở cấp độ **toàn bộ đĩa ăn**:

-   Calories (kcal)
-   Total mass (g)
-   Protein (g)
-   Carbohydrates (g)
-   Fat (g)

Đây là multi-output regression. Không mặc định rằng model có thể suy ra
khối lượng chính xác chỉ từ diện tích mask.

### 6.2. Model N1 --- Direct Multi-task Regression với EfficientNet-B0

**Baseline bắt buộc.**

``` text
RGB image
   │
   ▼
EfficientNet-B0 backbone
   │
   ▼
Global Average Pooling
   │
   ▼
Shared feature vector
   │
   ├── Calories regression head
   ├── Mass regression head
   ├── Protein regression head
   ├── Carbs regression head
   └── Fat regression head
```

-   Backbone: pretrained EfficientNet-B0.
-   Output: 5 continuous values.
-   Loss: weighted sum của regression losses, ví dụ SmoothL1 hoặc
    MAE/MSE.
-   Chuẩn hóa target bằng thống kê của training set; lưu scaler để
    inverse-transform khi inference.
-   Chọn loss weights trên validation set hoặc dùng chiến lược cân bằng
    loss có giải thích.

### 6.3. Model N2 --- Direct Multi-task Regression với EfficientNetV2

-   Kiến trúc giống N1, thay backbone bằng một biến thể EfficientNetV2
    được ghi rõ.
-   Dùng cùng split, input resolution, augmentation, target
    normalization và evaluation protocol với N1.
-   Mục tiêu: so sánh backbone, không thay đổi nhiều yếu tố cùng lúc.

### 6.4. Model N3 --- Segmentation-informed Regression

Đây là hướng tích hợp segmentation và nutrition estimation.

Thiết kế khả thi:

``` text
RGB image ────────────────┐
                          ├── Feature fusion ── Multi-task regression heads
U-Net predicted mask ─────┘
```

Có thể bắt đầu đơn giản: - Dùng RGB feature vector từ CNN. - Dùng mask
hoặc mask-derived features (ví dụ tỷ lệ pixel mỗi lớp). - Concatenate
features. - Regression heads dự đoán calories, mass, protein, carbs,
fat.

**Cảnh báo quan trọng:** - Tỷ lệ pixel của một ingredient không tự động
tương đương với khối lượng ingredient. - Nếu dùng mask để dự đoán
nutrition, phải huấn luyện và đánh giá trên dữ liệu có nutrition labels
tương ứng. - So sánh N3 với N1/N2 để xác định segmentation có thực sự
cải thiện regression hay không. - Không dùng ground-truth mask ở
validation/test khi mục tiêu cuối là inference từ ảnh; cần đánh giá thêm
với predicted masks để đo hiệu năng end-to-end. - Nếu segmentation
subset nhỏ, N3 có thể chỉ là thí nghiệm giới hạn, không phải thành phần
bắt buộc của MVP.

### 6.5. Hướng nghiên cứu mở rộng --- Density + Mass Regression

Có thể thử tách dự đoán thành: - Energy density (kcal/g). - Total mass
(g).

Sau đó:

``` text
estimated_calories = predicted_energy_density * predicted_total_mass
```

Cần xác định chính xác cách tạo ground-truth energy density từ nutrition
labels. Đây là thí nghiệm mở rộng; không thay thế direct regression
baseline.

### 6.6. RGB-D Regression --- để giai đoạn sau

**Không nằm trong MVP hiện tại.**

Sau khi RGB pipeline hoàn thiện, có thể mở rộng bằng depth image:

-   Early fusion: RGB-D làm input nhiều kênh.
-   Late/feature fusion: RGB encoder và depth encoder riêng, sau đó
    fusion features.

Mục tiêu là khảo sát liệu depth có cải thiện mass/calorie estimation hay
không. Phải kiểm tra depth availability, alignment, missing values và
preprocessing trước khi triển khai.

------------------------------------------------------------------------

## 7. Training protocol chung

### 7.1. Framework và thư viện

-   Python
-   PyTorch
-   torchvision hoặc timm
-   segmentation-models-pytorch (nếu phù hợp với U-Net implementation)
-   scikit-learn
-   OpenCV / Pillow
-   pandas / NumPy
-   matplotlib
-   albumentations (nếu cần đồng bộ augmentation ảnh-mask)

### 7.2. Reproducibility

Mỗi experiment cần lưu: - Config YAML/JSON. - Random seed. - Dataset
manifest và split IDs. - Model architecture và pretrained checkpoint
identifier. - Input resolution, batch size, optimizer, learning rate,
scheduler. - Epoch, early stopping rule. - Best validation checkpoint. -
Training curves và evaluation metrics.

Không ghi đè checkpoint hoặc kết quả của experiment khác.

### 7.3. Data preprocessing

-   Kiểm tra ảnh và metadata trước.
-   Chuẩn hóa RGB theo preprocessing tương ứng với pretrained backbone.
-   Resize/crop nhất quán.
-   Không augment validation/test.
-   Với segmentation, đồng bộ geometric transforms giữa image và mask.
-   Với regression, chỉ fit target scaler trên training set.

### 7.4. Model selection

-   Chọn checkpoint theo validation metric.
-   Không lựa chọn mô hình dựa trên test performance.
-   Chỉ chạy test evaluation sau khi đã cố định cấu hình.
-   Báo cáo mean và variability nếu có nhiều seed; nếu chỉ có một seed
    thì ghi rõ giới hạn.

------------------------------------------------------------------------

## 8. Metrics và báo cáo kết quả

  Module         Metrics chính        Metrics bổ sung
  -------------- -------------------- -------------------------------
  Recognition    Macro F1, Micro F1   mAP, per-class F1
  Segmentation   mIoU, Dice           per-class IoU, pixel accuracy
  Nutrition      MAE (kcal/g)         RMSE, MAPE, per-target MAE

Đối với nutrition estimation: - Báo cáo MAE calories bằng kcal/đĩa. -
Báo cáo MAE mass bằng gram. - Báo cáo MAE riêng cho protein, carbs và
fat. - MAPE có thể không ổn định khi ground-truth gần 0; cần ghi rõ cách
xử lý hoặc ưu tiên MAE/RMSE. - Không so sánh trực tiếp phần trăm lỗi và
MAE nếu khác protocol.

------------------------------------------------------------------------

## 9. Phạm vi và thứ tự triển khai

Thời gian dự kiến hiện tại: **1--2 tuần trên Google Colab Pro**. Phạm vi cần thực
tế; ưu tiên hoàn thiện baseline và demo chạy được hơn là triển khai quá
nhiều kiến trúc.

### Phase 0 --- Dataset audit

-   Xác minh dataset structure.
-   Tạo manifest.
-   Kiểm tra labels và split.
-   Tạo thống kê và sample visualization.

### Phase 1 --- Recognition

-   Train EfficientNet-B0 multi-label classifier.
-   Train EfficientNetV2 multi-label classifier.
-   So sánh Macro/Micro F1, training time và resource use.

### Phase 2 --- Nutrition baseline

-   Train EfficientNet-B0 direct multi-task regression.
-   Nếu thời gian cho phép, train EfficientNetV2 cùng protocol.
-   Báo cáo MAE/RMSE cho các target.

### Phase 3 --- Segmentation

-   Chốt taxonomy 5--10 lớp.
-   Annotate subset ảnh Nutrition5k.
-   Train U-Net + EfficientNet-B0.
-   Đánh giá mIoU/Dice và trực quan hóa predicted masks.

### Phase 4 --- Integration/demo

-   Tạo inference pipeline nhận một RGB image.
-   Trả về ingredient predictions, segmentation mask và nutrition
    estimates.
-   Hiển thị giới hạn và cảnh báo rằng calories là ước tính, không phải
    phép đo y tế/chính xác tuyệt đối.

### Future work

-   SegFormer-B0 thay U-Net để so sánh segmentation.
-   Segmentation-informed regression.
-   Density + mass regression.
-   RGB-D regression.

Nếu thời gian bị thiếu, ưu tiên: **dataset audit → recognition baseline
→ calorie regression baseline → segmentation subset/U-Net → demo**.
Không hy sinh data split đúng và evaluation chỉ để thêm nhiều model.

------------------------------------------------------------------------

## 10. Gợi ý cấu trúc repository

``` text
foodvision/
├── README.md
├── PROJECT_REFERENCE.md
├── requirements.txt
├── configs/
│   ├── recognition_effb0.yaml
│   ├── recognition_effv2.yaml
│   ├── segmentation_unet_effb0.yaml
│   ├── nutrition_effb0.yaml
│   └── nutrition_effv2.yaml
├── notebooks/
│   ├── 00_environment_setup.ipynb
│   ├── 01_dataset_download.ipynb
│   ├── 02_dataset_audit.ipynb
│   ├── 03_recognition_effb0.ipynb
│   ├── 04_recognition_effv2.ipynb
│   ├── 05_nutrition_regression.ipynb
│   └── 06_segmentation_unet.ipynb
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── transforms.py
│   │   ├── manifest.py
│   │   └── splits.py
│   ├── models/
│   │   ├── recognition.py
│   │   ├── segmentation.py
│   │   └── nutrition.py
│   ├── training/
│   │   ├── train_classification.py
│   │   ├── train_segmentation.py
│   │   └── train_regression.py
│   ├── evaluation/
│   │   ├── classification_metrics.py
│   │   ├── segmentation_metrics.py
│   │   └── regression_metrics.py
│   └── inference/
│       └── pipeline.py
├── data/
│   ├── manifests/
│   └── annotations/
├── checkpoints/
├── reports/
│   ├── figures/
│   └── metrics/
└── app/
    └── demo.py
```

Không commit dataset Nutrition5k hoặc checkpoint dung lượng lớn vào Git
repository. Dùng Google Drive hoặc external storage theo điều kiện giấy phép và
quyền truy cập. Không commit dataset Nutrition5k hoặc checkpoint dung lượng
lớn vào Git repository.

------------------------------------------------------------------------

## 11. Quy tắc dành cho AI coding agent

Khi làm việc trong repository này, agent phải tuân thủ:

1.  Đọc `PROJECT_REFERENCE.md` trước khi thay đổi kiến trúc.
2.  Không tự ý thay đổi dataset, taxonomy, split hoặc target definitions
    mà không ghi lại lý do.
3.  Trước khi viết model code, kiểm tra dataset schema và tensor shapes
    thực tế.
4.  Không giả định Nutrition5k có segmentation masks.
5.  Không biến multi-label recognition thành single-label
    classification.
6.  Không dùng random image-level split nếu nhiều ảnh thuộc cùng
    plate/incremental scan.
7.  Không fit normalization/scaler trên validation hoặc test.
8.  Không dùng test set trong quá trình tuning.
9.  Không dùng mask ground-truth ở inference.
10. Tách training, validation, testing và inference code.
11. Dùng config thay vì hard-code hyperparameters và file paths.
12. Lưu checkpoint tốt nhất theo validation metric và lưu metrics dạng
    JSON/CSV.
13. Khi gặp thiếu dữ liệu hoặc metadata không rõ, báo cáo vấn đề thay vì
    tự suy đoán.
14. Ưu tiên code đơn giản, module hóa, chạy được trên Google Colab GPU với
    batch size có thể điều chỉnh theo GPU thực tế được Colab cấp.
15. Mỗi notebook phải có phần mô tả mục tiêu, dataset input, output, cấu
    hình, kết quả và kết luận ngắn.
16. Không sử dụng đường dẫn, API hoặc storage convention riêng của Kaggle.
17. Mount Google Drive khi cần lưu trữ bền vững; dùng `/content/` làm
    cache/runtime workspace và không giả định dữ liệu ở đây tồn tại sau
    khi runtime reset.
18. Kiểm tra GPU thực tế trong từng session; không hard-code A100 chỉ vì
    người dùng đã chọn A100 trong giao diện.
19. Downloader phải xác minh bucket/object paths và metadata schema từ
    nguồn Nutrition5k trước khi tải; không dùng URL/path suy đoán.
20. Checkpoint phải được lưu định kỳ về Google Drive và hỗ trợ resume.

### Definition of Done cho từng module

**Recognition** - Dataset và labels được kiểm tra. - EfficientNet-B0 và
EfficientNetV2 train được. - Có validation/test metrics theo protocol
đúng. - Có ví dụ dự đoán multi-label.

**Segmentation** - Có annotation subset và label mapping. - U-Net train
được. - Có mIoU/Dice. - Có visualization: RGB, ground-truth mask,
predicted mask.

**Nutrition** - Có target definitions và target scaler. - Direct
regression baseline train được. - Có MAE/RMSE cho từng target. - Có
scatter plot predicted vs ground truth và error analysis.

**Integration** - Một lệnh/hàm inference nhận ảnh RGB. - Trả về output
của ba module. - Xử lý được lỗi input. - Không tuyên bố calories là giá
trị chính xác tuyệt đối.

------------------------------------------------------------------------

## 12. Môi trường thực thi: Google Colab Pro

### 12.1. Quyết định môi trường

- Môi trường huấn luyện chính thức của project đã chuyển từ Kaggle Notebook
  sang **Google Colab Pro**.
- Không thiết kế workflow phụ thuộc vào Kaggle, Kaggle Dataset, Kaggle API,
  `/kaggle/input/` hoặc `/kaggle/working/`.
- Colab có Internet trong runtime hiện tại, vì vậy notebook chuẩn bị dữ liệu
  có thể tải các thành phần cần thiết của Nutrition5k trực tiếp từ nguồn
  Google Cloud Storage.
- Không yêu cầu người dùng tải toàn bộ Nutrition5k về máy cá nhân.
- Google Drive là nơi lưu trữ lâu dài; `/content/` là ổ đĩa cục bộ tạm thời
  của runtime Colab.

### 12.2. GPU hiện tại và nguyên tắc xác minh

Người dùng đã chọn **A100 GPU** trong Runtime settings của Colab Pro.

Tuy nhiên, lựa chọn trong giao diện không đảm bảo runtime thực tế luôn được
cấp đúng loại GPU đã chọn. Mỗi notebook/session phải kiểm tra GPU thực tế
trước khi cấu hình batch size hoặc bắt đầu train.

Lệnh kiểm tra:

```bash
!nvidia-smi
```

```python
import torch

assert torch.cuda.is_available(), "CUDA GPU is not available"

gpu_name = torch.cuda.get_device_name(0)
gpu_vram_gb = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
)

print("GPU:", gpu_name)
print(f"VRAM: {gpu_vram_gb:.2f} GB")
print("PyTorch:", torch.__version__)
```

Không hard-code giả định rằng GPU luôn là A100. Nếu runtime cấp T4, L4,
G4 hoặc loại GPU khác, agent phải điều chỉnh batch size, precision và
cấu hình DataLoader theo tài nguyên thực tế. Không coi kết quả kiểm tra
GPU từ một phiên cũ là bằng chứng cho phiên hiện tại.

### 12.3. Google Drive và thư mục làm việc

Notebook cần mount Google Drive khi cần đọc/ghi dữ liệu bền vững:

```python
from google.colab import drive
drive.mount("/content/drive")
```

Đường dẫn gốc đề xuất:

```python
from pathlib import Path

PROJECT_DIR = Path("/content/drive/MyDrive/CV_project")
DRIVE_DATA_DIR = PROJECT_DIR / "dataset"
ANNOTATION_DIR = PROJECT_DIR / "annotations"
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
LOG_DIR = PROJECT_DIR / "logs"
REPORT_DIR = PROJECT_DIR / "reports"

for path in [DRIVE_DATA_DIR, ANNOTATION_DIR, CHECKPOINT_DIR, LOG_DIR, REPORT_DIR]:
    path.mkdir(parents=True, exist_ok=True)
```

Dữ liệu đang dùng để train nên được cache vào ổ đĩa cục bộ Colab để tránh
đọc lặp nhiều file ảnh nhỏ trực tiếp từ Google Drive:

```python
LOCAL_DATA_DIR = Path("/content/cache")
LOCAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
```

Quy ước:
- Google Drive: dữ liệu đã chuẩn bị cần giữ lại, manifest, annotations,
  checkpoints, logs, metrics và reports.
- `/content/`: cache dữ liệu, file tạm, extracted files và artifacts trung
  gian trong phiên chạy.
- Nội dung trong `/content/` có thể mất khi runtime bị reset/disconnect.
  Không lưu bản checkpoint duy nhất ở đây.
- Không train trực tiếp từ Google Drive nếu có thể cache dữ liệu cần thiết
  vào `/content/` trước.

### 12.4. Quy trình tải Nutrition5k

Notebook `01_dataset_download.ipynb` chịu trách nhiệm tải dữ liệu từ nguồn
Nutrition5k bằng Internet của Colab.

Phạm vi dữ liệu của MVP:
- Ảnh RGB overhead (`rgb.png`) thuộc các dish/ID hợp lệ.
- Dish metadata của các cafe.
- Ingredient metadata nếu cần cho việc chuẩn hóa ingredient labels.
- Official split ID files cần thiết để xác định train/test và grouping.

Không tải trong MVP:
- Depth maps / depth raw.
- Side-angle videos và video frames.
- Các dữ liệu chỉ phục vụ hướng phát triển RGB-D hoặc multi-view.

Yêu cầu đối với downloader:
1. Đọc README và xác minh chính xác bucket, object prefix, tên file và
   schema từ nguồn Nutrition5k trước khi tải.
2. Không tự suy đoán URL hoặc cấu trúc thư mục. Không giả định mọi file
   metadata/split có tên giống ví dụ trong trao đổi trước.
3. Tải metadata và split files trước; kiểm tra nội dung, schema và ID.
4. Tạo danh sách ID cần thiết, sau đó chỉ tải object RGB overhead tương ứng.
5. Nếu official split không bao phủ toàn bộ dữ liệu cần dùng, ghi rõ quy
   tắc lựa chọn và giữ group/plate/incremental sequence cùng một split.
6. Hỗ trợ retry, skip file đã tải hợp lệ, kiểm tra kích thước hoặc checksum
   khi nguồn cung cấp, và ghi log file tải lỗi.
7. Không tải depth hoặc video trong pipeline MVP.
8. Không tải toàn bộ archive nếu có thể lấy đúng object cần thiết từ bucket.
9. Sau khi tải, tạo manifest và báo cáo số lượng file thành công, thiếu,
   lỗi và dung lượng thực tế.

### 12.5. Training, checkpoint và khả năng resume

- Mỗi notebook training phải kiểm tra CUDA/GPU trước khi train.
- Chọn batch size theo VRAM thực tế; không giả định A100 luôn được cấp.
- Có thể dùng mixed precision phù hợp với GPU, ví dụ FP16 trên T4 và
  BF16/FP16 khi phần cứng hỗ trợ. Agent phải kiểm tra khả năng hỗ trợ
  trước khi chọn dtype.
- Dùng DataLoader có cấu hình `num_workers`, `pin_memory` phù hợp Colab;
  tránh đặt số worker quá cao một cách máy móc.
- Lưu checkpoint định kỳ vào Google Drive, không chỉ vào `/content/`.
- Checkpoint để resume nên chứa ít nhất model state, optimizer state,
  scheduler state (nếu có), epoch/step, best validation metric, random
  states khi khả thi và cấu hình experiment.
- Lưu riêng best checkpoint theo validation metric và latest/resume
  checkpoint. Không ghi đè checkpoint của experiment khác.
- Ghi log thời gian train, GPU name, VRAM, batch size, image size,
  precision và metrics.
- Thiết kế notebook có thể tiếp tục từ checkpoint sau khi runtime bị ngắt.

### 12.6. Vai trò các notebook Colab

Thứ tự notebook đề xuất:

1. `00_environment_setup.ipynb`: mount Drive, kiểm tra package, CUDA và GPU.
2. `01_dataset_download.ipynb`: tải chọn lọc Nutrition5k từ nguồn.
3. `02_dataset_audit.ipynb`: kiểm tra schema, file, labels, split, tạo
   manifest và thống kê.
4. Các notebook recognition, nutrition regression và segmentation:
   train/evaluate từng nhánh độc lập.
5. Notebook integration: nạp các checkpoint đã chọn và chạy inference
   trên ảnh RGB.

Notebook phải có thể chạy độc lập sau khi khai báo project/data paths,
không dựa vào biến còn sót lại từ một notebook khác.

### 12.7. Ranh giới giữa máy cá nhân, Colab và Drive

- Máy cá nhân: nơi người dùng và AI coding agent chỉnh sửa source code,
  quản lý Git và tài liệu.
- Colab: nơi thực thi notebook, tải dữ liệu, preprocessing, training và
  evaluation.
- Google Drive: nơi lưu dữ liệu cần giữ lại và kết quả training.
- Không yêu cầu đồng bộ toàn bộ dataset về máy cá nhân.
- Không commit dataset hoặc checkpoint lớn vào Git.
- Không lưu API keys, tokens hoặc thông tin xác thực trong notebook,
  source code hay Git repository.


## 13. Tóm tắt quyết định kiến trúc hiện tại

  -----------------------------------------------------------------------
  Thành phần              Quyết định hiện tại     Trạng thái
  ----------------------- ----------------------- -----------------------
  Dataset                 Nutrition5k             Main dataset

  Recognition model 1     EfficientNet-B0         Implement

  Recognition model 2     EfficientNetV2 (chọn    Implement
                          variant cụ thể)         

  Segmentation            U-Net + EfficientNet-B0 Implement
                          encoder                 

  Segmentation future     SegFormer-B0            Future work

  Nutrition model 1       EfficientNet-B0 direct  Implement
                          multi-task regression   

  Nutrition model 2       EfficientNetV2 direct   Compare if time permits
                          multi-task regression   

  Nutrition model 3       Segmentation-informed   Extension
                          regression              

  Density + mass          Separate energy-density Extension
                          and mass prediction     

  RGB-D regression        RGB/depth fusion        Future work

  Runtime                 Google Colab Pro        Current environment

  -----------------------------------------------------------------------

**Phiên bản đầu tiên cần chứng minh được ba năng lực riêng biệt:** nhận
diện ingredient, phân đoạn pixel-level trên subset có annotation, và dự
đoán dinh dưỡng từ ảnh. Việc tích hợp sâu giữa ba nhánh, SegFormer và
RGB-D là các bước mở rộng, không phải điều kiện để hoàn thành baseline.
