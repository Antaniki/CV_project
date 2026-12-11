# Báo cáo Dataset Preparation — Nutrition5k (RGB-only MVP)

- **Thời điểm tạo báo cáo (UTC):** `2026-12-11T13:23:28Z`
- **Manifest nguồn:** `C:\Users\Asus\.gemini\antigravity\brain\3304a2e7-f4b9-4ed8-8cf1-419309234789\scratch\n5k_test\manifests\nutrition5k_rgb_manifest.csv`
- **Random seed:** `42` | **Scan group gap:** `300s`

---

## 1. Chia tập Train / Validation / Test (Cafe 1 RGB)

- Tổng mẫu Cafe 1 RGB hợp lệ: **3,262**
- Cafe 2 RGB (**228** mẫu): **giữ riêng**, không đưa vào `train` hoặc `val`.

| Split | Số ảnh RGB | Số scan groups | Nguồn gốc |
|---|---:|---:|---|
| `train` | 2,334 | 394 | Tách từ official `rgb_train_ids` theo nhóm scan |
| `val` | 421 | 71 | Tách từ official `rgb_train_ids` theo nhóm scan (~15%) |
| `test` | 507 | 128 | Giữ nguyên official `rgb_test_ids` |

- Kiểm tra rò rỉ nhóm scan giữa `train` và `val`: **0** nhóm trùng.

---

## 2. Dữ liệu chuẩn bị cho từng nhiệm vụ

### A. Food/Ingredient Recognition (Multi-label)
- Số lớp trong taxonomy: **89**
- Gia vị/thành phần loại khỏi taxonomy quan sát RGB: `garlic, lemon juice, olive oil, pepper, plate only, salt, soy sauce, sugar, vinegar`
- Tổng mẫu Cafe 1 khả dụng: **3,129** (`train`: 2,260, `val`: 395, `test`: 474)
- Số mẫu Cafe 1 bị loại (không còn nhãn hợp lệ sau lọc): **133** (`['dish_1556575124', 'dish_1556575700', 'dish_1557853229', 'dish_1557861216', 'dish_1557936555', 'dish_1557937037', 'dish_1557937427', 'dish_1557937574', 'dish_1557937715', 'dish_1558027001', 'dish_1558028142', 'dish_1558028606', 'dish_1558030724', 'dish_1558031351', 'dish_1558109945', 'dish_1558110385', 'dish_1558114086', 'dish_1558114875', 'dish_1558115282', 'dish_1558116547', 'dish_1558372433', 'dish_1558373074', 'dish_1558375506', 'dish_1558376768', 'dish_1558379588', 'dish_1558380152', 'dish_1558457577', 'dish_1558544427', 'dish_1558544663', 'dish_1558628888', 'dish_1558628956', 'dish_1558630288', 'dish_1558632198', 'dish_1559061752', 'dish_1559062005', 'dish_1559149688', 'dish_1559233055', 'dish_1559235690', 'dish_1559235771', 'dish_1559238481', 'dish_1559239256', 'dish_1559239912', 'dish_1559240908', 'dish_1559244598', 'dish_1559245848', 'dish_1559667948', 'dish_1559668238', 'dish_1559841571', 'dish_1559848857', 'dish_1559932674', 'dish_1560203400', 'dish_1560203424', 'dish_1560357427', 'dish_1560357792', 'dish_1560370114', 'dish_1560370804', 'dish_1560370833', 'dish_1560442374', 'dish_1560442450', 'dish_1560445069', 'dish_1560527745', 'dish_1560788338', 'dish_1560788349', 'dish_1560800836', 'dish_1560961012', 'dish_1561145732', 'dish_1561146758', 'dish_1561393550', 'dish_1561492519', 'dish_1561737776', 'dish_1561741063', 'dish_1562009098', 'dish_1562085672', 'dish_1562173111', 'dish_1562173175', 'dish_1562173247', 'dish_1562602803', 'dish_1562603813', 'dish_1562611580', 'dish_1562617370', 'dish_1562617703', 'dish_1562689519', 'dish_1562774980', 'dish_1562775212', 'dish_1562777566', 'dish_1562786103', 'dish_1562956486', 'dish_1563218201', 'dish_1563218408', 'dish_1563220058', 'dish_1563222745', 'dish_1563389548', 'dish_1563464627', 'dish_1563476267', 'dish_1563551105', 'dish_1563552016', 'dish_1563566909', 'dish_1563823814', 'dish_1563897870', 'dish_1564160043', 'dish_1564160161', 'dish_1564168695', 'dish_1564168739', 'dish_1564169197', 'dish_1564427406', 'dish_1564429184', 'dish_1564432094', 'dish_1564518850', 'dish_1564601470', 'dish_1564675380', 'dish_1564690038', 'dish_1565021054', 'dish_1565024675', 'dish_1565117892', 'dish_1565382733', 'dish_1565637123', 'dish_1565640427', 'dish_1565813386', 'dish_1565894858', 'dish_1566317711', 'dish_1566317742', 'dish_1566317775', 'dish_1566317801', 'dish_1566501575', 'dish_1566501594', 'dish_1566589933', 'dish_1567023262', 'dish_1567107049', 'dish_1568305198', 'dish_1568315988', 'dish_1568401167', 'dish_1568404850', 'dish_1568660810']`)
- Tập đánh giá ngoài Cafe 2 (riêng biệt): **193** mẫu

### B. Nutrition Estimation (Multi-task Regression)
- Tổng mẫu Cafe 1 khả dụng: **3,260** (`train`: 2,334, `val`: 420, `test`: 506)
- Số mẫu Cafe 1 bị loại: **2** (`['dish_1556575700', 'dish_1557861216']` — đều là đĩa rỗng `plate only` với `calories = 0`)
- Lưu ý: Không có mẫu Cafe 1 RGB nào có `calories / total_mass > 9.5 kcal/g` (4 mẫu > 9.5 kcal/g ở bước Audit nằm ở phần không có ảnh RGB overhead).

### C. Food Semantic Segmentation
- Số mask pixel-level có sẵn: **0**
- Danh sách ảnh ứng viên đề xuất để annotate (CVAT / Label Studio): **300** ảnh (`train`: 200, `val`: 40, `test`: 60)
