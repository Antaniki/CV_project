# FoodVision

**FoodVision: Food Recognition, Semantic Segmentation and Calorie Estimation using Nutrition5k**

## Tổng quan
Hệ thống computer vision phân tích ảnh món ăn gồm 3 module độc lập:
1. **Food/Ingredient Recognition:** Multi-label classification (EfficientNet-B0, EfficientNetV2).
2. **Food Semantic Segmentation:** Phân đoạn ngữ nghĩa vùng nguyên liệu (U-Net + EfficientNet-B0 encoder).
3. **Nutrition Estimation:** Multi-task regression ước tính calories, mass, protein, carbohydrates và fat.

## Môi trường triển khai
- **Google Colab Pro** (Python, PyTorch)
- Repository trên Colab runtime: `/content/CV_project`
- Điểm mount Google Drive: `/content/drive`
- Lưu trữ bền vững trên **Google Drive** (`/content/drive/MyDrive/CV_project`)
- Cache dữ liệu tạm thời trong phiên chạy tại `/content/cache`

Xem chi tiết kiến trúc, quy ước dữ liệu và lộ trình triển khai tại [PROJECT_REFERENCE_COLAB.md](PROJECT_REFERENCE_COLAB.md).
