# Báo Cáo Ngắn — Đồ Án Buổi 6: Nông Nghiệp Thông Minh Trên Edge AI

**Học viên:** Tô Thành Đạt  
**Đề tài:** Nhận diện trái cây, phân loại và đánh giá độ chín trên thiết bị Android Snapdragon

## 1. Giải Pháp & Kiến Trúc
- **Pipeline 2 giai đoạn:** `YOLO11n/YOLO26n (Stage 1: Fruit Detection)` → `ROI Crop` → `MobileNetV3-Large (Stage 2: Ripeness Classification)` với **Fruit-Aware Logit Masking**.
- **Tối ưu lượng tử hóa:** Sử dụng **Split-Head ONNX (`boxes` + `scores`)** và lượng tử hóa W8A8 (`INT8` weights/activations, `min_max`) trên Qualcomm AI Hub để bảo toàn độ chính xác.
- **Triển khai Edge:** Kotlin + Jetpack Compose + CameraX + TFLite `2.17.0` + Qualcomm QNN `2.50.0` (tự động fallback `QNN HTP NPU → GPU → CPU XNNPACK`).

## 2. Dữ Liệu & Độ Chính Xác Mô Hình
| Mô hình | Dataset nguồn (Hugging Face / Kaggle) | Metric FP32 | Metric W8A8 TFLite |
| :--- | :--- | :---: | :---: |
| Stage 1: Fruit Detector | Kaggle Fruit Detection + SmartHarvest | mAP@0.5: ___ | mAP@0.5: ___ |
| Stage 2: Ripeness Classifier | Banana Ripeness + Genius-Society/fruit_quality + darthraider | Macro-F1: ___ | Macro-F1: ___ |

## 3. Đánh Giá Hiệu Năng Trên Thiết Bị Thực Tế
*(Số liệu đo từ tab **Benchmark** — median 20 vòng trên điện thoại Snapdragon ___)*

| Backend | Stage 1 (ms) | Stage 2 (ms) | Tổng E2E (ms) | FPS ước tính | Speedup so với CPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CPU (XNNPACK 4T)** | ___ ms | ___ ms | ___ ms | ___ FPS | 1.00× |
| **GPU Delegate** | ___ ms | ___ ms | ___ ms | ___ FPS | ___× |
| **NPU (QNN HTP)** | ___ ms | ___ ms | ___ ms | ___ FPS | ___× |

## 4. Kết Luận & Hướng Phát Triển
- Hoàn thành đầy đủ 6 tầng kiến trúc Edge AI, có cảnh báo quả hỏng theo thời gian thực (haptic + banner) và gợi ý bảo quản.
