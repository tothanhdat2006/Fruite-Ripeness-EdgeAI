# Model Assets Directory

Đặt 2 tệp mô hình W8A8 `.tflite` đã lượng tử hóa từ `ml_pipeline` vào thư mục này trước khi build APK:
1. `fruit_detector_w8a8.tflite` (Stage 1: YOLO11n/YOLO26n split-head `boxes` + `scores`)
2. `ripeness_cls_w8a8.tflite` (Stage 2: MobileNetV3-Large 16 classes)

Nếu chưa có `fruit_detector_w8a8.tflite`, có thể tạm copy `yolo26n_w8a8.tflite` từ `Buoi6/android/app/src/main/assets/models/` — `FruitDetector.kt` tự động nhận diện tensor COCO 80 lớp và lọc `apple (47)`, `banana (46)`, `orange (49)`.
