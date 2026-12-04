# Fruit Ripeness EdgeAI — Smart Agriculture Fruit Detection & Ripeness Assessment on Snapdragon NPU

[![Platform](https://img.shields.io/badge/Platform-Android%20(minSdk%2031%20%7C%20arm64--v8a)-3DDC84?logo=android&logoColor=white)](android/)
[![UI](https://img.shields.io/badge/UI-Kotlin%20%2B%20Jetpack%20Compose%20%2B%20CameraX-7F52FF?logo=kotlin&logoColor=white)](android/app/src/main/java/vn/edgeai/smartagri/ui/)
[![Edge AI](https://img.shields.io/badge/Runtime-TFLite%202.17%20%2B%20Qualcomm%20QNN%202.50-3253DC)](android/app/src/main/java/vn/edgeai/smartagri/ml/NpuEngine.kt)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Ứng dụng Edge AI **Nông nghiệp thông minh** triển khai trực tiếp trên điện thoại Android Snapdragon: **nhận diện vị trí, phân loại 6 loại trái cây** (`Apple, Banana, Grape, Orange, Pineapple, Watermelon`) và **đánh giá độ chín** (`Unripe, Ripe, Overripe`) theo thời gian thực thông qua **Pipeline 2 giai đoạn W8A8 INT8** chạy trên **Qualcomm Hexagon NPU** (không phụ thuộc Cloud AI).

- **Video Demo thực tế trên thiết bị:** [DemoVideo.mp4](DemoVideo.mp4)

---

## 1. Kiến Trúc Hệ Thống (6 Tầng Edge AI)

```mermaid
flowchart TD
    A["1. Camera Input<br/>CameraX ImageAnalysis (YUV_420_888) / Gallery Bitmap"] --> B["2. Pre-processing<br/>Letterbox 640×640 (pad=114) & ROI Crop 224×224 (+8% margin)"]
    B --> C1["3a. Stage 1 — Fruit Detector<br/>YOLO11n Split-Head W8A8 (.tflite)<br/>QNN HTP NPU → GPU → CPU XNNPACK"]
    C1 --> D1["4a. Post-processing — Stage 1<br/>Decode Split Heads (boxes + scores) & Class-Aware NMS"]
    D1 -->|"Top-8 ROI bounding boxes"| B2["Crop ROI & Resize 224×224"]
    B2 --> C2["3b. Stage 2 — Ripeness Classifier<br/>MobileNetV3-Large W8A8 (.tflite)<br/>QNN HTP NPU → GPU → CPU XNNPACK"]
    C2 --> D2["4b. Post-processing — Stage 2<br/>Label-Mapped Softmax + Temporal IoU Tracker (EMA)"]
    D2 --> E["5. Application Logic (HarvestAdvisor)<br/>Thống kê lô hàng (% chín chuẩn) · Cảnh báo hỏng · Gợi ý bảo quản"]
    E --> F["6. Application Output (Jetpack Compose)<br/>Canvas BBox màu theo độ chín · Haptic Alert · Benchmark · Lịch sử"]
```

### Điểm nổi bật về kỹ thuật
1. **Khắc phục lỗi *Concatenated Head Collapse* khi lượng tử hóa YOLO W8A8:**
   - Khi xuất ONNX trực tiếp từ Ultralytics YOLO, tensor `boxes` (`[0..640]`) và `scores` (`[0..1]`) bị gộp chung qua node `Concat`, khiến bộ lượng tử hóa `min_max` INT8 gán `scale ≈ 2.88` cho toàn bộ tensor đầu ra và làm tròn toàn bộ điểm tin cậy về `0.0`.
   - Dự án đã **loại bỏ hoàn toàn node `Concat` + `Slice` cuối đồ thị** trước khi đưa lên Qualcomm AI Hub, giúp `output_0` (`boxes`) giữ `scale = 2.8785` và `output_1` (`scores`) đạt `scale = 0.00390625` ($\frac{1}{256}$), bảo toàn trọn vẹn xác suất `[0..1]`.
2. **Chuỗi Fallback Phần Cứng Tự Động (`NpuEngine.kt`):**
   - Tự động ưu tiên **Qualcomm QNN HTP (`HTP_BACKEND`, `BURST`)** → dự phòng **TFLite GPU Delegate** → **CPU XNNPACK (4 threads)**, kèm bộ đệm `ByteBuffer` cấp phát trước (zero-allocation hot path) giúp luồng CameraX mượt mà.
3. **Ổn Định Thời Gian Thực & Logic Nông Nghiệp (`domain/`):**
   - `TemporalTracker`: Ghép cặp IoU giữa các frame và làm mượt EMA ($\alpha = 0.4$) tránh nhấp nháy nhãn.
   - `HarvestAdvisor`: Đếm số lượng theo rổ, tính `% chín chuẩn`, kích hoạt cảnh báo + rung (`VibrationEffect`) khi phát hiện quả hỏng/quá chín và đưa ra khuyến nghị bảo quản theo từng loại quả.

---

## 2. Dữ Liệu & Mô Hình AI (`ml_pipeline/`)

| Giai đoạn | Mô hình gốc | Dataset nguồn (Kaggle & Hugging Face) | Kết quả FP32 | File W8A8 TFLite (Qualcomm AI Hub) |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 1 (Detection)** | `YOLO11n` (6 classes) | Kaggle `lakshaytyagi01/fruit-detection` | `mAP@0.5 = 0.5019` | [`fruit_detector_w8a8.tflite`](android/app/src/main/assets/models/fruit_detector_w8a8.tflite) (`2.81 MB`) |
| **Stage 2 (Ripeness)** | `MobileNetV3-Large` (3 classes) | Kaggle `asadullahprl/fruits-ripeness-classification-dataset` + Hugging Face `darthraider/fruit-ripeness-detection-dataset`, `Genius-Society/fruit_quality` | `val_acc = 94.77%` | [`ripeness_cls_w8a8.tflite`](android/app/src/main/assets/models/ripeness_cls_w8a8.tflite) (`4.53 MB`) |

### Tái lập quá trình huấn luyện & lượng tử hóa
- **Huấn luyện trên Kaggle GPU:** Mở [SmartAgri_Pipeline_Kaggle.ipynb](ml_pipeline/notebooks/SmartAgri_Pipeline_Kaggle.ipynb) (hoặc các script trong `ml_pipeline/scripts/`).
- **Lượng tử hóa W8A8 qua Qualcomm AI Hub:** Cấu hình biến môi trường `QAI_HUB_API_TOKEN` và chạy [04_export_and_quantize_qaihub.py](ml_pipeline/scripts/04_export_and_quantize_qaihub.py) (`--target_runtime tflite --quantize_io`).

---

## 3. Cấu Trúc Thư Mục

```text
Fruite-Ripeness-EdgeAI/
├── DemoVideo.mp4                         # Video demo chạy thực tế trên thiết bị Android Snapdragon
├── README.md
├── LICENSE                               # MIT License
├── docs/
│   └── REPORT_TEMPLATE.md                # Mẫu báo cáo ngắn & bảng đối chuẩn NPU/GPU/CPU
├── ml_pipeline/                          # Pipeline dữ liệu, train Kaggle GPU & quantize QAI-Hub
│   ├── configs/fruit_project.yaml
│   ├── notebooks/
│   │   ├── SmartAgri_Pipeline_Kaggle.ipynb
│   │   └── kernel-metadata.json
│   ├── scripts/
│   │   ├── 01_prepare_datasets.py
│   │   ├── 02_train_detector.py
│   │   ├── 03_train_ripeness_cls.py
│   │   ├── 04_export_and_quantize_qaihub.py
│   │   └── 05_evaluate_fidelity.py
│   └── requirements.txt
└── android/                              # Ứng dụng Kotlin + Jetpack Compose + CameraX
    ├── build.gradle.kts
    ├── settings.gradle.kts
    └── app/
        ├── build.gradle.kts              # TFLite 2.17.0, QNN 2.50.0, CameraX 1.4.0, Compose BOM
        └── src/
            ├── main/
            │   ├── AndroidManifest.xml
            │   ├── assets/models/        # W8A8 .tflite models & labels
            │   └── java/vn/edgeai/smartagri/
            │       ├── MainActivity.kt
            │       ├── ml/               # NpuEngine, ImagePreprocessor, FruitDetector, RipenessClassifier, SmartAgriPipeline
            │       ├── domain/           # Models, TemporalTracker, HarvestAdvisor, ScanHistoryRepository
            │       └── ui/               # SmartAgriViewModel, LiveCameraScreen, GalleryBenchmarkScreen, HistoryScreen
            └── test/java/vn/edgeai/smartagri/
                └── SmartAgriDomainTest.kt
```

---

## 4. Hướng Dẫn Build & Chạy Ứng Dụng Android

1. Cài đặt **Android Studio** (JDK 11+, Android SDK `compileSdk 34`, `minSdk 31`).
2. Mở thư mục `android/` trong Android Studio và chờ Gradle sync hoàn tất.
3. Kết nối điện thoại Android dùng chip **Qualcomm Snapdragon** (`arm64-v8a`, bật USB Debugging) và nhấn **Run**, hoặc build từ terminal:
   ```bash
   cd android
   ./gradlew testDebugUnitTest assembleDebug
   ```
   *(Lưu ý: File APK debug không được commit trực tiếp vào Git do chứa đầy đủ thư viện Qualcomm QNN HTP Skel khiến kích thước ~144 MB vượt giới hạn 100 MB của GitHub; có thể build trực tiếp bằng lệnh trên hoặc tải tại mục Releases.)*
4. Trong ứng dụng:
   - **Tab Camera Live:** Quét trái cây trực tiếp; chạm vào pill góc trên trái để chuyển nóng giữa `AUTO / NPU / GPU / CPU`; nhấn nút Bookmark để lưu lô hàng.
   - **Tab Benchmark:** Chọn ảnh từ Gallery và bấm **So sánh 3 Backend** để đo median 20 vòng lặp (`Stage 1 ms`, `Stage 2 ms`, `Total ms`).
   - **Tab Lịch sử:** Xem lại các lô hàng đã kiểm tra.

---

## 5. Giấy Phép & Ghi Nhận Bên Thứ Ba

- **Mã nguồn dự án (`android/`, `ml_pipeline/scripts/`):** Phát hành theo giấy phép **MIT License** (xem [LICENSE](LICENSE)).
- **Thành phần bên thứ ba:**
  - [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics): AGPL-3.0.
  - Qualcomm QNN Runtime & LiteRT Delegate (`com.qualcomm.qti:qnn-runtime:2.50.0`): theo Qualcomm SDK License.
  - Bộ dữ liệu huấn luyện từ Kaggle & Hugging Face tuân theo giấy phép gốc của từng tác giả.
