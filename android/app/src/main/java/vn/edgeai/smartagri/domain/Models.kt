package vn.edgeai.smartagri.domain

import android.graphics.RectF

enum class BackendMode(val displayName: String) {
    AUTO("Auto (NPU → GPU → CPU)"),
    NPU("NPU · QNN HTP"),
    GPU("GPU Delegate"),
    CPU("CPU · XNNPACK")
}

enum class ActiveBackend(val badge: String) {
    NPU_QNN_HTP("NPU QNN"),
    GPU_DELEGATE("GPU"),
    CPU_XNNPACK("CPU"),
    UNAVAILABLE("No Model")
}

enum class FruitType(val id: String, val viName: String) {
    APPLE("apple", "Táo"),
    BANANA("banana", "Chuối"),
    GRAPE("grape", "Nho"),
    ORANGE("orange", "Cam"),
    PINEAPPLE("pineapple", "Dứa"),
    WATERMELON("watermelon", "Dưa hấu"),
    TOMATO("tomato", "Cà chua");

    companion object {
        fun fromLabel(label: String): FruitType? =
            entries.firstOrNull { it.id.equals(label.trim(), ignoreCase = true) }
    }
}

enum class RipenessStage(val id: String, val viName: String, val colorHex: Long) {
    UNRIPE("unripe", "Chưa chín", 0xFF29B6F6),
    RIPE("ripe", "Chín vừa", 0xFF4CAF50),
    OVERRIPE("overripe", "Quá chín", 0xFFFF9800),
    ROTTEN("rotten", "Hư hỏng", 0xFFF44336);

    companion object {
        fun fromId(id: String): RipenessStage =
            entries.firstOrNull { it.id.equals(id.trim(), ignoreCase = true) } ?: RIPE
    }
}

data class DetectedFruit(
    val id: Int,
    val fruit: FruitType,
    val detectionConfidence: Float,
    val bboxNormalized: RectF, // [0f..1f] relative to input image width/height
    val ripeness: RipenessStage,
    val ripenessConfidence: Float,
    val ripenessProbs: FloatArray = floatArrayOf(0.25f, 0.25f, 0.25f, 0.25f),
    val hsvHint: String = ""
)

enum class AlertLevel {
    NONE, WAIT, READY, WARNING, CRITICAL
}

data class BatchSummary(
    val totalCount: Int,
    val countsByStage: Map<RipenessStage, Int>,
    val countsByFruit: Map<FruitType, Int>,
    val ripeRatioPercent: Float,
    val rottenCount: Int,
    val alertLevel: AlertLevel,
    val alertMessage: String,
    val recommendations: List<String>
)

data class PerformanceMetrics(
    val preprocessMs: Double = 0.0,
    val stage1Ms: Double = 0.0,
    val stage2Ms: Double = 0.0,
    val totalMs: Double = 0.0,
    val fps: Double = 0.0,
    val activeBackend: ActiveBackend = ActiveBackend.UNAVAILABLE,
    val modelNotice: String? = null
)

data class ScanRecord(
    val timestampMs: Long,
    val totalCount: Int,
    val ripeCount: Int,
    val unripeCount: Int,
    val overripeCount: Int,
    val rottenCount: Int,
    val backend: String,
    val totalMs: Double,
    val summaryText: String
)
