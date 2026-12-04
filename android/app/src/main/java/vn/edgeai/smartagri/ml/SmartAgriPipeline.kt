package vn.edgeai.smartagri.ml

import android.content.Context
import android.graphics.Bitmap
import vn.edgeai.smartagri.domain.ActiveBackend
import vn.edgeai.smartagri.domain.BackendMode
import vn.edgeai.smartagri.domain.BatchSummary
import vn.edgeai.smartagri.domain.DetectedFruit
import vn.edgeai.smartagri.domain.HarvestAdvisor
import vn.edgeai.smartagri.domain.PerformanceMetrics
import vn.edgeai.smartagri.domain.RipenessStage
import vn.edgeai.smartagri.domain.TemporalTracker
import java.io.BufferedReader
import java.io.InputStreamReader

/**
 * Coordinates the 2-Stage Edge AI Cascade:
 *   Stage 1 (FruitDetector) -> ROI Crop -> Stage 2 (RipenessClassifier) -> TemporalTracker -> HarvestAdvisor
 */
class SmartAgriPipeline(private val context: Context) : AutoCloseable {

    data class PipelineOutput(
        val detections: List<DetectedFruit>,
        val summary: BatchSummary,
        val metrics: PerformanceMetrics
    )

    private var detector: FruitDetector? = null
    private var classifier: RipenessClassifier? = null
    private val tracker = TemporalTracker()
    private var currentMode: BackendMode = BackendMode.AUTO
    private var modelNotice: String? = null

    init {
        loadModels(BackendMode.AUTO)
    }

    @Synchronized
    fun setBackendMode(mode: BackendMode) {
        if (mode == currentMode && detector != null) return
        closeModels()
        tracker.reset()
        loadModels(mode)
    }

    private fun loadModels(mode: BackendMode) {
        currentMode = mode
        val assets = context.assets.list("models")?.toSet() ?: emptySet()
        val fruitLabels = readLines("models/fruit_labels.txt")
        val ripenessLabels = readLines("models/ripeness_labels.txt")

        val detAsset = when {
            "fruit_detector_w8a8.tflite" in assets -> "models/fruit_detector_w8a8.tflite"
            "yolo26n_w8a8.tflite" in assets -> "models/yolo26n_w8a8.tflite"
            else -> null
        }
        val clsAsset = if ("ripeness_cls_w8a8.tflite" in assets) "models/ripeness_cls_w8a8.tflite" else null

        detector = detAsset?.let {
            runCatching { FruitDetector(context, it, fruitLabels, mode) }.getOrNull()
        }
        classifier = clsAsset?.let {
            runCatching { RipenessClassifier(context, it, ripenessLabels, mode) }.getOrNull()
        }

        modelNotice = when {
            detector == null -> "Chưa tìm thấy model Stage 1 (.tflite) trong assets/models/. Hãy chạy ml_pipeline và chép fruit_detector_w8a8.tflite vào assets/models/."
            classifier == null -> "Đang chạy Stage 1 (${detAsset?.substringAfterLast('/')}); thiếu ripeness_cls_w8a8.tflite nên dùng phân tích màu HSV tạm thời."
            else -> null
        }
    }

    @Synchronized
    fun process(bitmap: Bitmap, useTemporalSmoothing: Boolean, benchmarkRuns: Int = 1): PipelineOutput {
        val tStart = System.nanoTime()
        val det = detector
        if (det == null) {
            return PipelineOutput(
                detections = emptyList(),
                summary = HarvestAdvisor.analyzeBatch(emptyList()),
                metrics = PerformanceMetrics(
                    activeBackend = ActiveBackend.UNAVAILABLE,
                    modelNotice = modelNotice
                )
            )
        }

        val rawList = det.detect(bitmap, benchmarkRuns = benchmarkRuns)
        val stage1Ms = det.lastInferenceMs

        var stage2TotalMs = 0.0
        val cls = classifier
        val enriched = rawList.mapIndexed { idx, raw ->
            if (cls != null) {
                val r = cls.classify(bitmap, raw)
                stage2TotalMs += cls.lastInferenceMs
                DetectedFruit(
                    id = idx + 1,
                    fruit = raw.fruit,
                    detectionConfidence = raw.confidence,
                    bboxNormalized = raw.bboxNormalized,
                    ripeness = r.stage,
                    ripenessConfidence = r.confidence,
                    ripenessProbs = r.stageProbs,
                    hsvHint = r.hsvHint
                )
            } else {
                // Fallback HSV heuristic if Stage 2 .tflite is not yet bundled
                val (_, roi) = ImagePreprocessor.cropRoi(bitmap, raw.bboxNormalized, 112, false)
                val hint = ImagePreprocessor.analyzeHsvCues(roi)
                roi.recycle()
                DetectedFruit(
                    id = idx + 1,
                    fruit = raw.fruit,
                    detectionConfidence = raw.confidence,
                    bboxNormalized = raw.bboxNormalized,
                    ripeness = RipenessStage.RIPE,
                    ripenessConfidence = 0.70f,
                    hsvHint = hint
                )
            }
        }

        val finalDetections = if (useTemporalSmoothing) tracker.update(enriched) else enriched
        val totalMs = (System.nanoTime() - tStart) / 1e6
        val preprocessMs = (totalMs - stage1Ms - stage2TotalMs).coerceAtLeast(0.0)
        val fps = if (totalMs > 0.0) 1000.0 / totalMs else 0.0

        val metrics = PerformanceMetrics(
            preprocessMs = preprocessMs,
            stage1Ms = stage1Ms,
            stage2Ms = stage2TotalMs,
            totalMs = if (benchmarkRuns > 1) stage1Ms + stage2TotalMs else totalMs,
            fps = fps,
            activeBackend = det.activeBackend,
            modelNotice = modelNotice
        )

        return PipelineOutput(
            detections = finalDetections,
            summary = HarvestAdvisor.analyzeBatch(finalDetections),
            metrics = metrics
        )
    }

    private fun readLines(assetPath: String): List<String> {
        val list = mutableListOf<String>()
        BufferedReader(InputStreamReader(context.assets.open(assetPath))).use { r ->
            var line: String?
            while (r.readLine().also { line = it } != null) {
                val trimmed = line?.trim() ?: ""
                if (trimmed.isNotEmpty()) list += trimmed
            }
        }
        return list
    }

    private fun closeModels() {
        detector?.close()
        classifier?.close()
        detector = null
        classifier = null
    }

    override fun close() = closeModels()
}
