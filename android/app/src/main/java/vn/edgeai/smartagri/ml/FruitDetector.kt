package vn.edgeai.smartagri.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.RectF
import vn.edgeai.smartagri.domain.ActiveBackend
import vn.edgeai.smartagri.domain.BackendMode
import vn.edgeai.smartagri.domain.FruitType
import kotlin.math.max
import kotlin.math.min

/**
 * Stage 1: Fruit Object Detector (YOLO11n / YOLO26n W8A8 TFLite).
 * Supports both split-head outputs (boxes [1,4,N] + scores [1,C,N]) and merged output ([1,4+C,N]).
 * Also supports COCO 80-class fallback (banana=46, apple=47, orange=49) if custom model is not yet loaded.
 */
class FruitDetector(
    context: Context,
    modelAssetPath: String,
    private val labels: List<String>,
    preferredMode: BackendMode = BackendMode.AUTO
) : AutoCloseable {

    data class RawDetection(
        val fruit: FruitType,
        val confidence: Float,
        val bboxNormalized: RectF
    )

    private val engine = NpuEngine(context, modelAssetPath, preferredMode)
    private val inputShape = engine.getInputShape() // [1,3,640,640] or [1,640,640,3]
    private val isNchw = inputShape.size == 4 && inputShape[1] == 3
    private val inputSize = if (isNchw) inputShape[2] else inputShape[1]

    val activeBackend: ActiveBackend get() = engine.activeBackend
    val lastInferenceMs: Double get() = engine.lastInferenceMs

    fun detect(bitmap: Bitmap, benchmarkRuns: Int = 1): List<RawDetection> {
        val prep = ImagePreprocessor.letterbox(bitmap, inputSize, isNchw)
        val outputs = if (benchmarkRuns > 1) {
            engine.runBenchmark(prep.tensorData, benchmarkRuns)
        } else {
            engine.runOnce(prep.tensorData)
        }
        return decodeOutputs(outputs, prep)
    }

    private fun decodeOutputs(
        outputs: Array<FloatArray>,
        prep: ImagePreprocessor.LetterboxResult
    ): List<RawDetection> {
        val shapes = engine.getOutputShapes()
        val (boxes, scores, numAnchors, numClasses) = extractBoxesAndScores(outputs, shapes)

        val candidates = ArrayList<RawDetection>()
        val isCoco80 = numClasses == 80

        for (j in 0 until numAnchors) {
            var bestClass = -1
            var bestScore = CONF_THRESHOLD

            if (isCoco80) {
                for (cocoId in COCO_FRUIT_MAP.keys) {
                    val s = scores[cocoId * numAnchors + j]
                    if (s > bestScore) {
                        bestScore = s
                        bestClass = cocoId
                    }
                }
            } else {
                for (c in 0 until numClasses) {
                    val s = scores[c * numAnchors + j]
                    if (s > bestScore) {
                        bestScore = s
                        bestClass = c
                    }
                }
            }

            if (bestClass < 0) continue

            val fruit = if (isCoco80) {
                COCO_FRUIT_MAP[bestClass]
            } else {
                labels.getOrNull(bestClass)?.let { FruitType.fromLabel(it) }
            } ?: continue

            val cx = boxes[j]
            val cy = boxes[numAnchors + j]
            val bw = boxes[2 * numAnchors + j]
            val bh = boxes[3 * numAnchors + j]

            // Handle normalized [0..1] vs pixel [0..inputSize] coordinates
            val scaleFactor = if (bw <= 1.5f && bh <= 1.5f && cx <= 1.5f && cy <= 1.5f) inputSize.toFloat() else 1f
            val x1 = ((cx * scaleFactor - bw * scaleFactor / 2f) - prep.padX) / prep.scale / prep.origWidth
            val y1 = ((cy * scaleFactor - bh * scaleFactor / 2f) - prep.padY) / prep.scale / prep.origHeight
            val x2 = ((cx * scaleFactor + bw * scaleFactor / 2f) - prep.padX) / prep.scale / prep.origWidth
            val y2 = ((cy * scaleFactor + bh * scaleFactor / 2f) - prep.padY) / prep.scale / prep.origHeight

            val clamped = RectF(
                max(0f, min(1f, x1)),
                max(0f, min(1f, y1)),
                max(0f, min(1f, x2)),
                max(0f, min(1f, y2))
            )
            if (clamped.width() < 0.03f || clamped.height() < 0.03f) continue
            candidates += RawDetection(fruit, bestScore, clamped)
        }

        // Class-aware NMS
        candidates.sortByDescending { it.confidence }
        val kept = ArrayList<RawDetection>()
        for (cand in candidates) {
            val overlaps = kept.any { it.fruit == cand.fruit && iou(it.bboxNormalized, cand.bboxNormalized) > IOU_THRESHOLD }
            if (!overlaps) {
                kept += cand
                if (kept.size >= MAX_DETECTIONS) break
            }
        }
        return kept
    }

    private data class DecodedArrays(
        val boxes: FloatArray,
        val scores: FloatArray,
        val numAnchors: Int,
        val numClasses: Int
    )

    private fun extractBoxesAndScores(
        outputs: Array<FloatArray>,
        shapes: List<IntArray>
    ): DecodedArrays {
        if (outputs.size >= 2) {
            val idxBoxes = if (shapes[0].getOrNull(1) == 4) 0 else 1
            val idxScores = 1 - idxBoxes
            val numAnchors = shapes[idxBoxes].last()
            val numClasses = shapes[idxScores][1]
            return DecodedArrays(outputs[idxBoxes], outputs[idxScores], numAnchors, numClasses)
        }
        // Single merged head [1, 4 + C, N]
        val shape = shapes[0]
        val channels = shape[1]
        val numAnchors = shape[2]
        val numClasses = channels - 4
        val merged = outputs[0]
        val boxes = merged.copyOfRange(0, 4 * numAnchors)
        val scores = merged.copyOfRange(4 * numAnchors, channels * numAnchors)
        return DecodedArrays(boxes, scores, numAnchors, numClasses)
    }

    override fun close() = engine.close()

    companion object {
        const val CONF_THRESHOLD = 0.35f
        const val IOU_THRESHOLD = 0.45f
        const val MAX_DETECTIONS = 8

        private val COCO_FRUIT_MAP = mapOf(
            46 to FruitType.BANANA,
            47 to FruitType.APPLE,
            49 to FruitType.ORANGE
        )

        fun iou(a: RectF, b: RectF): Float {
            val w = max(0f, min(a.right, b.right) - max(a.left, b.left))
            val h = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
            val inter = w * h
            val union = a.width() * a.height() + b.width() * b.height() - inter
            return if (union > 0f) inter / union else 0f
        }
    }
}
