package vn.edgeai.smartagri.ml

import android.content.Context
import android.graphics.Bitmap
import vn.edgeai.smartagri.domain.ActiveBackend
import vn.edgeai.smartagri.domain.BackendMode
import vn.edgeai.smartagri.domain.FruitType
import vn.edgeai.smartagri.domain.RipenessStage
import kotlin.math.exp
import kotlin.math.max

/**
 * Stage 2: MobileNetV3-Large Ripeness Classifier (W8A8 TFLite).
 * Applies Fruit-Aware Logit Masking: restricts softmax to the 4 ripeness stages
 * matching Stage 1's detected fruit class (e.g., banana_*), eliminating cross-fruit confusion.
 */
class RipenessClassifier(
    context: Context,
    modelAssetPath: String,
    private val labels: List<String>,
    preferredMode: BackendMode = BackendMode.AUTO
) : AutoCloseable {

    data class RipenessResult(
        val stage: RipenessStage,
        val confidence: Float,
        val stageProbs: FloatArray,
        val hsvHint: String
    )

    private val engine = NpuEngine(context, modelAssetPath, preferredMode)
    private val inputShape = engine.getInputShape() // [1,3,224,224] or [1,224,224,3]
    private val isNchw = inputShape.size == 4 && inputShape[1] == 3
    private val inputSize = if (isNchw) inputShape[2] else inputShape[1]

    val activeBackend: ActiveBackend get() = engine.activeBackend
    val lastInferenceMs: Double get() = engine.lastInferenceMs

    fun classify(fullImage: Bitmap, det: FruitDetector.RawDetection): RipenessResult {
        val (tensor, roiBitmap) = ImagePreprocessor.cropRoi(fullImage, det.bboxNormalized, inputSize, isNchw)
        val hsvHint = ImagePreprocessor.analyzeHsvCues(roiBitmap)
        roiBitmap.recycle()

        val logits = engine.runOnce(tensor)[0]
        val maskedProbs = maskAndSoftmax(logits, det.fruit, labels)
        val bestIdx = maskedProbs.indices.maxByOrNull { maskedProbs[it] } ?: 1
        return RipenessResult(
            stage = RipenessStage.entries[bestIdx],
            confidence = maskedProbs[bestIdx],
            stageProbs = maskedProbs,
            hsvHint = hsvHint
        )
    }

    override fun close() = engine.close()

    companion object {
        /**
         * Pure function (unit-testable): masks 16-class joint logits to the 4 ripeness stages
         * belonging to [fruit] and computes softmax probabilities [unripe, ripe, overripe, rotten].
         */
        fun maskAndSoftmax(logits: FloatArray, fruit: FruitType, labels: List<String>): FloatArray {
            val stageLogits = FloatArray(4) { Float.NEGATIVE_INFINITY }
            for (i in labels.indices) {
                if (i >= logits.size) break
                val parts = labels[i].lowercase().split("_")
                if (parts.size >= 2 && parts[0] == fruit.id) {
                    val stage = RipenessStage.fromId(parts[1])
                    stageLogits[stage.ordinal] = logits[i]
                }
            }
            // Fallback if labels are generic stage names (e.g. ["overripe", "ripe", "unripe"])
            if (stageLogits.all { it == Float.NEGATIVE_INFINITY }) {
                for (i in labels.indices) {
                    if (i >= logits.size) break
                    val stage = RipenessStage.entries.firstOrNull {
                        it.id.equals(labels[i].trim(), ignoreCase = true)
                    } ?: continue
                    stageLogits[stage.ordinal] = logits[i]
                }
            }
            val maxVal = stageLogits.maxOrNull() ?: 0f
            val exps = FloatArray(4)
            var sum = 0f
            for (i in 0 until 4) {
                val e = if (stageLogits[i] == Float.NEGATIVE_INFINITY) 0f else exp((stageLogits[i] - maxVal).toDouble()).toFloat()
                exps[i] = e
                sum += e
            }
            if (sum <= 0f) return floatArrayOf(0.25f, 0.25f, 0.25f, 0.25f)
            return FloatArray(4) { exps[it] / sum }
        }
    }
}
