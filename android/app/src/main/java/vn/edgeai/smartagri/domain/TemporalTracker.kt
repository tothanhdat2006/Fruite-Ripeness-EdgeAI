package vn.edgeai.smartagri.domain

import android.graphics.RectF
import kotlin.math.max
import kotlin.math.min

/**
 * Lightweight IoU tracker + Exponential Moving Average (EMA) smoothing on ripeness probabilities.
 * Prevents label flickering across consecutive CameraX frames.
 */
class TemporalTracker(
    private val alpha: Float = 0.4f,
    private val iouThreshold: Float = 0.4f,
    private val maxMissedFrames: Int = 5
) {
    private data class Track(
        val id: Int,
        var fruit: FruitType,
        var box: RectF,
        var smoothedProbs: FloatArray,
        var missed: Int = 0
    )

    private val tracks = mutableListOf<Track>()
    private var nextId = 1

    fun update(detections: List<DetectedFruit>): List<DetectedFruit> {
        val matchedTrackIds = mutableSetOf<Int>()
        val result = ArrayList<DetectedFruit>(detections.size)

        for (det in detections) {
            var bestTrack: Track? = null
            var bestIou = iouThreshold
            for (tr in tracks) {
                if (tr.id in matchedTrackIds || tr.fruit != det.fruit) continue
                val overlap = iou(tr.box, det.bboxNormalized)
                if (overlap >= bestIou) {
                    bestIou = overlap
                    bestTrack = tr
                }
            }

            if (bestTrack != null) {
                matchedTrackIds += bestTrack.id
                bestTrack.box = det.bboxNormalized
                bestTrack.missed = 0
                for (i in 0 until 4) {
                    bestTrack.smoothedProbs[i] =
                        alpha * det.ripenessProbs[i] + (1f - alpha) * bestTrack.smoothedProbs[i]
                }
                val bestIdx = bestTrack.smoothedProbs.indices.maxByOrNull { bestTrack.smoothedProbs[it] } ?: 1
                result += det.copy(
                    id = bestTrack.id,
                    ripeness = RipenessStage.entries[bestIdx],
                    ripenessConfidence = bestTrack.smoothedProbs[bestIdx],
                    ripenessProbs = bestTrack.smoothedProbs.copyOf()
                )
            } else {
                val id = nextId++
                val probs = det.ripenessProbs.copyOf()
                tracks += Track(id = id, fruit = det.fruit, box = det.bboxNormalized, smoothedProbs = probs)
                matchedTrackIds += id
                result += det.copy(id = id)
            }
        }

        val it = tracks.iterator()
        while (it.hasNext()) {
            val tr = it.next()
            if (tr.id !in matchedTrackIds) {
                tr.missed++
                if (tr.missed > maxMissedFrames) it.remove()
            }
        }
        return result
    }

    fun reset() {
        tracks.clear()
        nextId = 1
    }

    companion object {
        fun iou(a: RectF, b: RectF): Float {
            val interW = max(0f, min(a.right, b.right) - max(a.left, b.left))
            val interH = max(0f, min(a.bottom, b.bottom) - max(a.top, b.top))
            val inter = interW * interH
            if (inter <= 0f) return 0f
            val areaA = max(0f, a.right - a.left) * max(0f, a.bottom - a.top)
            val areaB = max(0f, b.right - b.left) * max(0f, b.bottom - b.top)
            val union = areaA + areaB - inter
            return if (union > 0f) inter / union else 0f
        }
    }
}
