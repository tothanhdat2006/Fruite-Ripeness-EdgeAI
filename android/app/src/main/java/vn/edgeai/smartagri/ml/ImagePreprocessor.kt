package vn.edgeai.smartagri.ml

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.RectF
import androidx.camera.core.ImageProxy
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Image preprocessing utilities:
 *  - CameraX ImageProxy -> rotated ARGB_8888 Bitmap
 *  - Letterbox resize (preserve aspect ratio, gray 114 padding)
 *  - ROI crop with margin for Stage 2 Ripeness Classifier
 *  - Lightweight HSV pigment analysis for explainable ripeness cues
 */
object ImagePreprocessor {

    data class LetterboxResult(
        val tensorData: FloatArray,
        val scale: Float,
        val padX: Int,
        val padY: Int,
        val origWidth: Int,
        val origHeight: Int
    )

    fun imageProxyToBitmap(image: ImageProxy): Bitmap {
        val raw = image.toBitmap()
        val rot = image.imageInfo.rotationDegrees
        if (rot == 0) return raw
        val matrix = Matrix().apply { postRotate(rot.toFloat()) }
        val rotated = Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, matrix, true)
        if (rotated != raw) raw.recycle()
        return rotated
    }

    fun letterbox(src: Bitmap, targetSize: Int, nchw: Boolean): LetterboxResult {
        val w = src.width
        val h = src.height
        val r = targetSize.toFloat() / max(w, h)
        val nw = max(1, (w * r).roundToInt())
        val nh = max(1, (h * r).roundToInt())
        val padX = (targetSize - nw) / 2
        val padY = (targetSize - nh) / 2

        val canvasBitmap = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(canvasBitmap)
        canvas.drawColor(Color.rgb(114, 114, 114))
        val scaled = Bitmap.createScaledBitmap(src, nw, nh, true)
        canvas.drawBitmap(scaled, padX.toFloat(), padY.toFloat(), null)
        if (scaled != src) scaled.recycle()

        val tensor = bitmapToFloatArray(canvasBitmap, targetSize, targetSize, nchw)
        canvasBitmap.recycle()
        return LetterboxResult(tensor, r, padX, padY, w, h)
    }

    fun cropRoi(src: Bitmap, normBox: RectF, targetSize: Int, nchw: Boolean, marginRatio: Float = 0.08f): Pair<FloatArray, Bitmap> {
        val w = src.width
        val h = src.height
        val bw = (normBox.right - normBox.left) * w
        val bh = (normBox.bottom - normBox.top) * h
        val mx = bw * marginRatio
        val my = bh * marginRatio

        val left = max(0, (normBox.left * w - mx).roundToInt())
        val top = max(0, (normBox.top * h - my).roundToInt())
        val right = min(w, (normBox.right * w + mx).roundToInt())
        val bottom = min(h, (normBox.bottom * h + my).roundToInt())

        val cw = max(1, right - left)
        val ch = max(1, bottom - top)
        val cropped = Bitmap.createBitmap(src, left, top, cw, ch)
        val resized = Bitmap.createScaledBitmap(cropped, targetSize, targetSize, true)
        if (cropped != resized) cropped.recycle()

        val tensor = bitmapToFloatArray(resized, targetSize, targetSize, nchw)
        return tensor to resized
    }

    fun bitmapToFloatArray(bmp: Bitmap, w: Int, h: Int, nchw: Boolean): FloatArray {
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        val out = FloatArray(w * h * 3)
        if (nchw) {
            val plane = w * h
            for (i in 0 until plane) {
                val p = pixels[i]
                out[i] = ((p shr 16) and 0xFF) / 255f
                out[plane + i] = ((p shr 8) and 0xFF) / 255f
                out[2 * plane + i] = (p and 0xFF) / 255f
            }
        } else {
            for (i in pixels.indices) {
                val p = pixels[i]
                out[i * 3] = ((p shr 16) and 0xFF) / 255f
                out[i * 3 + 1] = ((p shr 8) and 0xFF) / 255f
                out[i * 3 + 2] = (p and 0xFF) / 255f
            }
        }
        return out
    }

    /**
     * Computes simple HSV pigment summary (green vs yellow/red vs dark-brown spots)
     * in the central 60% of the fruit ROI for explainability.
     */
    fun analyzeHsvCues(roi: Bitmap): String {
        val w = roi.width
        val h = roi.height
        val hsv = FloatArray(3)
        var green = 0
        var yellowRed = 0
        var dark = 0
        var total = 0

        val x0 = w / 5
        val x1 = (w * 4) / 5
        val y0 = h / 5
        val y1 = (h * 4) / 5

        for (y in y0 until y1 step 4) {
            for (x in x0 until x1 step 4) {
                Color.colorToHSV(roi.getPixel(x, y), hsv)
                val hue = hsv[0]
                val sat = hsv[1]
                val valV = hsv[2]
                total++
                when {
                    valV < 0.25f -> dark++
                    sat > 0.25f && hue in 65f..165f -> green++
                    sat > 0.25f && (hue < 65f || hue > 330f) -> yellowRed++
                }
            }
        }
        if (total == 0) return ""
        val gPct = green * 100 / total
        val yPct = yellowRed * 100 / total
        val dPct = dark * 100 / total
        return "Xanh $gPct% · Vàng/Đỏ $yPct% · Đốm sậm $dPct%"
    }
}
