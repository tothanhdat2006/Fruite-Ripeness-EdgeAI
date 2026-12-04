package vn.edgeai.smartagri.ui.components

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import vn.edgeai.smartagri.domain.DetectedFruit

@Composable
fun DetectionOverlay(
    detections: List<DetectedFruit>,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier.fillMaxSize()) {
        val textPaint = Paint().apply {
            color = android.graphics.Color.WHITE
            textSize = 34f
            isAntiAlias = true
            isFakeBoldText = true
        }
        val bgPaint = Paint().apply {
            style = Paint.Style.FILL
            isAntiAlias = true
        }

        for (det in detections) {
            val boxColor = Color(det.ripeness.colorHex)
            val left = det.bboxNormalized.left * size.width
            val top = det.bboxNormalized.top * size.height
            val right = det.bboxNormalized.right * size.width
            val bottom = det.bboxNormalized.bottom * size.height

            drawRoundRect(
                color = boxColor,
                topLeft = Offset(left, top),
                size = Size(right - left, bottom - top),
                cornerRadius = CornerRadius(14f, 14f),
                style = Stroke(width = 6f)
            )

            val label = "${det.fruit.viName} · ${det.ripeness.viName} ${(det.ripenessConfidence * 100).toInt()}%"
            val textWidth = textPaint.measureText(label)
            val padH = 12f
            val boxH = 44f
            val labelTop = (top - boxH).coerceAtLeast(0f)

            bgPaint.color = boxColor.copy(alpha = 0.88f).toArgb()
            drawContext.canvas.nativeCanvas.drawRoundRect(
                left,
                labelTop,
                left + textWidth + padH * 2,
                labelTop + boxH,
                10f,
                10f,
                bgPaint
            )
            drawContext.canvas.nativeCanvas.drawText(
                label,
                left + padH,
                labelTop + 31f,
                textPaint
            )
        }
    }
}
