package vn.edgeai.smartagri.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import vn.edgeai.smartagri.ui.components.BatchDashboard
import vn.edgeai.smartagri.ui.components.DetectionOverlay

@Composable
fun GalleryBenchmarkScreen(
    state: SmartAgriUiState,
    onPickImage: (Uri) -> Unit,
    onNextSample: () -> Unit,
    onRunBenchmark: () -> Unit
) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) onPickImage(uri)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(12.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // Preview image + overlay
        val bmp = state.galleryBitmap
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(if (bmp != null) bmp.width.toFloat() / bmp.height.toFloat() else 4f / 3f)
                .clip(RoundedCornerShape(14.dp))
                .background(Color(0xFF1E1E1E)),
            contentAlignment = Alignment.Center
        ) {
            if (bmp != null) {
                Image(
                    bitmap = bmp.asImageBitmap(),
                    contentDescription = "Ảnh kiểm thử",
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.FillBounds
                )
                DetectionOverlay(detections = state.galleryDetections)
            } else {
                Text("Chọn ảnh từ Gallery để kiểm thử & benchmark", color = Color.LightGray)
            }
        }

        // Action buttons
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            OutlinedButton(onClick = onNextSample, modifier = Modifier.weight(1f)) {
                Text("Ảnh mẫu")
            }
            OutlinedButton(onClick = { picker.launch("image/*") }, modifier = Modifier.weight(1f)) {
                Text("Chọn Gallery")
            }
            Button(
                onClick = onRunBenchmark,
                enabled = bmp != null && !state.isBenchmarking,
                modifier = Modifier.weight(1.2f)
            ) {
                if (state.isBenchmarking) {
                    CircularProgressIndicator(strokeWidth = 2.dp)
                } else {
                    Text("So sánh 3 Backend")
                }
            }
        }

        // Single-run timing card
        Card(modifier = Modifier.fillMaxWidth()) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Thông số suy luận hiện tại", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                Text(
                    text = "Backend: ${state.galleryMetrics.activeBackend.badge} | Stage 1 (YOLO): ${"%.2f".format(state.galleryMetrics.stage1Ms)} ms | Stage 2 (Cls): ${"%.2f".format(state.galleryMetrics.stage2Ms)} ms | Total: ${"%.2f".format(state.galleryMetrics.totalMs)} ms",
                    style = MaterialTheme.typography.bodySmall
                )
                state.galleryMetrics.modelNotice?.let {
                    Text(text = it, style = MaterialTheme.typography.labelSmall, color = Color(0xFFE65100))
                }
            }
        }

        // Benchmark comparison table (20x median per backend)
        if (state.benchmarkRows.isNotEmpty()) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Bảng đối chuẩn 20 vòng (Median ms)", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    state.benchmarkRows.forEach { row ->
                        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                            Text("${row.mode.name} (${row.actualBackend})", fontWeight = FontWeight.Medium, style = MaterialTheme.typography.bodySmall)
                            Text(
                                text = "S1: ${"%.2f".format(row.stage1Ms)} | S2: ${"%.2f".format(row.stage2Ms)} | Tổng: ${"%.2f".format(row.totalMs)} ms",
                                style = MaterialTheme.typography.bodySmall
                            )
                        }
                    }
                }
            }
        }

        BatchDashboard(summary = state.gallerySummary)

        // Detailed per-fruit breakdown
        if (state.galleryDetections.isNotEmpty()) {
            Card(modifier = Modifier.fillMaxWidth()) {
                Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Chi tiết từng quả", style = MaterialTheme.typography.titleSmall, fontWeight = FontWeight.Bold)
                    state.galleryDetections.forEach { d ->
                        Text(
                            text = "#${d.id} ${d.fruit.viName} · ${d.ripeness.viName} (${(d.ripenessConfidence * 100).toInt()}%) — ${d.hsvHint}",
                            style = MaterialTheme.typography.bodySmall
                        )
                    }
                }
            }
        }
    }
}
