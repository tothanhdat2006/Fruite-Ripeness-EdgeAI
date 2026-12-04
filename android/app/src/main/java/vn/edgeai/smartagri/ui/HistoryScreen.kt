package vn.edgeai.smartagri.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.Card
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import vn.edgeai.smartagri.domain.ScanRecord
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HistoryScreen(
    records: List<ScanRecord>,
    onClearHistory: () -> Unit
) {
    val fmt = remember { SimpleDateFormat("dd/MM HH:mm:ss", Locale.getDefault()) }

    Column(modifier = Modifier.fillMaxSize().padding(12.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth().padding(bottom = 8.dp),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text("Nhật ký kiểm tra lô hàng", style = MaterialTheme.typography.titleMedium, fontWeight = FontWeight.Bold)
            if (records.isNotEmpty()) {
                OutlinedButton(onClick = onClearHistory) { Text("Xóa hết") }
            }
        }

        if (records.isEmpty()) {
            BoxEmptyHistory()
        } else {
            LazyColumn(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                items(records) { rec ->
                    Card(modifier = Modifier.fillMaxWidth()) {
                        Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                                Text(fmt.format(Date(rec.timestampMs)), fontWeight = FontWeight.Bold, style = MaterialTheme.typography.labelLarge)
                                Text("${rec.backend} · ${"%.1f".format(rec.totalMs)} ms", style = MaterialTheme.typography.labelMedium)
                            }
                            Text(
                                text = "Tổng: ${rec.totalCount} | Xanh: ${rec.unripeCount} | Chín: ${rec.ripeCount} | Quá chín: ${rec.overripeCount} | Hỏng: ${rec.rottenCount}",
                                style = MaterialTheme.typography.bodySmall
                            )
                            Text(rec.summaryText, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun BoxEmptyHistory() {
    Column(
        modifier = Modifier.fillMaxSize(),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Text("Chưa có lô hàng nào được lưu.", style = MaterialTheme.typography.bodyMedium)
        Text("Nhấn nút Bookmark ở tab Camera để lưu kết quả.", style = MaterialTheme.typography.bodySmall)
    }
}
