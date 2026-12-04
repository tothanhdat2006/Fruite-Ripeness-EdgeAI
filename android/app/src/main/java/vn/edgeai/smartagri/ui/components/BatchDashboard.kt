package vn.edgeai.smartagri.ui.components

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import vn.edgeai.smartagri.domain.AlertLevel
import vn.edgeai.smartagri.domain.BatchSummary
import vn.edgeai.smartagri.domain.RipenessStage

@Composable
fun BatchDashboard(
    summary: BatchSummary,
    modifier: Modifier = Modifier
) {
    val alertColor = when (summary.alertLevel) {
        AlertLevel.CRITICAL -> Color(0xFFD32F2F)
        AlertLevel.WARNING -> Color(0xFFEF6C00)
        AlertLevel.READY -> Color(0xFF2E7D32)
        AlertLevel.WAIT -> Color(0xFF0277BD)
        AlertLevel.NONE -> Color(0xFF546E7A)
    }

    Card(
        modifier = modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface.copy(alpha = 0.94f))
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Phân tích lô hàng (${summary.totalCount} quả)",
                    style = MaterialTheme.typography.titleMedium,
                    fontWeight = FontWeight.Bold
                )
                if (summary.totalCount > 0) {
                    Text(
                        text = "${summary.ripeRatioPercent.toInt()}% chín chuẩn",
                        style = MaterialTheme.typography.labelLarge,
                        color = Color(0xFF2E7D32),
                        fontWeight = FontWeight.SemiBold
                    )
                }
            }

            // Stage count pills
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                RipenessStage.entries.forEach { stage ->
                    val count = summary.countsByStage[stage] ?: 0
                    Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                        Box(
                            modifier = Modifier
                                .size(10.dp)
                                .clip(CircleShape)
                                .background(Color(stage.colorHex))
                        )
                        Text(
                            text = "${stage.viName}: $count",
                            style = MaterialTheme.typography.labelMedium
                        )
                    }
                }
            }

            // Alert banner
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .clip(RoundedCornerShape(10.dp))
                    .background(alertColor.copy(alpha = 0.14f))
                    .padding(horizontal = 10.dp, vertical = 8.dp)
            ) {
                Text(
                    text = summary.alertMessage,
                    style = MaterialTheme.typography.bodySmall,
                    color = alertColor,
                    fontWeight = FontWeight.SemiBold
                )
            }

            if (summary.recommendations.isNotEmpty()) {
                Spacer(Modifier.height(2.dp))
                summary.recommendations.take(2).forEach { rec ->
                    Text(
                        text = "• $rec",
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
            }
        }
    }
}
