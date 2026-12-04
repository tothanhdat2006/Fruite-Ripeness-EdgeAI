package vn.edgeai.smartagri.domain

/**
 * Smart Agriculture decision & recommendation engine.
 * Converts raw detections into batch quality metrics, spoilage alerts, and shelf-life guidance.
 */
object HarvestAdvisor {

    fun analyzeBatch(detections: List<DetectedFruit>): BatchSummary {
        if (detections.isEmpty()) {
            return BatchSummary(
                totalCount = 0,
                countsByStage = emptyMap(),
                countsByFruit = emptyMap(),
                ripeRatioPercent = 0f,
                rottenCount = 0,
                alertLevel = AlertLevel.NONE,
                alertMessage = "Đưa camera hướng vào khay trái cây để bắt đầu phân tích.",
                recommendations = emptyList()
            )
        }

        val byStage = RipenessStage.entries.associateWith { s -> detections.count { it.ripeness == s } }
        val byFruit = FruitType.entries.associateWith { f -> detections.count { it.fruit == f } }
            .filterValues { it > 0 }

        val total = detections.size
        val ripeCount = byStage[RipenessStage.RIPE] ?: 0
        val unripeCount = byStage[RipenessStage.UNRIPE] ?: 0
        val overripeCount = byStage[RipenessStage.OVERRIPE] ?: 0
        val rottenCount = byStage[RipenessStage.ROTTEN] ?: 0
        val ripeRatio = ripeCount * 100f / total

        val (level, msg) = when {
            rottenCount > 0 -> AlertLevel.CRITICAL to
                "CẢNH BÁO: Phát hiện $rottenCount quả hư hỏng! Cần loại bỏ ngay để tránh lây lan nấm mốc & khí ethylene."
            overripeCount > total / 2 -> AlertLevel.WARNING to
                "Có $overripeCount/$total quả quá chín — Ưu tiên tiêu thụ hoặc chế biến trong 24 giờ."
            ripeCount >= unripeCount -> AlertLevel.READY to
                "Lô hàng đạt ${"%.0f".format(ripeRatio)}% chín chuẩn — Sẵn sàng thu hoạch / bày bán."
            else -> AlertLevel.WAIT to
                "Đa số còn xanh ($unripeCount/$total) — Tiếp tục ủ hoặc chờ thu hoạch thêm 2–4 ngày."
        }

        val recs = detections
            .map { it.fruit to it.ripeness }
            .distinct()
            .map { (fruit, stage) -> "${fruit.viName} (${stage.viName}): ${guidanceFor(fruit, stage)}" }

        return BatchSummary(
            totalCount = total,
            countsByStage = byStage,
            countsByFruit = byFruit,
            ripeRatioPercent = ripeRatio,
            rottenCount = rottenCount,
            alertLevel = level,
            alertMessage = msg,
            recommendations = recs
        )
    }

    fun guidanceFor(fruit: FruitType, stage: RipenessStage): String = when (stage) {
        RipenessStage.UNRIPE -> when (fruit) {
            FruitType.BANANA -> "Ủ nhiệt độ phòng 20–25°C, thu hoạch/bán sau 2–3 ngày."
            FruitType.TOMATO, FruitType.PINEAPPLE -> "Để nơi thoáng mát tránh nắng gắt, chín sau 2–4 ngày."
            FruitType.APPLE, FruitType.ORANGE, FruitType.GRAPE, FruitType.WATERMELON -> "Chưa đạt độ ngọt tối ưu, bảo quản thoáng khí."
        }
        RipenessStage.RIPE -> when (fruit) {
            FruitType.BANANA -> "Đạt chuẩn thương phẩm, bảo quản 13–15°C (3–5 ngày)."
            FruitType.APPLE, FruitType.GRAPE -> "Đạt chuẩn thu hoạch, bảo quản mát 1–4°C giữ giòn tươi."
            FruitType.ORANGE -> "Đủ độ chín & mọng nước, bảo quản mát 4–8°C (1–2 tuần)."
            FruitType.TOMATO, FruitType.PINEAPPLE, FruitType.WATERMELON -> "Chín đạt chuẩn, bảo quản mát 8–12°C dùng trong 4–7 ngày."
        }
        RipenessStage.OVERRIPE -> "Sắp xuống chất lượng, ưu tiên bán giảm giá hoặc chế biến nước ép/sinh tố trong 24h."
        RipenessStage.ROTTEN -> "Loại bỏ ngay khỏi khay, vệ sinh bề mặt tiếp xúc để tránh lây mốc."
    }
}
