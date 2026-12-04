package vn.edgeai.smartagri

import android.graphics.RectF
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import vn.edgeai.smartagri.domain.AlertLevel
import vn.edgeai.smartagri.domain.DetectedFruit
import vn.edgeai.smartagri.domain.FruitType
import vn.edgeai.smartagri.domain.HarvestAdvisor
import vn.edgeai.smartagri.domain.RipenessStage
import vn.edgeai.smartagri.domain.TemporalTracker
import vn.edgeai.smartagri.ml.RipenessClassifier

class SmartAgriDomainTest {

    @Test
    fun `maskAndSoftmax restricts probabilities to detected fruit`() {
        val labels = listOf(
            "apple_unripe", "apple_ripe", "apple_overripe", "apple_rotten",
            "banana_unripe", "banana_ripe", "banana_overripe", "banana_rotten"
        )
        // Apple unripe has highest raw logit (10.0), but Stage 1 detected BANANA
        val logits = floatArrayOf(10.0f, 1.0f, 0.5f, 0.2f, 0.1f, 5.0f, 1.0f, 0.2f)
        val probs = RipenessClassifier.maskAndSoftmax(logits, FruitType.BANANA, labels)

        assertEquals(4, probs.size)
        val bestStage = RipenessStage.entries[probs.indices.maxByOrNull { probs[it] }!!]
        assertEquals(RipenessStage.RIPE, bestStage)
        assertTrue(probs[RipenessStage.RIPE.ordinal] > 0.9f)
    }

    @Test
    fun `maskAndSoftmax maps generic 3-class labels by name`() {
        val labels = listOf("overripe", "ripe", "unripe")
        val logits = floatArrayOf(0.5f, 1.0f, 6.0f) // index 2 = unripe
        val probs = RipenessClassifier.maskAndSoftmax(logits, FruitType.BANANA, labels)
        assertEquals(4, probs.size)
        assertTrue(probs[RipenessStage.UNRIPE.ordinal] > 0.9f)
        assertEquals(0f, probs[RipenessStage.ROTTEN.ordinal], 0.0001f)
    }

    @Test
    fun `harvestAdvisor triggers critical alert when rotten fruit exists`() {
        val detections = listOf(
            DetectedFruit(1, FruitType.BANANA, 0.9f, RectF(0.1f, 0.1f, 0.3f, 0.3f), RipenessStage.RIPE, 0.9f),
            DetectedFruit(2, FruitType.APPLE, 0.85f, RectF(0.4f, 0.4f, 0.6f, 0.6f), RipenessStage.ROTTEN, 0.88f)
        )
        val summary = HarvestAdvisor.analyzeBatch(detections)
        assertEquals(AlertLevel.CRITICAL, summary.alertLevel)
        assertEquals(1, summary.rottenCount)
        assertEquals(50f, summary.ripeRatioPercent, 0.01f)
    }

    @Test
    fun `temporalTracker preserves track id and smooths probabilities`() {
        val tracker = TemporalTracker(alpha = 0.5f, iouThreshold = 0.4f)
        val f1 = listOf(
            DetectedFruit(
                id = 0,
                fruit = FruitType.TOMATO,
                detectionConfidence = 0.9f,
                bboxNormalized = RectF(0.2f, 0.2f, 0.5f, 0.5f),
                ripeness = RipenessStage.RIPE,
                ripenessConfidence = 0.8f,
                ripenessProbs = floatArrayOf(0.1f, 0.8f, 0.05f, 0.05f)
            )
        )
        val out1 = tracker.update(f1)
        val out2 = tracker.update(f1)
        assertEquals(out1[0].id, out2[0].id)
        assertEquals(0.8f, out2[0].ripenessConfidence, 0.01f)
    }
}
