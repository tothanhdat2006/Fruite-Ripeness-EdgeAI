package vn.edgeai.smartagri.ui

import android.app.Application
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import androidx.camera.core.ImageProxy
import androidx.lifecycle.AndroidViewModel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import vn.edgeai.smartagri.domain.AlertLevel
import vn.edgeai.smartagri.domain.BackendMode
import vn.edgeai.smartagri.domain.BatchSummary
import vn.edgeai.smartagri.domain.DetectedFruit
import vn.edgeai.smartagri.domain.HarvestAdvisor
import vn.edgeai.smartagri.domain.PerformanceMetrics
import vn.edgeai.smartagri.domain.RipenessStage
import vn.edgeai.smartagri.domain.ScanHistoryRepository
import vn.edgeai.smartagri.domain.ScanRecord
import vn.edgeai.smartagri.ml.ImagePreprocessor
import vn.edgeai.smartagri.ml.SmartAgriPipeline
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

data class BenchmarkRow(
    val mode: BackendMode,
    val actualBackend: String,
    val stage1Ms: Double,
    val stage2Ms: Double,
    val totalMs: Double
)

data class SmartAgriUiState(
    val backendMode: BackendMode = BackendMode.AUTO,
    val liveDetections: List<DetectedFruit> = emptyList(),
    val liveSummary: BatchSummary = HarvestAdvisor.analyzeBatch(emptyList()),
    val liveMetrics: PerformanceMetrics = PerformanceMetrics(),
    val galleryBitmap: Bitmap? = null,
    val galleryDetections: List<DetectedFruit> = emptyList(),
    val gallerySummary: BatchSummary = HarvestAdvisor.analyzeBatch(emptyList()),
    val galleryMetrics: PerformanceMetrics = PerformanceMetrics(),
    val benchmarkRows: List<BenchmarkRow> = emptyList(),
    val isBenchmarking: Boolean = false,
    val history: List<ScanRecord> = emptyList(),
    val statusBanner: String? = null
)

class SmartAgriViewModel(app: Application) : AndroidViewModel(app) {

    private val pipeline = SmartAgriPipeline(app)
    private val historyRepo = ScanHistoryRepository(app)
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val isLiveBusy = AtomicBoolean(false)
    private var lastHapticMs = 0L

    private val _uiState = MutableStateFlow(
        SmartAgriUiState(history = historyRepo.loadAll())
    )
    val uiState: StateFlow<SmartAgriUiState> = _uiState.asStateFlow()

    init {
        loadNextSampleImage()
    }

    fun setBackendMode(mode: BackendMode) {
        _uiState.update { it.copy(backendMode = mode) }
        inferenceExecutor.execute {
            pipeline.setBackendMode(mode)
        }
    }

    fun cycleBackendMode() {
        val all = BackendMode.entries
        val next = all[(all.indexOf(_uiState.value.backendMode) + 1) % all.size]
        setBackendMode(next)
    }

    fun analyzeCameraFrame(imageProxy: ImageProxy) {
        if (!isLiveBusy.compareAndSet(false, true)) {
            imageProxy.close()
            return
        }
        try {
            val bitmap = ImagePreprocessor.imageProxyToBitmap(imageProxy)
            imageProxy.close()
            val out = pipeline.process(bitmap, useTemporalSmoothing = true, benchmarkRuns = 1)
            bitmap.recycle()

            if (out.summary.alertLevel == AlertLevel.CRITICAL) {
                triggerHapticWarning()
            }

            _uiState.update {
                it.copy(
                    liveDetections = out.detections,
                    liveSummary = out.summary,
                    liveMetrics = out.metrics
                )
            }
        } catch (_: Throwable) {
            imageProxy.close()
        } finally {
            isLiveBusy.set(false)
        }
    }

    fun loadNextSampleImage() {
        val ctx = getApplication<Application>()
        val files = ctx.assets.list("samples")?.sorted().orEmpty()
        if (files.isEmpty()) return
        val current = _uiState.value.galleryBitmap
        val nextName = files.first()
        ctx.assets.open("samples/$nextName").use { stream ->
            val bmp = BitmapFactory.decodeStream(stream)?.copy(Bitmap.Config.ARGB_8888, false)
            if (bmp != null) {
                _uiState.update { it.copy(galleryBitmap = bmp, benchmarkRows = emptyList()) }
                runGallerySingle(bmp)
                current?.recycle()
            }
        }
    }

    fun loadGalleryUri(uri: Uri) {
        val ctx = getApplication<Application>()
        ctx.contentResolver.openInputStream(uri)?.use { stream ->
            val bmp = BitmapFactory.decodeStream(stream)?.copy(Bitmap.Config.ARGB_8888, false)
            if (bmp != null) {
                _uiState.update { it.copy(galleryBitmap = bmp, benchmarkRows = emptyList()) }
                runGallerySingle(bmp)
            }
        }
    }

    fun runGallerySingle(bitmap: Bitmap? = _uiState.value.galleryBitmap) {
        val target = bitmap ?: return
        inferenceExecutor.execute {
            val out = pipeline.process(target, useTemporalSmoothing = false, benchmarkRuns = 1)
            _uiState.update {
                it.copy(
                    galleryDetections = out.detections,
                    gallerySummary = out.summary,
                    galleryMetrics = out.metrics
                )
            }
        }
    }

    fun runBackendBenchmarkComparison() {
        val target = _uiState.value.galleryBitmap ?: return
        _uiState.update { it.copy(isBenchmarking = true, benchmarkRows = emptyList()) }
        inferenceExecutor.execute {
            val modes = listOf(BackendMode.NPU, BackendMode.GPU, BackendMode.CPU)
            val rows = mutableListOf<BenchmarkRow>()
            for (mode in modes) {
                pipeline.setBackendMode(mode)
                val out = pipeline.process(target, useTemporalSmoothing = false, benchmarkRuns = 20)
                rows += BenchmarkRow(
                    mode = mode,
                    actualBackend = out.metrics.activeBackend.badge,
                    stage1Ms = out.metrics.stage1Ms,
                    stage2Ms = out.metrics.stage2Ms,
                    totalMs = out.metrics.totalMs
                )
            }
            // Restore user-selected mode
            pipeline.setBackendMode(_uiState.value.backendMode)
            _uiState.update { it.copy(isBenchmarking = false, benchmarkRows = rows) }
        }
    }

    fun saveLiveBatchToHistory() {
        val st = _uiState.value
        val sum = st.liveSummary
        if (sum.totalCount == 0) {
            _uiState.update { it.copy(statusBanner = "Chưa có trái cây nào trong khung hình để lưu.") }
            return
        }
        val rec = ScanRecord(
            timestampMs = System.currentTimeMillis(),
            totalCount = sum.totalCount,
            ripeCount = sum.countsByStage[RipenessStage.RIPE] ?: 0,
            unripeCount = sum.countsByStage[RipenessStage.UNRIPE] ?: 0,
            overripeCount = sum.countsByStage[RipenessStage.OVERRIPE] ?: 0,
            rottenCount = sum.rottenCount,
            backend = st.liveMetrics.activeBackend.badge,
            totalMs = st.liveMetrics.totalMs,
            summaryText = sum.alertMessage
        )
        historyRepo.append(rec)
        _uiState.update {
            it.copy(
                history = historyRepo.loadAll(),
                statusBanner = "Đã lưu lô hàng (${sum.totalCount} quả) vào Lịch sử."
            )
        }
    }

    fun clearStatusBanner() = _uiState.update { it.copy(statusBanner = null) }

    fun clearHistory() {
        historyRepo.clear()
        _uiState.update { it.copy(history = emptyList()) }
    }

    private fun triggerHapticWarning() {
        val now = System.currentTimeMillis()
        if (now - lastHapticMs < 3000L) return
        lastHapticMs = now
        val ctx = getApplication<Application>()
        val vibrator = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.S) {
            (ctx.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager).defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            ctx.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }
        vibrator.vibrate(VibrationEffect.createOneShot(140L, VibrationEffect.DEFAULT_AMPLITUDE))
    }

    override fun onCleared() {
        super.onCleared()
        inferenceExecutor.shutdown()
        pipeline.close()
    }
}
