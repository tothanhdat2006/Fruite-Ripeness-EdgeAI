package vn.edgeai.smartagri.ml

import android.content.Context
import com.qualcomm.qti.QnnDelegate
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Delegate
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.GpuDelegate
import vn.edgeai.smartagri.domain.ActiveBackend
import vn.edgeai.smartagri.domain.BackendMode
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * TFLite + Qualcomm QNN HTP Delegate engine with automatic fallback:
 *   QNN HTP (NPU) -> TFLite GPU -> CPU (XNNPACK 4 threads)
 * Pre-allocates I/O buffers once to avoid GC pauses during real-time CameraX streaming.
 */
class NpuEngine(
    context: Context,
    assetPath: String,
    preferredMode: BackendMode = BackendMode.AUTO
) : AutoCloseable {

    private val interpreter: Interpreter
    private val activeDelegate: Delegate?
    val activeBackend: ActiveBackend

    private val inputBuffer: ByteBuffer
    private val outputBuffers: MutableMap<Int, Any> = HashMap()
    private val inputShape: IntArray
    private val inputType: DataType
    private val inScale: Float
    private val inZeroPoint: Int
    private val outputCount: Int

    var lastInferenceMs: Double = 0.0
        private set

    init {
        val modelBuffer = loadMappedModel(context, assetPath)
        val (interp, delegate, backend) = createInterpreterWithFallback(context, modelBuffer, preferredMode)
        interpreter = interp
        activeDelegate = delegate
        activeBackend = backend

        val inTensor = interpreter.getInputTensor(0)
        inputShape = inTensor.shape()
        inputType = inTensor.dataType()
        inScale = inTensor.quantizationParams().scale
        inZeroPoint = inTensor.quantizationParams().zeroPoint
        inputBuffer = ByteBuffer.allocateDirect(inTensor.numBytes()).order(ByteOrder.nativeOrder())

        outputCount = interpreter.outputTensorCount
        for (i in 0 until outputCount) {
            val outTensor = interpreter.getOutputTensor(i)
            outputBuffers[i] = ByteBuffer.allocateDirect(outTensor.numBytes()).order(ByteOrder.nativeOrder())
        }
    }

    fun getInputShape(): IntArray = inputShape.copyOf()

    fun getOutputShapes(): List<IntArray> =
        (0 until outputCount).map { interpreter.getOutputTensor(it).shape().copyOf() }

    /**
     * Run single inference for live CameraX streaming.
     * [inputFloats] must be normalized to [0f..1f] matching [inputShape].
     */
    fun runOnce(inputFloats: FloatArray): Array<FloatArray> {
        fillInputBuffer(inputFloats)
        rewindOutputs()
        val t0 = System.nanoTime()
        interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputBuffers)
        lastInferenceMs = (System.nanoTime() - t0) / 1e6
        return readOutputsAsFloat()
    }

    /**
     * Run [runs] iterations and record median latency (ms) for reproducible benchmarking.
     */
    fun runBenchmark(inputFloats: FloatArray, runs: Int = 20): Array<FloatArray> {
        fillInputBuffer(inputFloats)
        val times = DoubleArray(runs)
        for (k in 0 until runs) {
            inputBuffer.rewind()
            rewindOutputs()
            val t0 = System.nanoTime()
            interpreter.runForMultipleInputsOutputs(arrayOf(inputBuffer), outputBuffers)
            times[k] = (System.nanoTime() - t0) / 1e6
        }
        times.sort()
        lastInferenceMs = times[runs / 2]
        return readOutputsAsFloat()
    }

    private fun fillInputBuffer(inputFloats: FloatArray) {
        inputBuffer.rewind()
        when (inputType) {
            DataType.FLOAT32 -> {
                for (v in inputFloats) inputBuffer.putFloat(v)
            }
            DataType.UINT8 -> {
                val invScale = if (inScale > 0f) 1f / inScale else 255f
                for (v in inputFloats) {
                    val q = (v * invScale).roundToInt() + inZeroPoint
                    inputBuffer.put(max(0, min(255, q)).toByte())
                }
            }
            DataType.INT8 -> {
                val invScale = if (inScale > 0f) 1f / inScale else 255f
                for (v in inputFloats) {
                    val q = (v * invScale).roundToInt() + inZeroPoint
                    inputBuffer.put(max(-128, min(127, q)).toByte())
                }
            }
            else -> {
                for (v in inputFloats) inputBuffer.putFloat(v)
            }
        }
        inputBuffer.rewind()
    }

    private fun rewindOutputs() {
        for (buf in outputBuffers.values) {
            (buf as ByteBuffer).rewind()
        }
    }

    private fun readOutputsAsFloat(): Array<FloatArray> {
        return Array(outputCount) { i ->
            val tensor = interpreter.getOutputTensor(i)
            val buf = outputBuffers[i] as ByteBuffer
            buf.rewind()
            val scale = tensor.quantizationParams().scale
            val zp = tensor.quantizationParams().zeroPoint
            val n = tensor.numElements()
            val out = FloatArray(n)
            when (tensor.dataType()) {
                DataType.FLOAT32 -> {
                    for (j in 0 until n) out[j] = buf.getFloat()
                }
                DataType.UINT8 -> {
                    for (j in 0 until n) {
                        val q = buf.get().toInt() and 0xFF
                        out[j] = if (scale == 0f) q.toFloat() else scale * (q - zp)
                    }
                }
                DataType.INT8 -> {
                    for (j in 0 until n) {
                        val q = buf.get().toInt()
                        out[j] = if (scale == 0f) q.toFloat() else scale * (q - zp)
                    }
                }
                else -> {
                    for (j in 0 until n) out[j] = buf.getFloat()
                }
            }
            out
        }
    }

    override fun close() {
        interpreter.close()
        activeDelegate?.close()
    }

    companion object {
        private fun loadMappedModel(context: Context, assetPath: String): MappedByteBuffer {
            context.assets.openFd(assetPath).use { fd ->
                FileInputStream(fd.fileDescriptor).channel.use { ch ->
                    return ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                }
            }
        }

        private fun createInterpreterWithFallback(
            context: Context,
            model: MappedByteBuffer,
            mode: BackendMode
        ): Triple<Interpreter, Delegate?, ActiveBackend> {
            val order = when (mode) {
                BackendMode.AUTO -> listOf(ActiveBackend.NPU_QNN_HTP, ActiveBackend.GPU_DELEGATE, ActiveBackend.CPU_XNNPACK)
                BackendMode.NPU -> listOf(ActiveBackend.NPU_QNN_HTP, ActiveBackend.CPU_XNNPACK)
                BackendMode.GPU -> listOf(ActiveBackend.GPU_DELEGATE, ActiveBackend.CPU_XNNPACK)
                BackendMode.CPU -> listOf(ActiveBackend.CPU_XNNPACK)
            }

            for (candidate in order) {
                try {
                    when (candidate) {
                        ActiveBackend.NPU_QNN_HTP -> {
                            val opts = QnnDelegate.Options().apply {
                                setBackendType(QnnDelegate.Options.BackendType.HTP_BACKEND)
                                setSkelLibraryDir(context.applicationInfo.nativeLibraryDir)
                                setHtpPerformanceMode(QnnDelegate.Options.HtpPerformanceMode.HTP_PERFORMANCE_BURST)
                            }
                            val delegate = QnnDelegate(opts)
                            val interp = Interpreter(model, Interpreter.Options().addDelegate(delegate))
                            return Triple(interp, delegate, ActiveBackend.NPU_QNN_HTP)
                        }
                        ActiveBackend.GPU_DELEGATE -> {
                            val delegate = GpuDelegate()
                            val interp = Interpreter(model, Interpreter.Options().addDelegate(delegate))
                            return Triple(interp, delegate, ActiveBackend.GPU_DELEGATE)
                        }
                        ActiveBackend.CPU_XNNPACK -> {
                            val interpOpts = Interpreter.Options().apply {
                                setNumThreads(4)
                                setUseXNNPACK(true)
                            }
                            return Triple(Interpreter(model, interpOpts), null, ActiveBackend.CPU_XNNPACK)
                        }
                        ActiveBackend.UNAVAILABLE -> Unit
                    }
                } catch (_: Throwable) {
                    // Try next backend in fallback chain
                }
            }
            return Triple(Interpreter(model, Interpreter.Options().setNumThreads(4)), null, ActiveBackend.CPU_XNNPACK)
        }
    }
}
