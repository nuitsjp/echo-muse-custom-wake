package jp.nuits.echomuse.customwake

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder

internal const val SILERO_VAD_ASSET = "silero_vad_16k_op15.onnx"
internal const val VAD_SAMPLE_RATE = 16_000L
internal const val VAD_CHUNK_SAMPLES = 512 // 32 ms at 16 kHz
internal const val VAD_CONTEXT_SAMPLES = 64 // 4 ms STFT left context required by Silero VAD v5/v6
internal const val VAD_INPUT_SAMPLES = VAD_CONTEXT_SAMPLES + VAD_CHUNK_SAMPLES // 576
internal const val VAD_STATE_FLOATS = 2 * 1 * 128 // 256
internal const val VAD_RING_BLOCKS = 24 // 1.92 s covering 760 ms mel delay + 1.28 s wake window
internal const val VAD_RING_SAMPLES = VAD_RING_BLOCKS * PCM_BLOCK_16K // 30,720 samples (60 chunks)

internal data class VadWindowSummary(
    val isSpeech: Boolean,
    val strongChunks: Int,
    val softChunks: Int,
    val maxProb: Float,
    val cooldownBlocks: Int,
)

/**
 * Lazy 16 kHz Silero VAD v6 (`silero_vad_16k_op15.onnx`, MIT License) speech-presence gate.
 *
 * Pre-allocates direct native NIO buffers and reusable [OnnxTensor] wrappers so each window check
 * performs zero `OnnxTensor` or float-array heap allocations during standby and live testing.
 */
internal class SileroVadGate(load: (String) -> ByteArray) : Closeable {
    private val env = OrtEnvironment.getEnvironment()
    private val inputBuffer = ByteBuffer.allocateDirect(VAD_INPUT_SAMPLES * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val stateBuffer = ByteBuffer.allocateDirect(VAD_STATE_FLOATS * 4)
        .order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val srBuffer = ByteBuffer.allocateDirect(8)
        .order(ByteOrder.nativeOrder()).asLongBuffer().apply { put(0, VAD_SAMPLE_RATE) }

    private val session: OrtSession
    private val inputTensor: OnnxTensor
    private val stateTensor: OnnxTensor
    private val srTensor: OnnxTensor
    private val feed: Map<String, OnnxTensor>

    private val chunkWork = FloatArray(VAD_INPUT_SAMPLES)
    private val zeroState = FloatArray(VAD_STATE_FLOATS)
    private val nextState = FloatArray(VAD_STATE_FLOATS)

    internal var evaluationCount: Long = 0L
        private set

    init {
        val modelBytes = load(SILERO_VAD_ASSET)
        session = OrtSession.SessionOptions().use { opts ->
            opts.setIntraOpNumThreads(1)
            opts.setInterOpNumThreads(1)
            // Level-1 CSE in onnxruntime-android 1.24.3 armeabi-v7a issues an unaligned LDRD on SSO TensorProto::raw_data
            // for 1-element ConstantOfShape attributes (SIGBUS BUS_ADRALN on 32-bit ARMv7); NO_OPT skips graph transformers
            // with bit-identical VAD probabilities and faster session startup.
            opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.NO_OPT)
            env.createSession(modelBytes, opts)
        }
        var inT: OnnxTensor? = null
        var stT: OnnxTensor? = null
        var srT: OnnxTensor? = null
        try {
            inT = OnnxTensor.createTensor(env, inputBuffer, longArrayOf(1L, VAD_INPUT_SAMPLES.toLong()))
            stT = OnnxTensor.createTensor(env, stateBuffer, longArrayOf(2L, 1L, 128L))
            srT = OnnxTensor.createTensor(env, srBuffer, longArrayOf())
            inputTensor = inT
            stateTensor = stT
            srTensor = srT
            feed = mapOf(
                "input" to inputTensor,
                "state" to stateTensor,
                "sr" to srTensor,
            )
        } catch (e: Exception) {
            srT?.close()
            stT?.close()
            inT?.close()
            session.close()
            throw e
        }
    }

    internal fun resetCounters() {
        evaluationCount = 0L
    }

    private fun resetStreamState() {
        chunkWork.fill(0f)
        stateBuffer.rewind()
        stateBuffer.put(zeroState)
    }

    private fun stepChunkLoadedInWork(): Float {
        inputBuffer.rewind()
        inputBuffer.put(chunkWork)
        val prob: Float
        session.run(feed).use { result ->
            val outBuf = (result[0] as OnnxTensor).floatBuffer
            prob = outBuf.get(outBuf.position())
            val stOut = (result[1] as OnnxTensor).floatBuffer
            stOut.duplicate().get(nextState)
        }
        stateBuffer.rewind()
        stateBuffer.put(nextState)
        // Carry the last 64 samples of this 512-sample chunk into the STFT context prefix
        chunkWork.copyInto(
            destination = chunkWork,
            destinationOffset = 0,
            startIndex = VAD_CHUNK_SAMPLES,
            endIndex = VAD_INPUT_SAMPLES,
        )
        return prob
    }

    /**
     * Evaluates the most recent [filledSamples] inside circular buffer [ring] ending at [writePos].
     */
    fun verifyRing(ring: ShortArray, writePos: Int, filledSamples: Int): VadWindowSummary {
        val count = filledSamples.coerceIn(0, ring.size)
        val numChunks = count / VAD_CHUNK_SAMPLES
        if (numChunks < MIN_STRONG_CHUNKS) {
            return VadWindowSummary(
                isSpeech = false,
                strongChunks = 0,
                softChunks = 0,
                maxProb = 0f,
                cooldownBlocks = 0,
            )
        }
        evaluationCount++
        resetStreamState()

        val capacity = ring.size
        var readIdx = writePos - (numChunks * VAD_CHUNK_SAMPLES)
        if (readIdx < 0) readIdx += capacity

        var strong = 0
        var soft = 0
        var maxProb = 0f
        repeat(numChunks) {
            for (i in 0 until VAD_CHUNK_SAMPLES) {
                chunkWork[VAD_CONTEXT_SAMPLES + i] = ring[readIdx] * INV_PCM16_SCALE
                if (++readIdx == capacity) readIdx = 0
            }
            val p = stepChunkLoadedInWork()
            if (p > maxProb) maxProb = p
            if (p >= STRONG_SPEECH_THRESHOLD) strong++
            if (p >= SOFT_SPEECH_THRESHOLD) soft++
        }

        val isSpeech = strong >= MIN_STRONG_CHUNKS ||
            (soft >= MIN_SOFT_CHUNKS && maxProb >= MIN_PEAK_FOR_SOFT_SPEECH)

        val cooldownBlocks = if (isSpeech) {
            0
        } else {
            val missingStrong = (MIN_STRONG_CHUNKS - strong).coerceAtLeast(0)
            val missingSoft = (MIN_SOFT_CHUNKS - soft).coerceAtLeast(0)
            val minNeededChunks = minOf(missingStrong, missingSoft)
            // Each 80 ms block supplies 1,280 samples (2.5 chunks). Skip intermediate blocks only when
            // mathematically impossible to reach the required active chunk count on the next block.
            ((minNeededChunks * VAD_CHUNK_SAMPLES - 1).coerceAtLeast(0)) / PCM_BLOCK_16K
        }
        return VadWindowSummary(
            isSpeech = isSpeech,
            strongChunks = strong,
            softChunks = soft,
            maxProb = maxProb,
            cooldownBlocks = cooldownBlocks,
        )
    }

    /**
     * Verifies that a contiguous 16 kHz enrollment slice contains genuine human speech rather than
     * transient clicks, keyboard clatter, or stationary hum.
     */
    fun hasSpeechInSlice(pcm16k: ShortArray, fromIndex: Int = 0, toIndex: Int = pcm16k.size): Boolean {
        val start = fromIndex.coerceIn(0, pcm16k.size)
        val end = toIndex.coerceIn(start, pcm16k.size)
        val numChunks = (end - start) / VAD_CHUNK_SAMPLES
        if (numChunks < MIN_STRONG_CHUNKS) return false
        evaluationCount++
        resetStreamState()

        var cursor = start
        var strong = 0
        var soft = 0
        var maxProb = 0f
        repeat(numChunks) {
            for (i in 0 until VAD_CHUNK_SAMPLES) {
                chunkWork[VAD_CONTEXT_SAMPLES + i] = pcm16k[cursor++] * INV_PCM16_SCALE
            }
            val p = stepChunkLoadedInWork()
            if (p > maxProb) maxProb = p
            if (p >= STRONG_SPEECH_THRESHOLD) strong++
            if (p >= SOFT_SPEECH_THRESHOLD) soft++
        }
        return strong >= MIN_STRONG_CHUNKS ||
            (soft >= MIN_SOFT_CHUNKS && maxProb >= MIN_PEAK_FOR_SOFT_SPEECH)
    }

    override fun close() {
        srTensor.close()
        stateTensor.close()
        inputTensor.close()
        session.close()
    }

    companion object {
        private const val INV_PCM16_SCALE = 1f / 32768f
        internal const val STRONG_SPEECH_THRESHOLD = 0.45f
        internal const val SOFT_SPEECH_THRESHOLD = 0.30f
        internal const val MIN_PEAK_FOR_SOFT_SPEECH = 0.42f
        internal const val MIN_STRONG_CHUNKS = 5 // 160 ms of clear speech (> 1-3 chunk impact transients)
        internal const val MIN_SOFT_CHUNKS = 7 // 224 ms of quiet/far-field voiced speech
    }
}
