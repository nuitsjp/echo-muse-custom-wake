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
    private var runStrong = 0
    private var runSoft = 0
    private var runMaxProb = 0f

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
            stateBuffer.rewind()
            stateBuffer.put(stOut)
        }
        // Carry the last 64 samples of this 512-sample chunk into the STFT context prefix
        chunkWork.copyInto(
            destination = chunkWork,
            destinationOffset = 0,
            startIndex = VAD_CHUNK_SAMPLES,
            endIndex = VAD_INPUT_SAMPLES,
        )
        return prob
    }

    private fun runRingRange(
        ring: ShortArray,
        capacity: Int,
        baseIdx: Int,
        fromChunk: Int,
        toChunkExclusive: Int,
    ): Boolean {
        if (fromChunk >= toChunkExclusive) return false
        resetStreamState()
        val work = chunkWork
        var readIdx = baseIdx + fromChunk * VAD_CHUNK_SAMPLES
        while (readIdx >= capacity) readIdx -= capacity
        for (c in fromChunk until toChunkExclusive) {
            val firstLen = minOf(VAD_CHUNK_SAMPLES, capacity - readIdx)
            for (i in 0 until firstLen) {
                work[VAD_CONTEXT_SAMPLES + i] = ring[readIdx + i] * INV_PCM16_SCALE
            }
            readIdx += firstLen
            if (readIdx == capacity) readIdx = 0
            if (firstLen < VAD_CHUNK_SAMPLES) {
                var dst = VAD_CONTEXT_SAMPLES + firstLen
                val rem = VAD_CHUNK_SAMPLES - firstLen
                for (i in 0 until rem) {
                    work[dst++] = ring[i] * INV_PCM16_SCALE
                }
                readIdx = rem
            }
            val p = stepChunkLoadedInWork()
            if (p > runMaxProb) runMaxProb = p
            if (p >= STRONG_SPEECH_THRESHOLD) runStrong++
            if (p >= SOFT_SPEECH_THRESHOLD) runSoft++
            if (isSpeechSatisfied(runStrong, runSoft, runMaxProb)) {
                return true
            }
        }
        return false
    }

    private fun isSpeechSatisfied(strong: Int, soft: Int, maxProb: Float): Boolean =
        strong >= MIN_STRONG_CHUNKS ||
            (soft >= MIN_SOFT_CHUNKS && maxProb >= MIN_PEAK_FOR_SOFT_SPEECH)

    /**
     * Evaluates the most recent [filledSamples] inside circular buffer [ring] ending at [writePos].
     *
     * Uses peak-energy-guided early-exit with an exact prefix fallback:
     * - On real speech, starts 6 chunks (192 ms) before the peak-energy chunk and exits as soon as
     *   [MIN_STRONG_CHUNKS] or [MIN_SOFT_CHUNKS] is reached (~8–9 chunks ≈ 35 ms on ARMv7 instead of 265 ms).
     * - If the guided tail does not confirm speech, evaluates the remaining `[0, guidedStart)` prefix so
     *   speech preceding a loud transient is never missed and non-speech rejection scans at most `numChunks` total.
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

        val capacity = ring.size
        var baseIdx = writePos - (numChunks * VAD_CHUNK_SAMPLES)
        if (baseIdx < 0) baseIdx += capacity

        // Locate peak-energy chunk in one lightweight pass (~0.1 ms on ARMv7).
        var peakChunk = 0
        var peakEnergy = -1f
        var scanIdx = baseIdx
        for (c in 0 until numChunks) {
            var energy = 0f
            val firstLen = minOf(VAD_CHUNK_SAMPLES, capacity - scanIdx)
            for (i in 0 until firstLen) {
                val s = ring[scanIdx + i].toFloat()
                energy += s * s
            }
            scanIdx += firstLen
            if (scanIdx == capacity) scanIdx = 0
            if (firstLen < VAD_CHUNK_SAMPLES) {
                val rem = VAD_CHUNK_SAMPLES - firstLen
                for (i in 0 until rem) {
                    val s = ring[i].toFloat()
                    energy += s * s
                }
                scanIdx = rem
            }
            if (energy > peakEnergy) {
                peakEnergy = energy
                peakChunk = c
            }
        }

        val guidedStart = (peakChunk - GUIDED_PRE_ROLL_CHUNKS).coerceAtLeast(0)

        runStrong = 0
        runSoft = 0
        runMaxProb = 0f

        var isSpeech = runRingRange(ring, capacity, baseIdx, guidedStart, numChunks)
        if (!isSpeech && guidedStart > 0) {
            isSpeech = runRingRange(ring, capacity, baseIdx, 0, guidedStart)
        }

        val strong = runStrong
        val soft = runSoft
        val maxProb = runMaxProb

        val cooldownBlocks = if (isSpeech) {
            0
        } else {
            val missingStrong = (MIN_STRONG_CHUNKS - strong).coerceAtLeast(0)
            val missingSoft = (MIN_SOFT_CHUNKS - soft).coerceAtLeast(0)
            val minNeededChunks = minOf(missingStrong, missingSoft)
            // Each 80 ms block supplies 1,280 samples (2.5 chunks), which can flip up to 3 chunks
            // across a 256-sample phase shift; skip blocks only when >= 4 chunks are still missing.
            ((minNeededChunks - 1).coerceAtLeast(0) * VAD_CHUNK_SAMPLES) / PCM_BLOCK_16K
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
            if (isSpeechSatisfied(strong, soft, maxProb)) return true
        }
        return false
    }

    override fun close() {
        srTensor.close()
        stateTensor.close()
        inputTensor.close()
        session.close()
    }

    companion object {
        private const val INV_PCM16_SCALE = 1f / 32768f
        private const val GUIDED_PRE_ROLL_CHUNKS = 6 // 192 ms left of peak energy (covers LSTM warmup + onset)
        internal const val STRONG_SPEECH_THRESHOLD = 0.45f
        internal const val SOFT_SPEECH_THRESHOLD = 0.30f
        internal const val MIN_PEAK_FOR_SOFT_SPEECH = 0.42f
        internal const val MIN_STRONG_CHUNKS = 5 // 160 ms of clear speech (> 1-3 chunk impact transients)
        internal const val MIN_SOFT_CHUNKS = 7 // 224 ms of quiet/far-field voiced speech
    }
}
