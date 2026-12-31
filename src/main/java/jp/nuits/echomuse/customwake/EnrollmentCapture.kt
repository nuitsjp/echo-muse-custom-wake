package jp.nuits.echomuse.customwake

import kotlinx.coroutines.CompletableDeferred
import kotlin.math.roundToInt

const val ENROLL_POSITIVE_STEPS = 45 // 3.6s at 80ms/step
const val ENROLL_NEGATIVE_STEPS = 50 // 4.0s at 80ms/step
const val ENROLL_SETTLE_MS = 220L
const val WAKE_TEST_STEPS = 38 // ~3.04s at 80ms/step

class UtteranceNotDetectedException(message: String = "Expected one clear utterance") :
    IllegalArgumentException(message)

internal class RawCaptureOutput(
    val primaryClip: String,
    val slice16k: ShortArray?,
    val warmupBlocks: Int,
    val windowBlocks: Int,
) {
    fun zeroPcm() {
        slice16k?.fill(0)
    }
}

/**
 * Single-use audio-thread capture request.
 * Positive mode temporarily holds 16 kHz PCM in memory just long enough to slice the utterance
 * for [WaveformAugmenter] and immediately zeroes the buffer; negative mode stores only features.
 */
class CaptureRequest internal constructor(
    val negative: Boolean,
    val totalSteps: Int = if (negative) ENROLL_NEGATIVE_STEPS else ENROLL_POSITIVE_STEPS,
    val startedAtElapsedMs: Long = 0L,
    private val onStart: () -> Unit = {},
) {
    internal val result = CompletableDeferred<RawCaptureOutput>()
    private val power = FloatArray(totalSteps)
    private val features = FloatArray(totalSteps * WAKE_CHANNELS)
    private val pcm16k: ShortArray? = if (negative) null else ShortArray(totalSteps * PCM_BLOCK_16K)
    private var size = 0

    fun cancel(cause: Throwable? = null) {
        pcm16k?.fill(0)
        if (cause != null) {
            result.completeExceptionally(cause)
        } else {
            result.cancel()
        }
    }

    internal fun append(values: FloatArray, energy: Float, block16k: FloatArray? = null) {
        if (result.isCompleted) return
        if (size == 0) onStart()
        values.copyInto(features, size * WAKE_CHANNELS)
        val rawBuf = pcm16k
        if (rawBuf != null && block16k != null) {
            val base = size * PCM_BLOCK_16K
            for (i in 0 until PCM_BLOCK_16K) {
                rawBuf[base + i] = block16k[i].roundToInt().coerceIn(-32768, 32767).toShort()
            }
        }
        power[size++] = energy
        if (size < totalSteps) return

        try {
            if (negative) {
                result.complete(
                    RawCaptureOutput(
                        primaryClip = features.packedBase64(),
                        slice16k = null,
                        warmupBlocks = 0,
                        windowBlocks = totalSteps,
                    ),
                )
                return
            }
            val last = speechEnd()
            if (last == null) {
                result.completeExceptionally(UtteranceNotDetectedException())
                return
            }
            val windowBlocks = WAKE_STEPS + 2 // 18 blocks (1.44s)
            // Account for embedding_model.onnx's 760 ms (9.5-block) sliding mel receptive field delay.
            val end = (last + 7).coerceIn(windowBlocks, size)
            val start = end - windowBlocks
            if (rawBuf != null && block16k != null && isClipped(rawBuf, start, end)) {
                result.completeExceptionally(UtteranceNotDetectedException("Audio clipped during enrollment"))
                return
            }
            val primary = features.copyOfRange(start * WAKE_CHANNELS, end * WAKE_CHANNELS).packedBase64()

            val warmupBlocks = minOf(10, start)
            val sliceStartBlock = start - warmupBlocks
            val sliceEndBlock = minOf(size, end + 2)
            val slicePcm = if (rawBuf != null && block16k != null) {
                rawBuf.copyOfRange(sliceStartBlock * PCM_BLOCK_16K, sliceEndBlock * PCM_BLOCK_16K)
            } else {
                null
            }
            result.complete(
                RawCaptureOutput(
                    primaryClip = primary,
                    slice16k = slicePcm,
                    warmupBlocks = warmupBlocks,
                    windowBlocks = windowBlocks,
                ),
            )
        } finally {
            rawBuf?.fill(0)
        }
    }

    private data class Group(val start: Int, val end: Int, val peak: Float)

    // Require three active blocks per speech group so a transient click straddling
    // a block boundary never replaces the utterance. Allow lower SNR (+3.4 dB) and
    // brief voiceless-consonant dips for far-field speech, and ignore minor rustles
    // (<20% of the main speech peak) while still rejecting two distinct utterances.
    internal fun speechEnd(): Int? {
        val sorted = power.sortedArray()
        val gate = maxOf(180f, sorted[size / 5] * 2.2f, sorted[(size - 3).coerceAtLeast(0)] * 0.008f)
        val groups = mutableListOf<Group>()
        var last = -1
        var start = 0
        var count = 0
        var peak = 0f
        for (i in 0 until size) {
            if (power[i] <= gate) continue
            if (last == -1 || i - last > 4) {
                if (count >= 3) groups += Group(start, last, peak)
                count = 0
                start = i
                peak = 0f
            }
            last = i
            count++
            if (power[i] > peak) peak = power[i]
        }
        if (count >= 3) groups += Group(start, last, peak)
        if (groups.isEmpty()) return null
        val strongest = groups.maxOf { it.peak }
        val speech = groups.filter { it.peak >= strongest * 0.20f }
        for (k in 1 until speech.size) {
            // Allow a pause of up to 640 ms between words, e.g. ねえ、ひまり.
            if (speech[k].start - speech[k - 1].end - 1 > 8) return null
        }
        val speechEnd = speech.last().end
        // Reject recordings still peaking at the very end of the capture window (cut-off utterance).
        if (speechEnd >= size - 1 && power[size - 1] >= strongest * 0.25f) return null
        return speechEnd
    }

    private fun isClipped(pcm: ShortArray, startBlock: Int, endBlock: Int): Boolean {
        val from = (startBlock * PCM_BLOCK_16K).coerceIn(0, pcm.size)
        val to = (endBlock * PCM_BLOCK_16K).coerceIn(from, pcm.size)
        var clipped = 0
        for (i in from until to) {
            val v = pcm[i].toInt()
            if (v >= 32700 || v <= -32700) {
                clipped++
                if (clipped >= 128) return true
            }
        }
        return false
    }
}
