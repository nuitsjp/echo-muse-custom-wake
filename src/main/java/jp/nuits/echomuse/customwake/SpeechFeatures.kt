package jp.nuits.echomuse.customwake

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtProvider
import ai.onnxruntime.OrtSession
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin

internal const val PCM_BLOCK_16K = 1280

internal fun interface BlockFeatureConsumer {
    fun onBlock(features: FloatArray, energy: Float, block16k: FloatArray)
}

/** Continuously filters 24 kHz PCM and emits 1,280-sample blocks at 16 kHz. */
internal class Downsample24k {
    private val history = FloatArray(HISTORY * 2)
    private var writeIndex = 0
    private var phase = 0
    private val block = FloatArray(PCM_BLOCK_16K)
    private var count = 0

    fun reset() {
        history.fill(0f)
        writeIndex = 0
        phase = 0
        count = 0
    }

    private fun pushSlow(sample: Float, onBlock: (FloatArray) -> Unit) {
        val slot = writeIndex
        val hist = history
        hist[slot] = sample
        hist[slot + HISTORY] = sample
        writeIndex = (slot + 1) and HISTORY_MASK
        val ph = phase
        if (ph != 1) {
            val base = (slot + HISTORY - (TAPS_COUNT - 1)) and HISTORY_MASK
            val taps = if (ph == 0) KERNEL_P0_REV else KERNEL_P2_REV
            var value = 0f
            for (t in 1 until TAPS_COUNT - 1) {
                value += taps[t] * hist[base + t]
            }
            block[count++] = value.roundToInt().coerceIn(-32768, 32767).toFloat()
            if (count == block.size) {
                count = 0
                onBlock(block)
            }
        }
        phase = if (ph == 2) 0 else ph + 1
    }

    fun feed(samples: ShortArray, frames: Int, onBlock: (FloatArray) -> Unit) {
        var i = 0
        val hist = history
        val blk = block
        val k0 = KERNEL_P0_REV
        val k2 = KERNEL_P2_REV
        while (i < frames) {
            if (phase == 0 && i + 6 <= frames && count + 4 <= PCM_BLOCK_16K) {
                val maxBatches = minOf((frames - i) / 6, (PCM_BLOCK_16K - count) / 4)
                var slot = writeIndex
                var cnt = count
                repeat(maxBatches) {
                    val x0 = samples[i].toFloat()
                    val x1 = samples[i + 1].toFloat()
                    val x2 = samples[i + 2].toFloat()
                    val x3 = samples[i + 3].toFloat()
                    val x4 = samples[i + 4].toFloat()
                    val x5 = samples[i + 5].toFloat()
                    i += 6
                    val s0 = slot
                    val s1 = (slot + 1) and HISTORY_MASK
                    val s2 = (slot + 2) and HISTORY_MASK
                    val s3 = (slot + 3) and HISTORY_MASK
                    val s4 = (slot + 4) and HISTORY_MASK
                    val s5 = (slot + 5) and HISTORY_MASK
                    hist[s0] = x0; hist[s0 + HISTORY] = x0
                    hist[s1] = x1; hist[s1 + HISTORY] = x1
                    hist[s2] = x2; hist[s2 + HISTORY] = x2
                    hist[s3] = x3; hist[s3 + HISTORY] = x3
                    hist[s4] = x4; hist[s4 + HISTORY] = x4
                    hist[s5] = x5; hist[s5 + HISTORY] = x5
                    val b0 = (s0 + HISTORY - (TAPS_COUNT - 1)) and HISTORY_MASK
                    val b1 = b0 + 2
                    val b2 = b0 + 3
                    val b3 = b0 + 5
                    var a0 = 0f
                    var a1 = 0f
                    var a2 = 0f
                    var a3 = 0f
                    for (t in 1 until TAPS_COUNT - 1) {
                        val c0 = k0[t]
                        val c2 = k2[t]
                        a0 += c0 * hist[b0 + t]
                        a1 += c2 * hist[b1 + t]
                        a2 += c0 * hist[b2 + t]
                        a3 += c2 * hist[b3 + t]
                    }
                    blk[cnt] = a0.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 1] = a1.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 2] = a2.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 3] = a3.roundToInt().coerceIn(-32768, 32767).toFloat()
                    cnt += 4
                    slot = (slot + 6) and HISTORY_MASK
                }
                writeIndex = slot
                count = cnt
                if (cnt == PCM_BLOCK_16K) {
                    count = 0
                    onBlock(blk)
                }
            } else {
                pushSlow(samples[i++].toFloat(), onBlock)
            }
        }
    }

    fun feedLittleEndianBytes(bytes: ByteArray, byteCount: Int, onBlock: (FloatArray) -> Unit) {
        var b = 0
        val limit = byteCount - 1
        val hist = history
        val blk = block
        val k0 = KERNEL_P0_REV
        val k2 = KERNEL_P2_REV
        while (b < limit) {
            if (phase == 0 && b + 12 <= byteCount && count + 4 <= PCM_BLOCK_16K) {
                val maxBatches = minOf((byteCount - b) / 12, (PCM_BLOCK_16K - count) / 4)
                var slot = writeIndex
                var cnt = count
                repeat(maxBatches) {
                    val x0 = (((bytes[b + 1].toInt()) shl 8) or (bytes[b].toInt() and 0xFF)).toShort().toFloat()
                    val x1 = (((bytes[b + 3].toInt()) shl 8) or (bytes[b + 2].toInt() and 0xFF)).toShort().toFloat()
                    val x2 = (((bytes[b + 5].toInt()) shl 8) or (bytes[b + 4].toInt() and 0xFF)).toShort().toFloat()
                    val x3 = (((bytes[b + 7].toInt()) shl 8) or (bytes[b + 6].toInt() and 0xFF)).toShort().toFloat()
                    val x4 = (((bytes[b + 9].toInt()) shl 8) or (bytes[b + 8].toInt() and 0xFF)).toShort().toFloat()
                    val x5 = (((bytes[b + 11].toInt()) shl 8) or (bytes[b + 10].toInt() and 0xFF)).toShort().toFloat()
                    b += 12
                    val s0 = slot
                    val s1 = (slot + 1) and HISTORY_MASK
                    val s2 = (slot + 2) and HISTORY_MASK
                    val s3 = (slot + 3) and HISTORY_MASK
                    val s4 = (slot + 4) and HISTORY_MASK
                    val s5 = (slot + 5) and HISTORY_MASK
                    hist[s0] = x0; hist[s0 + HISTORY] = x0
                    hist[s1] = x1; hist[s1 + HISTORY] = x1
                    hist[s2] = x2; hist[s2 + HISTORY] = x2
                    hist[s3] = x3; hist[s3 + HISTORY] = x3
                    hist[s4] = x4; hist[s4 + HISTORY] = x4
                    hist[s5] = x5; hist[s5 + HISTORY] = x5
                    val b0 = (s0 + HISTORY - (TAPS_COUNT - 1)) and HISTORY_MASK
                    val b1 = b0 + 2
                    val b2 = b0 + 3
                    val b3 = b0 + 5
                    var a0 = 0f
                    var a1 = 0f
                    var a2 = 0f
                    var a3 = 0f
                    for (t in 1 until TAPS_COUNT - 1) {
                        val c0 = k0[t]
                        val c2 = k2[t]
                        a0 += c0 * hist[b0 + t]
                        a1 += c2 * hist[b1 + t]
                        a2 += c0 * hist[b2 + t]
                        a3 += c2 * hist[b3 + t]
                    }
                    blk[cnt] = a0.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 1] = a1.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 2] = a2.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 3] = a3.roundToInt().coerceIn(-32768, 32767).toFloat()
                    cnt += 4
                    slot = (slot + 6) and HISTORY_MASK
                }
                writeIndex = slot
                count = cnt
                if (cnt == PCM_BLOCK_16K) {
                    count = 0
                    onBlock(blk)
                }
            } else {
                val lo = bytes[b].toInt() and 0xFF
                val hi = bytes[b + 1].toInt()
                b += 2
                pushSlow(((hi shl 8) or lo).toShort().toFloat(), onBlock)
            }
        }
    }

    companion object {
        private const val TAPS_COUNT = 33
        private const val HISTORY = 64
        private const val HISTORY_MASK = HISTORY - 1

        // Two fractional phases, Hann-windowed low pass (7.5 kHz) before decimation, stored oldest-to-newest.
        private fun buildReversedKernel(p: Int): FloatArray {
            val taps = DoubleArray(TAPS_COUNT) { i ->
                val t = i - 16.0 - p * 0.5
                (if (t == 0.0) 0.625 else sin(PI * 0.625 * t) / (PI * t)) *
                    (0.5 - 0.5 * cos(2.0 * PI * i / 32))
            }
            val sum = taps.sum()
            return FloatArray(TAPS_COUNT) { idx -> (taps[TAPS_COUNT - 1 - idx] / sum).toFloat() }
        }

        private val KERNEL_P0_REV = buildReversedKernel(0)
        private val KERNEL_P2_REV = buildReversedKernel(1)
    }
}

/** Continuously filters 48 kHz PCM (7.5 kHz 65-tap Hann-windowed sinc FIR, decimate by 3) into 1,280-sample 16 kHz blocks. */
internal class Downsample48k {
    private val history = FloatArray(HISTORY * 2)
    private var writeIndex = 0
    private var phase = 0
    private val block = FloatArray(PCM_BLOCK_16K)
    private var count = 0

    fun reset() {
        history.fill(0f)
        writeIndex = 0
        phase = 0
        count = 0
    }

    private fun pushSample(sample: Float, onBlock: (FloatArray) -> Unit) {
        val slot = writeIndex
        history[slot] = sample
        history[slot + HISTORY] = sample
        writeIndex = (slot + 1) and HISTORY_MASK
        val ph = phase
        if (ph == 0) {
            val start = (slot + HISTORY - (TAPS_COUNT - 1)) and HISTORY_MASK
            val taps = KERNEL
            val hist = history
            var acc = 0f
            for (i in 1 until TAPS_COUNT - 1) {
                acc += taps[i] * hist[start + i]
            }
            block[count++] = acc.roundToInt().coerceIn(-32768, 32767).toFloat()
            if (count == block.size) {
                count = 0
                onBlock(block)
            }
        }
        phase = if (ph == 2) 0 else ph + 1
    }

    fun feed(samples: ShortArray, frames: Int, onBlock: (FloatArray) -> Unit) {
        require(frames in 0..samples.size) { "Invalid PCM sample count" }
        var i = 0
        val hist = history
        val blk = block
        val taps = KERNEL
        while (i < frames) {
            if (phase == 0 && i + 12 <= frames && count + 4 <= PCM_BLOCK_16K) {
                val maxBatches = minOf((frames - i) / 12, (PCM_BLOCK_16K - count) / 4)
                var slot = writeIndex
                var cnt = count
                repeat(maxBatches) {
                    val s0 = slot
                    for (k in 0 until 12) {
                        val idx = (slot + k) and HISTORY_MASK
                        val v = samples[i + k].toFloat()
                        hist[idx] = v
                        hist[idx + HISTORY] = v
                    }
                    i += 12
                    val b0 = (s0 + HISTORY - (TAPS_COUNT - 1)) and HISTORY_MASK
                    val b1 = b0 + 3
                    val b2 = b0 + 6
                    val b3 = b0 + 9
                    var a0 = 0f
                    var a1 = 0f
                    var a2 = 0f
                    var a3 = 0f
                    for (t in 1 until TAPS_COUNT - 1) {
                        val c = taps[t]
                        a0 += c * hist[b0 + t]
                        a1 += c * hist[b1 + t]
                        a2 += c * hist[b2 + t]
                        a3 += c * hist[b3 + t]
                    }
                    blk[cnt] = a0.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 1] = a1.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 2] = a2.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 3] = a3.roundToInt().coerceIn(-32768, 32767).toFloat()
                    cnt += 4
                    slot = (slot + 12) and HISTORY_MASK
                }
                writeIndex = slot
                count = cnt
                if (cnt == PCM_BLOCK_16K) {
                    count = 0
                    onBlock(blk)
                }
            } else {
                pushSample(samples[i++].toFloat(), onBlock)
            }
        }
    }

    fun feedLittleEndianBytes(bytes: ByteArray, byteCount: Int, onBlock: (FloatArray) -> Unit) {
        var b = 0
        val limit = byteCount - 1
        val hist = history
        val blk = block
        val taps = KERNEL
        while (b < limit) {
            if (phase == 0 && b + 24 <= byteCount && count + 4 <= PCM_BLOCK_16K) {
                val maxBatches = minOf((byteCount - b) / 24, (PCM_BLOCK_16K - count) / 4)
                var slot = writeIndex
                var cnt = count
                repeat(maxBatches) {
                    val s0 = slot
                    for (k in 0 until 12) {
                        val off = b + (k shl 1)
                        val v = (((bytes[off + 1].toInt()) shl 8) or (bytes[off].toInt() and 0xFF)).toShort().toFloat()
                        val idx = (slot + k) and HISTORY_MASK
                        hist[idx] = v
                        hist[idx + HISTORY] = v
                    }
                    b += 24
                    val b0 = (s0 + HISTORY - (TAPS_COUNT - 1)) and HISTORY_MASK
                    val b1 = b0 + 3
                    val b2 = b0 + 6
                    val b3 = b0 + 9
                    var a0 = 0f
                    var a1 = 0f
                    var a2 = 0f
                    var a3 = 0f
                    for (t in 1 until TAPS_COUNT - 1) {
                        val c = taps[t]
                        a0 += c * hist[b0 + t]
                        a1 += c * hist[b1 + t]
                        a2 += c * hist[b2 + t]
                        a3 += c * hist[b3 + t]
                    }
                    blk[cnt] = a0.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 1] = a1.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 2] = a2.roundToInt().coerceIn(-32768, 32767).toFloat()
                    blk[cnt + 3] = a3.roundToInt().coerceIn(-32768, 32767).toFloat()
                    cnt += 4
                    slot = (slot + 12) and HISTORY_MASK
                }
                writeIndex = slot
                count = cnt
                if (cnt == PCM_BLOCK_16K) {
                    count = 0
                    onBlock(blk)
                }
            } else {
                val lo = bytes[b].toInt() and 0xFF
                val hi = bytes[b + 1].toInt()
                val sample = ((hi shl 8) or lo).toShort().toFloat()
                b += 2
                pushSample(sample, onBlock)
            }
        }
    }

    companion object {
        private const val TAPS_COUNT = 65
        private const val HISTORY = 128
        private const val HISTORY_MASK = HISTORY - 1

        private val KERNEL: FloatArray = run {
            val cutoff = 0.3125 // 7.5 kHz / 24 kHz Nyquist
            val mid = (TAPS_COUNT - 1) / 2.0
            val taps = DoubleArray(TAPS_COUNT) { i ->
                val t = i - mid
                val sinc = if (t == 0.0) cutoff else sin(PI * cutoff * t) / (PI * t)
                val win = 0.5 - 0.5 * cos(2.0 * PI * i / (TAPS_COUNT - 1))
                sinc * win
            }
            val sum = taps.sum()
            FloatArray(TAPS_COUNT) { (taps[it] / sum).toFloat() }
        }
    }
}

internal fun validateWakePcmInput(pcmLe: ByteArray, sampleRateHz: Int) {
    require(pcmLe.size % 2 == 0) { "Expected whole PCM16LE samples" }
    require(sampleRateHz == 16_000 || sampleRateHz == 24_000 || sampleRateHz == 48_000) {
        "Unsupported sample rate: $sampleRateHz Hz (expected 16000, 24000, or 48000)"
    }
}

/** 80 ms openWakeWord mel + 96-dim speech embedding extractor shared by standby, testing, and enrollment. */
internal class SpeechFeatures(load: (String) -> ByteArray) : Closeable {
    private val env = OrtEnvironment.getEnvironment()
    private val resampler = Downsample24k()
    private val resampler48k = Downsample48k()
    private val directBlock = FloatArray(PCM_BLOCK_16K)
    private var directCount = 0
    private var pcmShorts = ShortArray(2048)
    private val pcm = FloatArray(480 + PCM_BLOCK_16K)
    // Amortized sliding mel ring (2x capacity shifts once every 26 blocks instead of copying 25 KB every 80 ms).
    private val melHistory = FloatArray(MEL_HISTORY_VALUES * 2) { 1f }
    private var melEnd = MEL_HISTORY_VALUES
    private val reusableFeatures = FloatArray(WAKE_CHANNELS)
    private val prevBlockMel = FloatArray(MEL_BLOCK_VALUES)
    private val floorReferenceMel = FloatArray(MEL_BLOCK_VALUES)
    private var hasPrevBlockMel = false
    private var hasFloorReferenceMel = false
    private var noiseFloorPower = 0f
    private var elevatedStationaryBlocks = 0
    private var recentActiveMask = 0
    private var blocksSinceReset = 0
    private var inDeferredStandby = false
    private var pendingEmbeddingBlocks = 0
    internal val pcm16kRing = ShortArray(VAD_RING_SAMPLES)
    internal var pcm16kRingWritePos = 0
        private set
    internal var pcm16kRingFilled = 0
        private set
    private val spectrum: Network
    private val embedding: Network

    // Stationary-silence embedding skip gate (default 500f = RMS ~22.4 / -63.3 dBFS; only active when allowSilenceSkip = true)
    internal var silenceSkipGatePower: Float = DEFAULT_STANDBY_SILENCE_GATE_POWER
    internal var spectrumRunCount: Long = 0L
        private set
    internal var embeddingRunCount: Long = 0L
        private set

    private inner class Network(
        bytes: ByteArray,
        shape: LongArray,
        intraThreads: Int = 1,
        useXnnpack: Boolean = false,
    ) : Closeable {
        private val buffer = ByteBuffer.allocateDirect(shape.fold(4L, Long::times).toInt())
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val session = OrtSession.SessionOptions().use { options ->
            options.setInterOpNumThreads(1)
            val enableXnnpack = useXnnpack && OrtEnvironment.getAvailableProviders().contains(OrtProvider.XNNPACK)
            if (enableXnnpack) {
                options.setIntraOpNumThreads(1)
                options.addConfigEntry("session.intra_op.allow_spinning", "0")
                options.addXnnpack(mapOf("intra_op_num_threads" to intraThreads.toString()))
            } else {
                options.setIntraOpNumThreads(intraThreads)
                if (intraThreads > 1) {
                    options.addConfigEntry("session.intra_op.allow_spinning", "0")
                }
            }
            env.createSession(bytes, options)
        }
        private val input = OnnxTensor.createTensor(env, buffer, shape)
        private val feed = mapOf(session.inputNames.single() to input)

        fun runIntoSlice(values: FloatArray, offset: Int, length: Int, dest: FloatArray) {
            buffer.rewind()
            buffer.put(values, offset, length)
            session.run(feed).use { result ->
                (result[0] as OnnxTensor).floatBuffer.get(dest)
            }
        }

        fun runMelIntoRing(pcmValues: FloatArray, melRing: FloatArray, writeOffset: Int): Int {
            buffer.rewind()
            buffer.put(pcmValues)
            var endOffset = writeOffset
            session.run(feed).use { result ->
                val bins = (result[0] as OnnxTensor).floatBuffer
                val count = bins.remaining()
                check(count == MEL_BLOCK_VALUES) { "Unexpected mel block size: $count" }
                if (endOffset + count > melRing.size) {
                    melRing.copyInto(melRing, 0, endOffset - MEL_HISTORY_VALUES + count, endOffset)
                    endOffset = MEL_HISTORY_VALUES - count
                }
                bins.get(melRing, endOffset, count)
                for (i in endOffset until endOffset + count) {
                    melRing[i] = melRing[i] / 10f + 2f
                }
                endOffset += count
            }
            return endOffset
        }

        override fun close() {
            input.close()
            session.close()
        }
    }

    init {
        spectrum = Network(load("melspectrogram.onnx"), longArrayOf(1, pcm.size.toLong()), intraThreads = 1)
        try {
            val embThreads = Runtime.getRuntime().availableProcessors().coerceIn(1, 2)
            embedding = Network(
                bytes = load("embedding_model.onnx"),
                shape = longArrayOf(1, 76, 32, 1),
                intraThreads = embThreads,
                useXnnpack = true,
            )
        } catch (e: Exception) {
            spectrum.close()
            throw e
        }
    }

    fun reset() {
        resampler.reset()
        resampler48k.reset()
        directCount = 0
        pcm.fill(0f)
        melHistory.fill(1f, 0, MEL_HISTORY_VALUES)
        melEnd = MEL_HISTORY_VALUES
        hasPrevBlockMel = false
        hasFloorReferenceMel = false
        noiseFloorPower = 0f
        elevatedStationaryBlocks = 0
        recentActiveMask = 0
        blocksSinceReset = 0
        inDeferredStandby = false
        pendingEmbeddingBlocks = 0
        pcm16kRingWritePos = 0
        pcm16kRingFilled = 0
    }

    internal fun resetRunCounters() {
        spectrumRunCount = 0L
        embeddingRunCount = 0L
    }

    private fun latestMelL1Diff(reference: FloatArray): Float {
        val base = melEnd - MEL_BLOCK_VALUES
        var sum = 0f
        for (i in 0 until MEL_BLOCK_VALUES) {
            val d = melHistory[base + i] - reference[i]
            sum += if (d >= 0f) d else -d
        }
        return sum / MEL_BLOCK_VALUES
    }

    private fun updateMelAndRing(block: FloatArray): Float {
        var power = 0f
        var ringPos = pcm16kRingWritePos
        val ring = pcm16kRing
        val ringCap = ring.size
        val len = block.size
        val firstLen = minOf(len, ringCap - ringPos)
        for (i in 0 until firstLen) {
            val sample = block[i]
            power += sample * sample
            ring[ringPos + i] = sample.roundToInt().coerceIn(-32768, 32767).toShort()
        }
        ringPos += firstLen
        if (ringPos == ringCap) ringPos = 0
        if (firstLen < len) {
            var dst = ringPos
            for (i in firstLen until len) {
                val sample = block[i]
                power += sample * sample
                ring[dst++] = sample.roundToInt().coerceIn(-32768, 32767).toShort()
            }
            ringPos = dst
        }
        pcm16kRingWritePos = ringPos
        if (pcm16kRingFilled < ringCap) {
            pcm16kRingFilled = (pcm16kRingFilled + len).coerceAtMost(ringCap)
        }
        val meanPower = power / len

        pcm.copyInto(pcm, 0, len)
        block.copyInto(pcm, 480)
        melEnd = spectrum.runMelIntoRing(pcm, melHistory, melEnd)
        spectrumRunCount++
        return meanPower
    }

    private fun runEmbeddingForAgeBlocks(ageBlocks: Int, dest: FloatArray) {
        val offset = melEnd - MEL_WINDOW_VALUES - (ageBlocks * MEL_BLOCK_VALUES)
        embedding.runIntoSlice(melHistory, offset, MEL_WINDOW_VALUES, dest)
        embeddingRunCount++
    }

    private fun isStationaryQuietBlock(meanPower: Float): Boolean {
        val prevMelL1 = if (hasPrevBlockMel) latestMelL1Diff(prevBlockMel) else Float.MAX_VALUE
        val floorMelL1 = if (hasFloorReferenceMel) latestMelL1Diff(floorReferenceMel) else 0f
        val melTailStart = melEnd - MEL_BLOCK_VALUES
        melHistory.copyInto(prevBlockMel, 0, melTailStart, melEnd)
        hasPrevBlockMel = true

        val stationarySpectrum = prevMelL1 <= ADAPTIVE_MEL_L1_MAX
        if (meanPower >= 1f) {
            if (noiseFloorPower <= 0f) {
                noiseFloorPower = meanPower.coerceAtMost(MAX_ADAPTIVE_FLOOR_POWER)
                elevatedStationaryBlocks = 0
            } else if (meanPower < noiseFloorPower) {
                noiseFloorPower += FLOOR_DOWN_ALPHA * (meanPower - noiseFloorPower)
                elevatedStationaryBlocks = 0
            } else if (meanPower <= noiseFloorPower * FLOOR_RISE_POWER_RATIO && stationarySpectrum) {
                noiseFloorPower = (noiseFloorPower + FLOOR_UP_ALPHA * (meanPower - noiseFloorPower))
                    .coerceAtMost(MAX_ADAPTIVE_FLOOR_POWER)
                elevatedStationaryBlocks = 0
            } else if (stationarySpectrum && meanPower <= MAX_ADAPTIVE_SKIP_POWER) {
                // Sustained stationary ambient elevation (e.g., autoGain boot ramp-up or fan/AC turning on):
                // hold briefly to protect against quiet speech, then smoothly re-level to the new noise floor.
                if (++elevatedStationaryBlocks >= FLOOR_RELEVEL_HOLD_BLOCKS) {
                    noiseFloorPower = (noiseFloorPower + FLOOR_RELEVEL_ALPHA * (meanPower - noiseFloorPower))
                        .coerceAtMost(MAX_ADAPTIVE_FLOOR_POWER)
                }
            } else {
                elevatedStationaryBlocks = 0
            }
        }
        val stationaryEnergy = noiseFloorPower > 0f &&
            meanPower <= MAX_ADAPTIVE_SKIP_POWER &&
            meanPower <= noiseFloorPower * ADAPTIVE_POWER_RATIO
        if (stationarySpectrum && (stationaryEnergy || elevatedStationaryBlocks >= FLOOR_RELEVEL_HOLD_BLOCKS)) {
            if (!hasFloorReferenceMel) {
                melHistory.copyInto(floorReferenceMel, 0, melTailStart, melEnd)
                hasFloorReferenceMel = true
            } else {
                val melAlpha = if (stationaryEnergy) FLOOR_MEL_ALPHA else FLOOR_RELEVEL_ALPHA
                for (i in 0 until MEL_BLOCK_VALUES) {
                    floorReferenceMel[i] += melAlpha * (melHistory[melTailStart + i] - floorReferenceMel[i])
                }
            }
        }
        val adaptiveQuiet = stationaryEnergy &&
            stationarySpectrum &&
            (!hasFloorReferenceMel || floorMelL1 <= ADAPTIVE_MEL_L1_MAX)

        return meanPower < silenceSkipGatePower || adaptiveQuiet
    }

    internal fun stepBlock16kInto(block: FloatArray, dest: FloatArray, allowSilenceSkip: Boolean = false): Float {
        val meanPower = updateMelAndRing(block)
        blocksSinceReset++
        if (allowSilenceSkip && silenceSkipGatePower > 0f) {
            val quiet = isStationaryQuietBlock(meanPower)
            recentActiveMask = ((recentActiveMask shl 1) or (if (quiet) 0 else 1)) and 0xFFFF
            if (inDeferredStandby) {
                if (Integer.bitCount(recentActiveMask and 0x1F) < WAKE_MIN_ACTIVE_IN_5) {
                    return meanPower
                }
                inDeferredStandby = false
            } else if (quiet &&
                pendingEmbeddingBlocks == 0 &&
                blocksSinceReset >= POST_ACTIVE_RUN_BLOCKS &&
                Integer.bitCount(recentActiveMask) <= STANDBY_MAX_ACTIVE_IN_16 &&
                (recentActiveMask and 0x3) == 0
            ) {
                inDeferredStandby = true
                return meanPower
            }
        } else {
            inDeferredStandby = false
            recentActiveMask = 0xFFFF
        }
        pendingEmbeddingBlocks = 0
        runEmbeddingForAgeBlocks(0, dest)
        return meanPower
    }

    internal fun stepBlock16k(block: FloatArray): FloatArray {
        val values = FloatArray(WAKE_CHANNELS)
        stepBlock16kInto(block, values, allowSilenceSkip = false)
        return values
    }

    private fun processBlockAllocating(block: FloatArray, emit: (FloatArray, Float, FloatArray) -> Unit) {
        val values = FloatArray(WAKE_CHANNELS)
        val energy = stepBlock16kInto(block, values, allowSilenceSkip = false)
        emit(values, energy, block)
    }

    private fun processBlockBorrowing(
        block: FloatArray,
        allowSilenceSkip: Boolean,
        consumer: BlockFeatureConsumer,
    ) {
        val meanPower = updateMelAndRing(block)
        blocksSinceReset++
        val gate = silenceSkipGatePower
        if (!allowSilenceSkip || gate <= 0f) {
            inDeferredStandby = false
            recentActiveMask = 0xFFFF
            pendingEmbeddingBlocks = 0
            runEmbeddingForAgeBlocks(0, reusableFeatures)
            consumer.onBlock(reusableFeatures, meanPower, block)
            return
        }

        val quiet = isStationaryQuietBlock(meanPower)
        recentActiveMask = ((recentActiveMask shl 1) or (if (quiet) 0 else 1)) and 0xFFFF
        pendingEmbeddingBlocks = (pendingEmbeddingBlocks + 1).coerceAtMost(MAX_DEFERRED_BLOCKS)

        if (inDeferredStandby) {
            val activeIn5 = Integer.bitCount(recentActiveMask and 0x1F)
            if (activeIn5 < WAKE_MIN_ACTIVE_IN_5) {
                // Stay in 0 Hz embedding standby across isolated single-block clicks/keystrokes.
                return
            }
            // Genuine speech/continuous sound detected: wake and replay exact 17-block mel history.
            inDeferredStandby = false
        } else if (quiet &&
            pendingEmbeddingBlocks == 1 &&
            blocksSinceReset >= POST_ACTIVE_RUN_BLOCKS &&
            Integer.bitCount(recentActiveMask) <= STANDBY_MAX_ACTIVE_IN_16 &&
            (recentActiveMask and 0x3) == 0
        ) {
            // Drained >= 1.28 s with at most isolated background ticks: enter 0 Hz embedding standby.
            inDeferredStandby = true
            return
        }

        // Active audio or catching up exact deferred embeddings from melHistory.
        var steps = 0
        while (pendingEmbeddingBlocks > 0 && steps < MAX_CATCHUP_STEPS_PER_BLOCK) {
            val age = pendingEmbeddingBlocks - 1
            runEmbeddingForAgeBlocks(age, reusableFeatures)
            pendingEmbeddingBlocks--
            steps++
            consumer.onBlock(reusableFeatures, meanPower, block)
        }
    }

    fun feed(samples: ShortArray, frames: Int, emit: (FloatArray, Float) -> Unit) {
        feedWithBlock(samples, frames) { features, energy, _ -> emit(features, energy) }
    }

    internal fun feedWithBlock(
        samples: ShortArray,
        frames: Int,
        emit: (FloatArray, Float, FloatArray) -> Unit,
    ) {
        resampler.feed(samples, frames) { block -> processBlockAllocating(block, emit) }
    }

    internal fun feedWithBlockBorrowing(
        samples: ShortArray,
        frames: Int,
        allowSilenceSkip: Boolean = true,
        consumer: BlockFeatureConsumer,
    ) {
        resampler.feed(samples, frames) { block -> processBlockBorrowing(block, allowSilenceSkip, consumer) }
    }

    fun feed16k(samples: ShortArray, frames: Int, emit: (FloatArray, Float) -> Unit) {
        feed16kWithBlock(samples, frames) { features, energy, _ -> emit(features, energy) }
    }

    internal fun feed16kWithBlock(
        samples: ShortArray,
        frames: Int,
        emit: (FloatArray, Float, FloatArray) -> Unit,
    ) {
        for (i in 0 until frames) {
            directBlock[directCount++] = samples[i].toFloat()
            if (directCount == directBlock.size) {
                directCount = 0
                processBlockAllocating(directBlock, emit)
            }
        }
    }

    internal fun feed16kWithBlockBorrowing(
        samples: ShortArray,
        frames: Int,
        allowSilenceSkip: Boolean = true,
        consumer: BlockFeatureConsumer,
    ) {
        for (i in 0 until frames) {
            directBlock[directCount++] = samples[i].toFloat()
            if (directCount == directBlock.size) {
                directCount = 0
                processBlockBorrowing(directBlock, allowSilenceSkip, consumer)
            }
        }
    }

    fun feed48k(samples: ShortArray, frames: Int = samples.size, emit: (FloatArray, Float) -> Unit) {
        feed48kWithBlock(samples, frames) { features, energy, _ -> emit(features, energy) }
    }

    internal fun feed48kWithBlock(
        samples: ShortArray,
        frames: Int,
        emit: (FloatArray, Float, FloatArray) -> Unit,
    ) {
        resampler48k.feed(samples, frames) { block -> processBlockAllocating(block, emit) }
    }

    fun feedPcm(
        pcmLe: ByteArray,
        sampleRateHz: Int,
        emit: (FloatArray, Float) -> Unit,
    ) {
        feedPcmWithBlock(pcmLe, sampleRateHz) { features, energy, _ -> emit(features, energy) }
    }

    internal fun feedPcmWithBlock(
        pcmLe: ByteArray,
        sampleRateHz: Int,
        emit: (FloatArray, Float, FloatArray) -> Unit,
    ) {
        validateWakePcmInput(pcmLe, sampleRateHz)
        val samples = pcmLe.size / 2
        if (pcmShorts.size < samples) pcmShorts = ShortArray(samples)
        ByteBuffer.wrap(pcmLe).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(pcmShorts, 0, samples)
        when (sampleRateHz) {
            16_000 -> feed16kWithBlock(pcmShorts, samples, emit)
            24_000 -> feedWithBlock(pcmShorts, samples, emit)
            else -> feed48kWithBlock(pcmShorts, samples, emit)
        }
    }

    /** Zero-allocation PCM feed path for continuous standby, live test, and enrollment capture. */
    internal fun feedPcmBorrowing(
        pcmLe: ByteArray,
        sampleRateHz: Int,
        allowSilenceSkip: Boolean = true,
        consumer: BlockFeatureConsumer,
    ) {
        validateWakePcmInput(pcmLe, sampleRateHz)
        when (sampleRateHz) {
            16_000 -> {
                var b = 0
                val limit = pcmLe.size - 1
                while (b < limit) {
                    val lo = pcmLe[b].toInt() and 0xFF
                    val hi = pcmLe[b + 1].toInt()
                    val sample = ((hi shl 8) or lo).toShort()
                    b += 2
                    directBlock[directCount++] = sample.toFloat()
                    if (directCount == directBlock.size) {
                        directCount = 0
                        processBlockBorrowing(directBlock, allowSilenceSkip, consumer)
                    }
                }
            }
            24_000 -> resampler.feedLittleEndianBytes(pcmLe, pcmLe.size) { block ->
                processBlockBorrowing(block, allowSilenceSkip, consumer)
            }
            else -> resampler48k.feedLittleEndianBytes(pcmLe, pcmLe.size) { block ->
                processBlockBorrowing(block, allowSilenceSkip, consumer)
            }
        }
    }

    override fun close() {
        embedding.close()
        spectrum.close()
    }

    companion object {
        internal const val DEFAULT_STANDBY_SILENCE_GATE_POWER = 500f
        private const val MEL_BINS = 32
        private const val MEL_WINDOW_FRAMES = 76
        private const val MEL_STEP_FRAMES = 8
        private const val MEL_BLOCK_VALUES = MEL_STEP_FRAMES * MEL_BINS
        private const val MEL_WINDOW_VALUES = MEL_WINDOW_FRAMES * MEL_BINS
        // 16 deferred blocks + current block = 17 exact blocks guarantees bit-identical EnsembleScorer state
        // (16-step window for raw_t plus 1 step for previous raw_{t-1}) upon waking from standby silence.
        private const val MAX_DEFERRED_BLOCKS = WAKE_STEPS + 1
        private const val MEL_HISTORY_FRAMES = MEL_WINDOW_FRAMES + (MAX_DEFERRED_BLOCKS - 1) * MEL_STEP_FRAMES
        private const val MEL_HISTORY_VALUES = MEL_HISTORY_FRAMES * MEL_BINS
        // Drain 1.28 s (full WAKE_STEPS classifier window) after active bursts before deferring embeddings to 0 Hz.
        private const val POST_ACTIVE_RUN_BLOCKS = 16
        // Allow up to 2 isolated non-stationary clicks within 1.28 s when entering standby, and require
        // >= 3 active blocks within 400 ms to wake (human wake words span >= 5-12 blocks; waking replays
        // the exact 17-block mel history so onset accuracy stays bit-identical).
        private const val STANDBY_MAX_ACTIVE_IN_16 = 2
        private const val WAKE_MIN_ACTIVE_IN_5 = 3
        // Recompute up to 4 exact embeddings per 80 ms block (~60 ms with XNNPACK-2t < 80 ms budget),
        // catching up 17 deferred blocks within 480 ms without audio overrun or accuracy loss.
        private const val MAX_CATCHUP_STEPS_PER_BLOCK = 4
        // Guarded adaptive ceiling aligned with MicPcmConditioner's autoGain idle floor (~40-115 RMS).
        // Because waking replays the exact 17-block mel history, slight onset margin never affects accuracy.
        private const val MAX_ADAPTIVE_FLOOR_POWER = 15_000f // RMS ~122.5
        private const val MAX_ADAPTIVE_SKIP_POWER = 22_500f // RMS 150.0
        private const val ADAPTIVE_POWER_RATIO = 3.0f // +4.8 dB (RMS 1.73x) tolerates room-floor jitter, wakes on speech
        private const val FLOOR_RISE_POWER_RATIO = 2.2f
        private const val FLOOR_DOWN_ALPHA = 0.06f
        private const val FLOOR_UP_ALPHA = 0.03f
        private const val FLOOR_RELEVEL_HOLD_BLOCKS = 12
        private const val FLOOR_RELEVEL_ALPHA = 0.15f
        private const val FLOOR_MEL_ALPHA = 0.05f
        private const val ADAPTIVE_MEL_L1_MAX = 0.65f
    }
}
