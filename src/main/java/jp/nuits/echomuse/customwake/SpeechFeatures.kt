package jp.nuits.echomuse.customwake

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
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
    private val history = FloatArray(33)
    private var index = 0
    private var phase = 0
    private val block = FloatArray(PCM_BLOCK_16K)
    private var count = 0

    // Two fractional phases, Hann-windowed low pass (7.5 kHz) before decimation.
    private val kernels = Array(2) { p ->
        val taps = DoubleArray(history.size) { i ->
            val t = i - 16.0 - p * 0.5
            (if (t == 0.0) 0.625 else sin(PI * 0.625 * t) / (PI * t)) *
                (0.5 - 0.5 * cos(2.0 * PI * i / 32))
        }
        val sum = taps.sum()
        FloatArray(taps.size) { (taps[it] / sum).toFloat() }
    }

    fun reset() {
        history.fill(0f)
        index = 0
        phase = 0
        count = 0
    }

    fun feed(samples: ShortArray, frames: Int, onBlock: (FloatArray) -> Unit) {
        for (i in 0 until frames) {
            history[index] = samples[i].toFloat()
            if (phase != 1) {
                val taps = kernels[phase / 2]
                var at = index
                var value = 0f
                for (tap in taps) {
                    value += tap * history[at]
                    if (--at < 0) at = history.lastIndex
                }
                block[count++] = value.roundToInt().coerceIn(-32768, 32767).toFloat()
                if (count == block.size) {
                    count = 0
                    onBlock(block)
                }
            }
            if (++phase == 3) phase = 0
            if (++index == history.size) index = 0
        }
    }

    fun feedLittleEndianBytes(bytes: ByteArray, byteCount: Int, onBlock: (FloatArray) -> Unit) {
        var b = 0
        val limit = byteCount - 1
        while (b < limit) {
            val lo = bytes[b].toInt() and 0xFF
            val hi = bytes[b + 1].toInt()
            val sample = ((hi shl 8) or lo).toShort()
            b += 2
            history[index] = sample.toFloat()
            if (phase != 1) {
                val taps = kernels[phase / 2]
                var at = index
                var value = 0f
                for (tap in taps) {
                    value += tap * history[at]
                    if (--at < 0) at = history.lastIndex
                }
                block[count++] = value.roundToInt().coerceIn(-32768, 32767).toFloat()
                if (count == block.size) {
                    count = 0
                    onBlock(block)
                }
            }
            if (++phase == 3) phase = 0
            if (++index == history.size) index = 0
        }
    }
}

/** 80 ms openWakeWord mel + 96-dim speech embedding extractor shared by standby, testing, and enrollment. */
internal class SpeechFeatures(load: (String) -> ByteArray) : Closeable {
    private val env = OrtEnvironment.getEnvironment()
    private val resampler = Downsample24k()
    private val directBlock = FloatArray(PCM_BLOCK_16K)
    private var directCount = 0
    private var pcmShorts = ShortArray(2048)
    private val pcm = FloatArray(480 + PCM_BLOCK_16K)
    private val mel = FloatArray(76 * 32) { 1f }
    private val reusableFeatures = FloatArray(WAKE_CHANNELS)
    private val cachedSilenceFeatures = FloatArray(WAKE_CHANNELS)
    private var hasSilenceFeatures = false
    private var silentRunBlocks = 0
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

    private inner class Network(bytes: ByteArray, shape: LongArray) : Closeable {
        private val buffer = ByteBuffer.allocateDirect(shape.fold(4L, Long::times).toInt())
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(1)
            options.setInterOpNumThreads(1)
            env.createSession(bytes, options)
        }
        private val input = OnnxTensor.createTensor(env, buffer, shape)
        private val feed = mapOf(session.inputNames.single() to input)

        fun runInto(values: FloatArray, dest: FloatArray) {
            buffer.rewind()
            buffer.put(values)
            session.run(feed).use { result ->
                (result[0] as OnnxTensor).floatBuffer.get(dest)
            }
        }

        fun runMelIntoRing(pcmValues: FloatArray, melRing: FloatArray) {
            buffer.rewind()
            buffer.put(pcmValues)
            session.run(feed).use { result ->
                val bins = (result[0] as OnnxTensor).floatBuffer
                val count = bins.remaining()
                melRing.copyInto(melRing, 0, count)
                for (i in melRing.size - count until melRing.size) {
                    melRing[i] = bins.get() / 10f + 2f
                }
            }
        }

        override fun close() {
            input.close()
            session.close()
        }
    }

    init {
        spectrum = Network(load("melspectrogram.onnx"), longArrayOf(1, pcm.size.toLong()))
        try {
            embedding = Network(load("embedding_model.onnx"), longArrayOf(1, 76, 32, 1))
        } catch (e: Exception) {
            spectrum.close()
            throw e
        }
    }

    fun reset() {
        resampler.reset()
        directCount = 0
        pcm.fill(0f)
        mel.fill(1f)
        hasSilenceFeatures = false
        silentRunBlocks = 0
        pcm16kRingWritePos = 0
        pcm16kRingFilled = 0
    }

    internal fun resetRunCounters() {
        spectrumRunCount = 0L
        embeddingRunCount = 0L
    }

    internal fun stepBlock16kInto(block: FloatArray, dest: FloatArray, allowSilenceSkip: Boolean = false): Float {
        var power = 0f
        var ringPos = pcm16kRingWritePos
        val ring = pcm16kRing
        val ringCap = ring.size
        for (sample in block) {
            power += sample * sample
            ring[ringPos] = sample.roundToInt().coerceIn(-32768, 32767).toShort()
            if (++ringPos == ringCap) ringPos = 0
        }
        pcm16kRingWritePos = ringPos
        if (pcm16kRingFilled < ringCap) {
            pcm16kRingFilled = (pcm16kRingFilled + block.size).coerceAtMost(ringCap)
        }
        val meanPower = power / block.size

        pcm.copyInto(pcm, 0, block.size)
        block.copyInto(pcm, 480)
        spectrum.runMelIntoRing(pcm, mel)
        spectrumRunCount++

        val gate = silenceSkipGatePower
        if (allowSilenceSkip && gate > 0f && meanPower < gate) {
            silentRunBlocks++
            // Wait 12 blocks (960 ms > 760 ms mel receptive field) after active audio before skipping
            if (silentRunBlocks > 12 && hasSilenceFeatures && ((silentRunBlocks - 13) and 7) != 0) {
                cachedSilenceFeatures.copyInto(dest)
                return meanPower
            }
            embedding.runInto(mel, dest)
            embeddingRunCount++
            if (silentRunBlocks >= 12) {
                dest.copyInto(cachedSilenceFeatures)
                hasSilenceFeatures = true
            }
            return meanPower
        }

        silentRunBlocks = 0
        embedding.runInto(mel, dest)
        embeddingRunCount++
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
        val energy = stepBlock16kInto(block, reusableFeatures, allowSilenceSkip = allowSilenceSkip)
        consumer.onBlock(reusableFeatures, energy, block)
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

    fun feedPcm(
        nativePcm: ByteArray,
        nativeSampleRate: Int,
        pcm24k: ByteArray,
        emit: (FloatArray, Float) -> Unit,
    ) {
        feedPcmWithBlock(nativePcm, nativeSampleRate, pcm24k) { features, energy, _ -> emit(features, energy) }
    }

    internal fun feedPcmWithBlock(
        nativePcm: ByteArray,
        nativeSampleRate: Int,
        pcm24k: ByteArray,
        emit: (FloatArray, Float, FloatArray) -> Unit,
    ) {
        val bytes = if (nativeSampleRate == 16_000) nativePcm else pcm24k
        val samples = bytes.size / 2
        if (pcmShorts.size < samples) pcmShorts = ShortArray(samples)
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer().get(pcmShorts, 0, samples)
        if (nativeSampleRate == 16_000) {
            feed16kWithBlock(pcmShorts, samples, emit)
        } else {
            feedWithBlock(pcmShorts, samples, emit)
        }
    }

    /** Zero-allocation PCM feed path for continuous standby, live test, and enrollment capture. */
    internal fun feedPcmBorrowing(
        nativePcm: ByteArray,
        nativeSampleRate: Int,
        pcm24k: ByteArray,
        allowSilenceSkip: Boolean = true,
        consumer: BlockFeatureConsumer,
    ) {
        if (nativeSampleRate == 16_000) {
            var b = 0
            val limit = nativePcm.size - 1
            while (b < limit) {
                val lo = nativePcm[b].toInt() and 0xFF
                val hi = nativePcm[b + 1].toInt()
                val sample = ((hi shl 8) or lo).toShort()
                b += 2
                directBlock[directCount++] = sample.toFloat()
                if (directCount == directBlock.size) {
                    directCount = 0
                    processBlockBorrowing(directBlock, allowSilenceSkip, consumer)
                }
            }
        } else {
            resampler.feedLittleEndianBytes(pcm24k, pcm24k.size) { block ->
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
    }
}
