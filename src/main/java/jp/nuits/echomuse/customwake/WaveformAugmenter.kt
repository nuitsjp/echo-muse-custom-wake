package jp.nuits.echomuse.customwake

import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Generates multi-condition 16 kHz waveform variants in memory and extracts genuine ONNX
 * speech features, zeroing all temporary waveform buffers immediately afterwards.
 */
internal object WaveformAugmenter {
    private const val MIN_WARMUP_BLOCKS = 8

    private class FastRng(seed: Int) {
        private var state = if (seed == 0) 0x6D2B79F5 else seed
        private var hasSpare = false
        private var spare = 0f

        fun nextFloat(): Float {
            var x = state
            x = x xor (x shl 13)
            x = x xor (x ushr 17)
            x = x xor (x shl 5)
            state = x
            return ((x.toLong() and 0xFFFFFFFFL).toDouble() * (1.0 / 4294967296.0)).toFloat()
        }

        fun nextGaussian(): Float {
            if (hasSpare) {
                hasSpare = false
                return spare
            }
            val u1 = nextFloat().coerceAtLeast(1e-7f)
            val u2 = nextFloat()
            val r = sqrt(-2.0 * ln(u1.toDouble()))
            val theta = 2.0 * PI * u2.toDouble()
            spare = (r * sin(theta)).toFloat()
            hasSpare = true
            return (r * cos(theta)).toFloat()
        }
    }

    /**
     * [slice16k] starts [warmupBlocks] before the utterance window of [windowBlocks] (18 blocks)
     * and may include up to 2 trailing blocks. Caller or this method zeroes [slice16k] in finally.
     */
    fun extractVariants(
        slice16k: ShortArray,
        warmupBlocks: Int,
        windowBlocks: Int,
        features: SpeechFeatures,
        seed: Int = 20261231,
    ): List<String> {
        val rng = FastRng(seed xor slice16k.size)
        val uttStart = warmupBlocks * PCM_BLOCK_16K
        val uttLen = windowBlocks * PCM_BLOCK_16K
        val uttEnd = (uttStart + uttLen).coerceAtMost(slice16k.size)
        var sumSq = 0.0
        for (i in uttStart until uttEnd) {
            val s = slice16k[i].toDouble()
            sumSq += s * s
        }
        val uttRms = sqrt(sumSq / (uttEnd - uttStart).coerceAtLeast(1)).toFloat().coerceAtLeast(120f)
        val centerSample = uttStart + uttLen * 0.5f

        val pcmBuf = FloatArray(slice16k.size)
        val workBuf = FloatArray(slice16k.size)
        val block = FloatArray(PCM_BLOCK_16K)
        val embBuf = FloatArray(WAKE_CHANNELS)
        val out = FloatArray(windowBlocks * WAKE_CHANNELS)
        try {
            reverbAndFarFieldInto(slice16k, uttRms, rng, pcmBuf)
            val v0 = extractWindow(pcmBuf, warmupBlocks, windowBlocks, features, rng, block, embBuf, out).packedBase64()

            speedAndColouredNoiseInto(slice16k, centerSample, rate = 1.09f, gain = 0.84f, noiseRms = uttRms * 0.14f, rng = rng, out = pcmBuf)
            val v1 = extractWindow(pcmBuf, warmupBlocks, windowBlocks, features, rng, block, embBuf, out).packedBase64()

            slowReverbAndHumInto(slice16k, centerSample, rate = 0.92f, gain = 0.68f, noiseRms = uttRms * 0.11f, rng = rng, stretched = workBuf, out = pcmBuf)
            val v2 = extractWindow(pcmBuf, warmupBlocks, windowBlocks, features, rng, block, embBuf, out).packedBase64()

            return listOf(v0, v1, v2)
        } finally {
            pcmBuf.fill(0f)
            workBuf.fill(0f)
            block.fill(0f)
        }
    }

    private fun extractWindow(
        pcm: FloatArray,
        warmupBlocks: Int,
        windowBlocks: Int,
        features: SpeechFeatures,
        rng: FastRng,
        block: FloatArray,
        embBuf: FloatArray,
        out: FloatArray,
    ): FloatArray {
        features.reset()
        val extraWarmup = (MIN_WARMUP_BLOCKS - warmupBlocks).coerceAtLeast(0)
        repeat(extraWarmup) {
            for (i in 0 until PCM_BLOCK_16K) block[i] = (rng.nextGaussian() * 18f).coerceIn(-32768f, 32767f)
            features.stepBlock16kInto(block, embBuf, allowSilenceSkip = false)
        }
        val totalBlocks = warmupBlocks + windowBlocks
        val pcmLen = pcm.size
        for (b in 0 until totalBlocks) {
            val base = b * PCM_BLOCK_16K
            val avail = (pcmLen - base).coerceIn(0, PCM_BLOCK_16K)
            for (i in 0 until avail) {
                block[i] = pcm[base + i].roundToInt().coerceIn(-32768, 32767).toFloat()
            }
            for (i in avail until PCM_BLOCK_16K) block[i] = 0f
            features.stepBlock16kInto(block, embBuf, allowSilenceSkip = false)
            if (b >= warmupBlocks) {
                embBuf.copyInto(out, (b - warmupBlocks) * WAKE_CHANNELS)
            }
        }
        return out
    }

    private fun reverbAndFarFieldInto(src: ShortArray, uttRms: Float, rng: FastRng, out: FloatArray) {
        val attenuation = 0.28f
        val noiseStd = (uttRms * 0.025f).coerceIn(12f, 65f)
        val n = src.size
        var pink = 0f
        for (i in 0 until n) {
            var acc = src[i].toFloat()
            if (i >= 176) acc += src[i - 176] * 0.36f
            if (i >= 304) acc -= src[i - 304] * 0.25f
            if (i >= 464) acc += src[i - 464] * 0.19f
            if (i >= 688) acc -= src[i - 688] * 0.14f
            if (i >= 944) acc += src[i - 944] * 0.10f
            if (i >= 1232) acc += src[i - 1232] * 0.07f
            if (i >= 1520) acc -= src[i - 1520] * 0.05f
            if (i >= 1840) acc += src[i - 1840] * 0.035f
            val w = rng.nextGaussian()
            pink = 0.92f * pink + 0.35f * w
            out[i] = (acc * attenuation + pink * noiseStd).coerceIn(-32768f, 32767f)
        }
    }

    private fun speedAndColouredNoiseInto(
        src: ShortArray,
        centerSample: Float,
        rate: Float,
        gain: Float,
        noiseRms: Float,
        rng: FastRng,
        out: FloatArray,
    ) {
        val noiseAmp = noiseRms.coerceIn(20f, 650f)
        val n = src.size
        val lastIdx = n - 1
        var brown = 0f
        var pink = 0f
        var pos = centerSample - centerSample * rate
        for (i in 0 until n) {
            val sample = if (pos < 0f || pos > lastIdx) {
                0f
            } else {
                val lo = pos.toInt()
                val hi = if (lo < lastIdx) lo + 1 else lastIdx
                val frac = pos - lo
                src[lo] + (src[hi] - src[lo]) * frac
            }
            pos += rate
            val w = rng.nextGaussian()
            brown = 0.985f * brown + 0.12f * w
            pink = 0.92f * pink + 0.30f * w
            val bg = (brown * 0.65f + pink * 0.35f) * noiseAmp
            out[i] = (sample * gain + bg).coerceIn(-32768f, 32767f)
        }
    }

    private fun slowReverbAndHumInto(
        src: ShortArray,
        centerSample: Float,
        rate: Float,
        gain: Float,
        noiseRms: Float,
        rng: FastRng,
        stretched: FloatArray,
        out: FloatArray,
    ) {
        val humAmp = (noiseRms * 0.35f).coerceIn(15f, 180f)
        val hum2Amp = humAmp * 0.4f
        val pinkAmp = (noiseRms * 0.75f).coerceIn(18f, 450f)
        val n = src.size
        val lastIdx = n - 1
        var pink = 0f
        var pos = centerSample - centerSample * rate
        for (i in 0 until n) {
            stretched[i] = if (pos < 0f || pos > lastIdx) {
                0f
            } else {
                val lo = pos.toInt()
                val hi = if (lo < lastIdx) lo + 1 else lastIdx
                val frac = pos - lo
                src[lo] + (src[hi] - src[lo]) * frac
            }
            pos += rate
        }
        val d1 = 224
        val d2 = 432
        val d3 = 736
        // Quadrature phasor recurrence replaces 66k sin() calls; multiplicative decay replaces 33k exp() calls.
        val omega = 2.0 * PI * 60.0 / 16000.0
        val cosStep = cos(omega)
        val sinStep = sin(omega)
        val decayStep = exp(-0.00001)
        var re = 1.0
        var im = 0.0
        var decay = 1.0
        for (i in 0 until n) {
            var v = stretched[i]
            if (i >= d1) v += stretched[i - d1] * 0.24f
            if (i >= d2) v -= stretched[i - d2] * 0.15f
            if (i >= d3) v += stretched[i - d3] * 0.09f
            val w = rng.nextGaussian()
            pink = 0.93f * pink + 0.32f * w
            val sin1 = im.toFloat()
            val sin2 = (2.0 * re * im).toFloat()
            val hum = sin1 * humAmp + sin2 * hum2Amp
            out[i] = (v * gain + pink * pinkAmp + hum * decay.toFloat()).coerceIn(-32768f, 32767f)
            val nextRe = re * cosStep - im * sinStep
            im = re * sinStep + im * cosStep
            re = nextRe
            decay *= decayStep
        }
    }
}
