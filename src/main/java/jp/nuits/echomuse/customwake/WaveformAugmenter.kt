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

    //Deterministic LCG/XorShift RNG for reproducible augmentation without allocation overhead.
    private class FastRng(seed: Int) {
        private var state = if (seed == 0) 0x6D2B79F5 else seed

        fun nextFloat(): Float {
            var x = state
            x = x xor (x shl 13)
            x = x xor (x ushr 17)
            x = x xor (x shl 5)
            state = x
            return ((x.toLong() and 0xFFFFFFFFL).toDouble() / 4294967296.0).toFloat()
        }

        fun nextGaussian(): Float {
            val u1 = nextFloat().coerceAtLeast(1e-7f)
            val u2 = nextFloat()
            return (sqrt(-2.0 * ln(u1.toDouble())) * cos(2.0 * PI * u2.toDouble())).toFloat()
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

        val variantsPcm = arrayOf(
            reverbAndFarField(slice16k, uttRms, rng),
            speedAndColouredNoise(slice16k, centerSample, rate = 1.09f, gain = 0.84f, noiseRms = uttRms * 0.14f, rng = rng),
            slowReverbAndHum(slice16k, centerSample, rate = 0.92f, gain = 0.68f, noiseRms = uttRms * 0.11f, rng = rng),
        )
        try {
            return variantsPcm.map { pcm ->
                extractWindow(pcm, warmupBlocks, windowBlocks, features, rng).packedBase64()
            }
        } finally {
            for (pcm in variantsPcm) pcm.fill(0f)
        }
    }

    private fun extractWindow(
        pcm: FloatArray,
        warmupBlocks: Int,
        windowBlocks: Int,
        features: SpeechFeatures,
        rng: FastRng,
    ): FloatArray {
        val block = FloatArray(PCM_BLOCK_16K)
        val out = FloatArray(windowBlocks * WAKE_CHANNELS)
        try {
            features.reset()
            val extraWarmup = (MIN_WARMUP_BLOCKS - warmupBlocks).coerceAtLeast(0)
            repeat(extraWarmup) {
                for (i in 0 until PCM_BLOCK_16K) block[i] = (rng.nextGaussian() * 18f).coerceIn(-32768f, 32767f)
                features.stepBlock16k(block)
            }
            val totalBlocks = warmupBlocks + windowBlocks
            for (b in 0 until totalBlocks) {
                val base = b * PCM_BLOCK_16K
                for (i in 0 until PCM_BLOCK_16K) {
                    val v = if (base + i < pcm.size) pcm[base + i] else 0f
                    block[i] = v.roundToInt().coerceIn(-32768, 32767).toFloat()
                }
                val emb = features.stepBlock16k(block)
                if (b >= warmupBlocks) {
                    emb.copyInto(out, (b - warmupBlocks) * WAKE_CHANNELS)
                }
            }
            return out
        } finally {
            block.fill(0f)
        }
    }

    // Variant 1: Room impulse response (early reflections + decaying diffuse tail, RT60 ~0.25s) + -11 dB attenuation.
    private fun reverbAndFarField(src: ShortArray, uttRms: Float, rng: FastRng): FloatArray {
        val delays = intArrayOf(0, 176, 304, 464, 688, 944, 1232, 1520, 1840)
        val weights = floatArrayOf(1.0f, 0.36f, -0.25f, 0.19f, -0.14f, 0.10f, 0.07f, -0.05f, 0.035f)
        val attenuation = 0.28f // ~ -11 dB far-field drop
        val noiseStd = (uttRms * 0.025f).coerceIn(12f, 65f)
        val out = FloatArray(src.size)
        var pink = 0f
        for (i in src.indices) {
            var acc = 0f
            for (t in delays.indices) {
                val idx = i - delays[t]
                if (idx >= 0) acc += src[idx] * weights[t]
            }
            val w = rng.nextGaussian()
            pink = 0.92f * pink + 0.35f * w
            out[i] = (acc * attenuation + pink * noiseStd).coerceIn(-32768f, 32767f)
        }
        return out
    }

    // Variant 2: Speed perturbation (1.09x faster speaking rate) + broadband household pink/brown noise.
    private fun speedAndColouredNoise(
        src: ShortArray,
        centerSample: Float,
        rate: Float,
        gain: Float,
        noiseRms: Float,
        rng: FastRng,
    ): FloatArray {
        val out = FloatArray(src.size)
        val noiseAmp = noiseRms.coerceIn(20f, 650f)
        var brown = 0f
        var pink = 0f
        for (i in src.indices) {
            val pos = centerSample + (i - centerSample) * rate
            val sample = interpolate(src, pos)
            val w = rng.nextGaussian()
            brown = 0.985f * brown + 0.12f * w
            pink = 0.92f * pink + 0.30f * w
            val bg = (brown * 0.65f + pink * 0.35f) * noiseAmp
            out[i] = (sample * gain + bg).coerceIn(-32768f, 32767f)
        }
        return out
    }

    // Variant 3: Slower speaking rate (0.92x) + mild room reflections + appliance hum & soft pink noise.
    private fun slowReverbAndHum(
        src: ShortArray,
        centerSample: Float,
        rate: Float,
        gain: Float,
        noiseRms: Float,
        rng: FastRng,
    ): FloatArray {
        val stretched = FloatArray(src.size)
        val out = FloatArray(src.size)
        val humAmp = (noiseRms * 0.35f).coerceIn(15f, 180f)
        val pinkAmp = (noiseRms * 0.75f).coerceIn(18f, 450f)
        var pink = 0f
        try {
            for (i in src.indices) {
                stretched[i] = interpolate(src, centerSample + (i - centerSample) * rate)
            }
            val d1 = 224 // 14 ms
            val d2 = 432 // 27 ms
            val d3 = 736 // 46 ms
            for (i in src.indices) {
                var v = stretched[i]
                if (i >= d1) v += stretched[i - d1] * 0.24f
                if (i >= d2) v -= stretched[i - d2] * 0.15f
                if (i >= d3) v += stretched[i - d3] * 0.09f
                val w = rng.nextGaussian()
                pink = 0.93f * pink + 0.32f * w
                val hum = sin(2.0 * PI * 60.0 * i / 16000.0).toFloat() * humAmp +
                    sin(2.0 * PI * 120.0 * i / 16000.0).toFloat() * (humAmp * 0.4f)
                out[i] = (v * gain + pink * pinkAmp + hum * exp(-0.00001f * i)).coerceIn(-32768f, 32767f)
            }
            return out
        } finally {
            stretched.fill(0f)
        }
    }

    private fun interpolate(src: ShortArray, pos: Float): Float {
        if (src.isEmpty() || pos < 0f || pos > src.lastIndex) return 0f
        val lo = pos.toInt().coerceIn(0, src.lastIndex)
        val hi = (lo + 1).coerceAtMost(src.lastIndex)
        val frac = pos - lo
        return src[lo] * (1f - frac) + src[hi] * frac
    }
}
