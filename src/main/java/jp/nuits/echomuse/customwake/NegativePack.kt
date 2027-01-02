package jp.nuits.echomuse.customwake

import java.lang.ref.SoftReference
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Immutable, zero-copy reader for the quantized `OWWN` v1 negative feature pack (`negatives.bin`).
 * Keeps only the raw uint8 payload (~2.7 MB) in memory instead of dequantizing or duplicating
 * overlapping windows, and provides both 768-byte per-channel affine normalization parameters
 * (for native SIMD/NEON training) and a 96 KB LUT (for pure-Kotlin JVM fallback).
 */
internal class NegativePack private constructor(
    internal val rawBytes: ByteArray,
    private val packScale: FloatArray,
    private val packOffset: FloatArray,
    val trainClipCount: Int,
    val valClipCount: Int,
    private val clipByteStarts: IntArray,
    private val clipStepCounts: IntArray,
    val maxClipSteps: Int,
    val trainFrameCount: Long,
    val trainSum: DoubleArray,
    val trainSumSq: DoubleArray,
) {
    internal val trainClipStarts: IntArray = clipByteStarts.copyOfRange(0, trainClipCount)
    internal val trainClipStepsArray: IntArray = clipStepCounts.copyOfRange(0, trainClipCount)
    internal val valClipStarts: IntArray = clipByteStarts.copyOfRange(trainClipCount, trainClipCount + valClipCount)
    internal val valClipStepsArray: IntArray = clipStepCounts.copyOfRange(trainClipCount, trainClipCount + valClipCount)

    fun trainClipSteps(index: Int): Int = clipStepCounts[index]
    fun valClipSteps(index: Int): Int = clipStepCounts[trainClipCount + index]

    fun decodeTrainClip(index: Int): FloatArray = decodeClipAt(index)
    fun decodeValClip(index: Int): FloatArray = decodeClipAt(trainClipCount + index)

    private fun decodeClipAt(globalIndex: Int): FloatArray {
        val steps = clipStepCounts[globalIndex]
        val out = FloatArray(steps * WAKE_CHANNELS)
        var src = clipByteStarts[globalIndex]
        var dst = 0
        for (s in 0 until steps) {
            for (c in 0 until WAKE_CHANNELS) {
                val q = rawBytes[src++].toInt() and 0xFF
                out[dst++] = packOffset[c] + q * packScale[c]
            }
        }
        return out
    }

    /** Builds compact 768-byte (96 * 2 floats) affine coefficients mapping uint8 q directly to normalized float. */
    fun buildNormAffine(mean: FloatArray, scale: FloatArray): Pair<FloatArray, FloatArray> {
        val normBias = FloatArray(WAKE_CHANNELS)
        val normScale = FloatArray(WAKE_CHANNELS)
        for (c in 0 until WAKE_CHANNELS) {
            normBias[c] = (packOffset[c] - mean[c]) * scale[c]
            normScale[c] = packScale[c] * scale[c]
        }
        return normBias to normScale
    }

    /** Builds a 96 * 256 (96 KB) LUT mapping quantized uint8 channel values directly to normalized floats. */
    fun buildNormLut(mean: FloatArray, scale: FloatArray): FloatArray {
        val lut = FloatArray(WAKE_CHANNELS * 256)
        for (c in 0 until WAKE_CHANNELS) {
            val base = c shl 8
            val off = packOffset[c]
            val pScale = packScale[c]
            val mu = mean[c]
            val nScale = scale[c]
            for (q in 0 until 256) {
                lut[base + q] = (off + q * pScale - mu) * nScale
            }
        }
        return lut
    }

    /** Reads one normalized 16-step window directly into [dst] (`WAKE_INPUTS`) using 768-byte affine params (L1D-resident). */
    fun readNormalizedTrainWindowAffine(
        trainClipIndex: Int,
        stepOffset: Int,
        normBias: FloatArray,
        normScale: FloatArray,
        dst: FloatArray,
    ) {
        val raw = rawBytes
        var src = clipByteStarts[trainClipIndex] + stepOffset * WAKE_CHANNELS
        var dstOff = 0
        for (s in 0 until WAKE_STEPS) {
            for (c in 0 until WAKE_CHANNELS) {
                val q = (raw[src + c].toInt() and 0xFF).toFloat()
                dst[dstOff + c] = normBias[c] + q * normScale[c]
            }
            src += WAKE_CHANNELS
            dstOff += WAKE_CHANNELS
        }
    }

    /** Reads one normalized 16-step window directly into [dst] (`WAKE_INPUTS`) with zero allocation. */
    fun readNormalizedTrainWindow(trainClipIndex: Int, stepOffset: Int, lut: FloatArray, dst: FloatArray) {
        var src = clipByteStarts[trainClipIndex] + stepOffset * WAKE_CHANNELS
        var dstOff = 0
        for (s in 0 until WAKE_STEPS) {
            for (c in 0 until WAKE_CHANNELS) {
                dst[dstOff++] = lut[(c shl 8) or (rawBytes[src++].toInt() and 0xFF)]
            }
        }
    }

    fun projectClipFrames(
        globalClipIndex: Int,
        lut: FloatArray,
        pw: FloatArray,
        pb: FloatArray,
        projBuf: FloatArray,
    ): Int {
        val steps = clipStepCounts[globalClipIndex]
        var src = clipByteStarts[globalClipIndex]
        for (s in 0 until steps) {
            projectOneQuantizedFrame(rawBytes, src, lut, pw, pb, projBuf, s * PROJ_DIM)
            src += WAKE_CHANNELS
        }
        return steps
    }

    private fun projectOneQuantizedFrame(
        data: ByteArray,
        srcOff: Int,
        lut: FloatArray,
        pw: FloatArray,
        pb: FloatArray,
        projBuf: FloatArray,
        pOff: Int,
    ) {
        for (k in 0 until PROJ_DIM) projBuf[pOff + k] = pb[k]
        var base = 0
        for (c in 0 until WAKE_CHANNELS) {
            val x = lut[(c shl 8) or (data[srcOff + c].toInt() and 0xFF)]
            for (k in 0 until PROJ_DIM) projBuf[pOff + k] += x * pw[base + k]
            base += PROJ_DIM
        }
        for (k in 0 until PROJ_DIM) {
            if (projBuf[pOff + k] < 0f) projBuf[pOff + k] = 0f
        }
    }

    fun projectTrainClipFrames(
        trainClipIndex: Int,
        lut: FloatArray,
        pw: FloatArray,
        pb: FloatArray,
        projBuf: FloatArray,
    ): Int = projectClipFrames(trainClipIndex, lut, pw, pb, projBuf)

    fun projectValClipFrames(
        valClipIndex: Int,
        lut: FloatArray,
        pw: FloatArray,
        pb: FloatArray,
        projBuf: FloatArray,
    ): Int = projectClipFrames(trainClipCount + valClipIndex, lut, pw, pb, projBuf)

    companion object {
        private data class CachedEntry(val size: Int, val fingerprint: Long, val pack: NegativePack)
        private val cacheLock = Any()
        private var cachedRef: SoftReference<CachedEntry>? = null

        private fun computeFingerprint(bytes: ByteArray): Long {
            var h = -3750763034362895579L // FNV-1a 64-bit offset basis
            val headerEnd = minOf(bytes.size, 1536)
            for (i in 0 until headerEnd) {
                h = (h xor (bytes[i].toLong() and 0xFFL)) * 1099511628211L
            }
            val stride = maxOf(1, bytes.size / 256)
            var idx = headerEnd
            while (idx < bytes.size) {
                h = (h xor (bytes[idx].toLong() and 0xFFL)) * 1099511628211L
                idx += stride
            }
            return h
        }

        internal fun clearCacheForTest() {
            synchronized(cacheLock) { cachedRef = null }
        }

        internal fun cachedOrLoad(loader: WakeAssetLoader): NegativePack {
            synchronized(cacheLock) {
                cachedRef?.get()?.let { return it.pack }
            }
            val bytes = loader.load("negatives.bin")
            return parse(bytes, useCache = true)
        }

        fun parse(bytes: ByteArray): NegativePack = parse(bytes, useCache = true, fastIntegerStats = true)

        internal fun parse(
            bytes: ByteArray,
            useCache: Boolean,
            fastIntegerStats: Boolean = true,
        ): NegativePack {
            val fp = if (useCache && bytes.size >= 16) computeFingerprint(bytes) else 0L
            if (useCache && bytes.size >= 16) {
                synchronized(cacheLock) {
                    val existing = cachedRef?.get()
                    if (existing != null && existing.size == bytes.size && existing.fingerprint == fp) {
                        return existing.pack
                    }
                }
            }

            require(
                bytes.size >= 16 &&
                    bytes[0] == 'O'.code.toByte() &&
                    bytes[1] == 'W'.code.toByte() &&
                    bytes[2] == 'W'.code.toByte() &&
                    bytes[3] == 'N'.code.toByte(),
            ) { "Invalid negative pack header" }
            val view = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val version = view.getShort(4).toInt() and 0xFFFF
            val channels = view.getShort(6).toInt() and 0xFFFF
            require(version == 1 && channels == WAKE_CHANNELS) { "Incompatible negative pack v$version ch=$channels" }
            val trainCount = view.getInt(8)
            val valCount = view.getInt(12)
            require(trainCount >= 0 && valCount >= 0)
            val total = trainCount + valCount
            var off = 16
            val scale = FloatArray(WAKE_CHANNELS) { c -> view.getFloat(off + c * 4) }
            off += WAKE_CHANNELS * 4
            val offset = FloatArray(WAKE_CHANNELS) { c -> view.getFloat(off + c * 4) }
            off += WAKE_CHANNELS * 4

            val stepCounts = IntArray(total)
            val byteStarts = IntArray(total)
            var maxSteps = WAKE_STEPS
            for (i in 0 until total) {
                val len = view.getShort(off + i * 2).toInt() and 0xFFFF
                stepCounts[i] = len
                if (len > maxSteps) maxSteps = len
            }
            off += total * 2

            var cursor = off
            for (i in 0 until total) {
                byteStarts[i] = cursor
                cursor += stepCounts[i] * WAKE_CHANNELS
            }
            require(cursor <= bytes.size) { "Truncated negative pack" }

            val sum = DoubleArray(WAKE_CHANNELS)
            val sumSq = DoubleArray(WAKE_CHANNELS)
            var frames = 0L

            if (fastIntegerStats) {
                var totalTrainFrames = 0L
                for (i in 0 until trainCount) totalTrainFrames += stepCounts[i]
                frames = totalTrainFrames
                val n = frames.toDouble()
                var src = if (trainCount > 0) byteStarts[0] else 0
                if (totalTrainFrames <= 32_768L) {
                    // 32,768 * 255^2 = 2.130e9 < Int.MAX_VALUE: exact single-pass 32-bit int stats (half size, faster on ARMv7).
                    val sumQ = IntArray(WAKE_CHANNELS)
                    val sumQ2 = IntArray(WAKE_CHANNELS)
                    val fCount = totalTrainFrames.toInt()
                    for (s in 0 until fCount) {
                        for (c in 0 until WAKE_CHANNELS) {
                            val q = bytes[src++].toInt() and 0xFF
                            sumQ[c] += q
                            sumQ2[c] += q * q
                        }
                    }
                    for (c in 0 until WAKE_CHANNELS) {
                        val offD = offset[c].toDouble()
                        val scD = scale[c].toDouble()
                        val sq = sumQ[c].toDouble()
                        val sq2 = sumQ2[c].toDouble()
                        sum[c] = n * offD + scD * sq
                        sumSq[c] = n * offD * offD + 2.0 * offD * scD * sq + scD * scD * sq2
                    }
                } else {
                    val sumQ = LongArray(WAKE_CHANNELS)
                    val sumQ2 = LongArray(WAKE_CHANNELS)
                    val blkQ = IntArray(WAKE_CHANNELS)
                    val blkQ2 = IntArray(WAKE_CHANNELS)
                    var remaining = totalTrainFrames
                    while (remaining > 0L) {
                        val chunkFrames = minOf(remaining, 16_384L).toInt()
                        blkQ.fill(0)
                        blkQ2.fill(0)
                        for (s in 0 until chunkFrames) {
                            for (c in 0 until WAKE_CHANNELS) {
                                val q = bytes[src++].toInt() and 0xFF
                                blkQ[c] += q
                                blkQ2[c] += q * q
                            }
                        }
                        for (c in 0 until WAKE_CHANNELS) {
                            sumQ[c] += blkQ[c].toLong()
                            sumQ2[c] += blkQ2[c].toLong()
                        }
                        remaining -= chunkFrames
                    }
                    for (c in 0 until WAKE_CHANNELS) {
                        val offD = offset[c].toDouble()
                        val scD = scale[c].toDouble()
                        val sq = sumQ[c].toDouble()
                        val sq2 = sumQ2[c].toDouble()
                        sum[c] = n * offD + scD * sq
                        sumSq[c] = n * offD * offD + 2.0 * offD * scD * sq + scD * scD * sq2
                    }
                }
            } else {
                for (i in 0 until trainCount) {
                    val steps = stepCounts[i]
                    var src = byteStarts[i]
                    for (s in 0 until steps) {
                        for (c in 0 until WAKE_CHANNELS) {
                            val q = bytes[src++].toInt() and 0xFF
                            val v = (offset[c] + q * scale[c]).toDouble()
                            sum[c] += v
                            sumSq[c] += v * v
                        }
                        frames++
                    }
                }
            }

            val parsed = NegativePack(
                rawBytes = bytes,
                packScale = scale,
                packOffset = offset,
                trainClipCount = trainCount,
                valClipCount = valCount,
                clipByteStarts = byteStarts,
                clipStepCounts = stepCounts,
                maxClipSteps = maxSteps,
                trainFrameCount = frames,
                trainSum = sum,
                trainSumSq = sumSq,
            )
            if (useCache) {
                synchronized(cacheLock) {
                    cachedRef = SoftReference(CachedEntry(bytes.size, fp, parsed))
                }
            }
            return parsed
        }
    }
}
