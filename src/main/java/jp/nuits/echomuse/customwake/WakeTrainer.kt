package jp.nuits.echomuse.customwake

import android.util.Log
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withPermit
import java.util.concurrent.atomic.AtomicInteger
import kotlin.coroutines.coroutineContext
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Memory- and CPU-optimized pure-Kotlin on-device trainer for custom wake words.
 *
 * Key optimizations for 32-bit ARMv7 / 1 GB RAM Android devices:
 * 1. Zero-copy quantized negative windows via a 96 KB per-channel normalization LUT (< 20 MB peak heap).
 * 2. Streaming per-frame clip projection during hard-negative mining and validation (8x–16x fewer ops).
 * 3. Virtual synthetic hard negatives + on-the-fly positive augmentation with zero heap duplication.
 * 4. All inner math loops extracted into compact (< 16 register) non-suspend methods so ART's 32-bit
 *    ARMv7 JIT compiles them immediately to native VFPv4/NEON code instead of running in the DEX interpreter.
 * 5. Mini-batch size 32 with 3-fold CV + 3-seed full-data ensemble (2 balanced 3-core waves).
 */
internal object WakeTrainer {
    private const val TAG = "CustomWakeTrainer"
    private const val INPUT_DROPOUT = 0.22f
    private const val INPUT_DROPOUT_INT = (INPUT_DROPOUT * 16_777_216f).toInt()
    private const val PROJ_DROPOUT = 0.15f
    private const val PROJ_DROPOUT_INT = (PROJ_DROPOUT * 16_777_216f).toInt()
    private const val HIDDEN_DROPOUT = 0.25f
    private const val HIDDEN_DROPOUT_INT = (HIDDEN_DROPOUT * 16_777_216f).toInt()
    private const val WEIGHT_DECAY = 0.003f
    private const val BATCH_SIZE = 32
    private const val ENSEMBLE_SEEDS = 4
    private const val MAX_SYNTH_CORE = 22

    private const val KIND_NEG_PACK = 0
    private const val KIND_LOCAL = 1
    private const val KIND_SYNTH = 2

    private fun packHandle(kind: Int, a: Int, b: Int = 0): Int =
        (kind shl 30) or if (kind == KIND_SYNTH) a else ((a shl 12) or (b and 0xFFF))

    private fun handleKind(h: Int): Int = (h ushr 30) and 3
    private fun handleClip(h: Int): Int = (h ushr 12) and 0x3FFFF
    private fun handleStep(h: Int): Int = h and 0xFFF
    private fun handleSynthIdx(h: Int): Int = h and 0x3FFFFFFF

    internal class MulberryRng(seed: Int) {
        var state: Int = if (seed == 0) 0x6D2B79F5 else seed

        fun nextUInt(): Int {
            state += 0x6D2B79F5
            var t = state xor (state ushr 15)
            t *= (1 or state)
            var u = t xor (t ushr 7)
            u *= (61 or t)
            t = (t + u) xor t
            return t xor (t ushr 14)
        }

        fun nextFloat(): Float = ((nextUInt() ushr 8).toFloat()) * (1f / 16_777_216f)

        fun nextInt(bound: Int): Int {
            val u = nextUInt().toLong() and 0xFFFFFFFFL
            return ((u * bound) ushr 32).toInt()
        }

        fun nextUnitNoise(): Float = (nextFloat() + nextFloat() - 1f) * 2.4494898f

        fun nextGaussian(): Float {
            val u1 = nextFloat().coerceAtLeast(1e-7f)
            val u2 = nextFloat()
            return (sqrt(-2.0 * ln(u1.toDouble())) * cos(2.0 * PI * u2.toDouble())).toFloat()
        }
    }

    private class NormStats(val mean: FloatArray, val scale: FloatArray)

    private fun computeNormWithPack(negPack: NegativePack, extraClips: List<FloatArray>): NormStats {
        val sum = negPack.trainSum.copyOf()
        val sumSq = negPack.trainSumSq.copyOf()
        var frames = negPack.trainFrameCount
        for (clip in extraClips) {
            val n = clip.size / WAKE_CHANNELS
            for (s in 0 until n) {
                val off = s * WAKE_CHANNELS
                for (c in 0 until WAKE_CHANNELS) {
                    val v = clip[off + c].toDouble()
                    sum[c] += v
                    sumSq[c] += v * v
                }
                frames++
            }
        }
        val denom = frames.coerceAtLeast(1L).toDouble()
        val meanF = FloatArray(WAKE_CHANNELS)
        val scaleF = FloatArray(WAKE_CHANNELS)
        for (c in 0 until WAKE_CHANNELS) {
            val mu = sum[c] / denom
            val variance = (sumSq[c] / denom - mu * mu).coerceAtLeast(0.0)
            meanF[c] = mu.toFloat()
            scaleF[c] = (1.0 / sqrt(variance + 0.01)).toFloat()
        }
        return NormStats(meanF, scaleF)
    }

    private fun normalizeClip(clip: FloatArray, mean: FloatArray, scale: FloatArray): FloatArray {
        val out = FloatArray(clip.size)
        val steps = clip.size / WAKE_CHANNELS
        for (s in 0 until steps) {
            val base = s * WAKE_CHANNELS
            for (c in 0 until WAKE_CHANNELS) {
                out[base + c] = (clip[base + c] - mean[c]) * scale[c]
            }
        }
        return out
    }

    private fun computeStepNormSq(norm: FloatArray, steps: Int): FloatArray {
        val out = FloatArray(steps)
        for (s in 0 until steps) {
            val base = s * WAKE_CHANNELS
            var sq = 0f
            var c = 0
            while (c < WAKE_CHANNELS) {
                val v0 = norm[base + c]
                val v1 = norm[base + c + 1]
                val v2 = norm[base + c + 2]
                val v3 = norm[base + c + 3]
                sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                c += 4
            }
            out[s] = sq
        }
        return out
    }

    private fun bestRelativeShiftFast(
        normA: FloatArray,
        normB: FloatArray,
        normSqA: FloatArray,
        normSqB: FloatArray,
        stepsA: Int,
        stepsB: Int,
        maxShift: Int = 5,
    ): Long {
        var bestShift = 0
        var bestCos = -2f
        for (sh in -maxShift..maxShift) {
            val sStart = max(0, -sh)
            val sEnd = min(stepsA, stepsB - sh)
            if (sEnd - sStart < 8) continue
            var dot = 0f
            var na = 0f
            var nb = 0f
            for (s in sStart until sEnd) {
                val sb = s + sh
                na += normSqA[s]
                nb += normSqB[sb]
                val oa = s * WAKE_CHANNELS
                val ob = sb * WAKE_CHANNELS
                var c = 0
                while (c < WAKE_CHANNELS) {
                    dot += normA[oa + c] * normB[ob + c] +
                        normA[oa + c + 1] * normB[ob + c + 1] +
                        normA[oa + c + 2] * normB[ob + c + 2] +
                        normA[oa + c + 3] * normB[ob + c + 3]
                    c += 4
                }
            }
            val cosSim = (dot / sqrt((na.toDouble() * nb.toDouble()).coerceAtLeast(1e-12))).toFloat()
            if (cosSim > bestCos) {
                bestCos = cosSim
                bestShift = sh
            }
        }
        return (bestShift.toLong() shl 32) or (bestCos.toRawBits().toLong() and 0xFFFFFFFFL)
    }

    private class AlignedData(
        val bySpeaker: List<List<FloatArray>>,
        val coreBySpeaker: List<List<FloatArray>>,
        val core: List<FloatArray>,
        val alignedSpeechEnd: Int,
    )

    private fun alignSpeakers(
        speakerNormClips: List<List<FloatArray>>,
        bgFrame: FloatArray,
    ): AlignedData {
        class Item(val speakerIdx: Int, val norm: FloatArray, val steps: Int, val stepNormSq: FloatArray)

        val flat = ArrayList<Item>()
        for (si in speakerNormClips.indices) {
            for (norm in speakerNormClips[si]) {
                val st = norm.size / WAKE_CHANNELS
                flat.add(Item(si, norm, st, computeStepNormSq(norm, st)))
            }
        }
        val n = flat.size
        // Exploit symmetry cos(i, j) == cos(j, i) to halve O(N^2) cross-correlation work.
        val cosSums = FloatArray(n)
        for (i in 0 until n) {
            val fi = flat[i]
            for (j in i + 1 until n) {
                val fj = flat[j]
                val packed = bestRelativeShiftFast(fi.norm, fj.norm, fi.stepNormSq, fj.stepNormSq, fi.steps, fj.steps)
                val c = Float.fromBits(packed.toInt())
                cosSums[i] += c
                cosSums[j] += c
            }
        }
        var medoid = 0
        var bestSum = Float.NEGATIVE_INFINITY
        for (i in 0 until n) {
            if (cosSums[i] > bestSum) {
                bestSum = cosSums[i]
                medoid = i
            }
        }
        val fm = flat[medoid]
        val shifts = IntArray(n) { idx ->
            if (idx == medoid) 0
            else {
                val fi = flat[idx]
                (bestRelativeShiftFast(fm.norm, fi.norm, fm.stepNormSq, fi.stepNormSq, fm.steps, fi.steps) shr 32).toInt()
            }
        }
        val timelineLen = max(WAKE_STEPS + 2, flat[medoid].steps)
        val stepEnergy = FloatArray(timelineLen)
        for (idx in flat.indices) {
            val item = flat[idx]
            val sh = shifts[idx]
            for (s in 0 until timelineLen) {
                val src = s + sh
                if (src < 0 || src >= item.steps) continue
                var e = 0.0
                val off = src * WAKE_CHANNELS
                for (c in 0 until WAKE_CHANNELS) {
                    val d = (item.norm[off + c] - bgFrame[c]).toDouble()
                    e += d * d
                }
                stepEnergy[s] += sqrt(e).toFloat()
            }
        }
        val minE = stepEnergy.minOrNull() ?: 0f
        val maxE = stepEnergy.maxOrNull() ?: 0f
        var weighted = 0.0
        var total = 0.0
        var lastActive = timelineLen - 3
        val activeCutoff = minE + (maxE - minE) * 0.18f
        for (s in 0 until timelineLen) {
            val w = (stepEnergy[s] - minE).coerceAtLeast(0f).toDouble()
            weighted += s * w
            total += w
            if (stepEnergy[s] >= activeCutoff) lastActive = s
        }
        val centroid = if (total > 0.0) weighted / total else timelineLen * 0.5
        val globalOffset = (centroid - 8.5).roundToInt().coerceIn(0, (timelineLen - WAKE_STEPS).coerceAtLeast(0))
        val alignedSpeechEnd = (lastActive - globalOffset).coerceIn(10, 15)

        val bySpeaker = List(speakerNormClips.size) { ArrayList<FloatArray>() }
        val coreBySpeaker = List(speakerNormClips.size) { ArrayList<FloatArray>() }
        val core = ArrayList<FloatArray>(flat.size)
        val jitters = if (timelineLen - globalOffset >= WAKE_STEPS + 2) {
            intArrayOf(-1, 0, 1, 2)
        } else {
            intArrayOf(-1, 0, 1)
        }
        for (idx in flat.indices) {
            val item = flat[idx]
            val sh = shifts[idx]
            for (jitter in jitters) {
                val win = FloatArray(WAKE_INPUTS)
                for (s in 0 until WAKE_STEPS) {
                    val src = s + sh + globalOffset + jitter
                    val dstOff = s * WAKE_CHANNELS
                    if (src in 0 until item.steps) {
                        item.norm.copyInto(win, dstOff, src * WAKE_CHANNELS, (src + 1) * WAKE_CHANNELS)
                    } else {
                        bgFrame.copyInto(win, dstOff)
                    }
                }
                bySpeaker[item.speakerIdx].add(win)
                if (jitter == 0) {
                    core.add(win)
                    coreBySpeaker[item.speakerIdx].add(win)
                }
            }
        }
        return AlignedData(bySpeaker, coreBySpeaker, core, alignedSpeechEnd)
    }

    private fun buildSuffixPrototypeGate(aligned: AlignedData, bgFrame: FloatArray): SuffixPrototypeGate {
        val protoLen = 3
        val protoEnd = aligned.alignedSpeechEnd.coerceIn(10, 14)
        val protoStart = (protoEnd - protoLen + 1).coerceIn(7, WAKE_STEPS - protoLen)
        val vecLen = protoLen * WAKE_CHANNELS

        var bgNormSq = 0.0
        for (c in 0 until WAKE_CHANNELS) bgNormSq += bgFrame[c].toDouble() * bgFrame[c].toDouble()
        val bgUnit = if (bgNormSq > 1e-4) {
            val invBg = 1.0 / sqrt(bgNormSq)
            FloatArray(WAKE_CHANNELS) { c -> (bgFrame[c] * invBg).toFloat() }
        } else {
            FloatArray(WAKE_CHANNELS)
        }

        val prototypes = ArrayList<FloatArray>(aligned.coreBySpeaker.size)
        var totalClipNormSq = 0.0
        var totalClips = 0
        val orthStep = FloatArray(WAKE_CHANNELS)
        for (spCore in aligned.coreBySpeaker) {
            if (spCore.isEmpty()) continue
            val meanVec = DoubleArray(vecLen)
            for (win in spCore) {
                var clipSq = 0.0
                for (s in 0 until protoLen) {
                    val wb = (protoStart + s) * WAKE_CHANNELS
                    var dotB = 0.0
                    for (c in 0 until WAKE_CHANNELS) dotB += win[wb + c].toDouble() * bgUnit[c].toDouble()
                    val proj = dotB.toFloat()
                    val pb = s * WAKE_CHANNELS
                    for (c in 0 until WAKE_CHANNELS) {
                        val d = (win[wb + c] - proj * bgUnit[c]).toDouble()
                        orthStep[c] = d.toFloat()
                        meanVec[pb + c] += d
                        clipSq += d * d
                    }
                }
                totalClipNormSq += clipSq
                totalClips++
            }
            var normSq = 0.0
            for (i in 0 until vecLen) normSq += meanVec[i] * meanVec[i]
            val invNorm = 1.0 / sqrt(normSq.coerceAtLeast(1e-8))
            prototypes.add(FloatArray(vecLen) { i -> (meanVec[i] * invNorm).toFloat() })
        }
        val meanNormSq = (totalClipNormSq / totalClips.coerceAtLeast(1)).toFloat()
        return SuffixPrototypeGate(
            bgUnit = bgUnit,
            protoStart = protoStart,
            protoLen = protoLen,
            regSq = (meanNormSq * 0.14f).coerceAtLeast(1e-3f),
            lowCos = 0.23f,
            highCos = 0.46f,
            prototypes = prototypes,
        )
    }

    private class SynthSpec(
        val op: Int,
        val coreIdx: Int,
        val negHandle: Int,
        val cut: Int,
        val cut2: Int = 0,
    )

    private val shuffleOrders = arrayOf(
        intArrayOf(2, 3, 0, 1),
        intArrayOf(1, 0, 3, 2),
        intArrayOf(3, 1, 2, 0),
        intArrayOf(0, 2, 1, 3),
    )

    private class NegativePool(
        val negPack: NegativePack,
        val normBias: FloatArray,
        val normScale: FloatArray,
        val localClips: List<FloatArray>,
        val hhHandles: IntArray,
        val talkHandles: IntArray,
        val simHandles: IntArray,
        val genHandles: IntArray,
        val speechTailHandles: IntArray,
        val corePos: List<FloatArray>,
        val synthSpecs: List<SynthSpec>,
    ) {
        val totalSize: Int = genHandles.size + hhHandles.size + talkHandles.size + simHandles.size + synthSpecs.size

        fun readHandle(handle: Int, dst: FloatArray, tmpNeg: FloatArray) {
            when (handleKind(handle)) {
                KIND_NEG_PACK -> {
                    negPack.readNormalizedTrainWindowAffine(handleClip(handle), handleStep(handle), normBias, normScale, dst)
                }
                KIND_LOCAL -> {
                    val clip = localClips[handleClip(handle)]
                    val start = handleStep(handle) * WAKE_CHANNELS
                    clip.copyInto(dst, 0, start, start + WAKE_INPUTS)
                }
                KIND_SYNTH -> {
                    val spec = synthSpecs[handleSynthIdx(handle)]
                    val p = corePos[spec.coreIdx]
                    when (spec.op) {
                        0 -> {
                            for (s in 0 until WAKE_STEPS) {
                                p.copyInto(
                                    dst,
                                    s * WAKE_CHANNELS,
                                    (WAKE_STEPS - 1 - s) * WAKE_CHANNELS,
                                    (WAKE_STEPS - s) * WAKE_CHANNELS,
                                )
                            }
                        }
                        in 1..4 -> {
                            val ord = shuffleOrders[spec.op - 1]
                            for (b in 0 until 4) {
                                val srcStart = ord[b] * 4 * WAKE_CHANNELS
                                p.copyInto(dst, b * 4 * WAKE_CHANNELS, srcStart, srcStart + 4 * WAKE_CHANNELS)
                            }
                        }
                        5 -> {
                            readHandle(spec.negHandle, tmpNeg, dst)
                            val cutIdx = spec.cut * WAKE_CHANNELS
                            p.copyInto(dst, 0, 0, cutIdx)
                            tmpNeg.copyInto(dst, cutIdx, cutIdx, WAKE_INPUTS)
                        }
                        6 -> {
                            readHandle(spec.negHandle, tmpNeg, dst)
                            val suffIdx = (WAKE_STEPS - spec.cut) * WAKE_CHANNELS
                            tmpNeg.copyInto(dst, 0, 0, suffIdx)
                            p.copyInto(dst, suffIdx, suffIdx, WAKE_INPUTS)
                        }
                        8 -> {
                            readHandle(spec.negHandle, tmpNeg, dst)
                            val shiftFloats = spec.cut2 * WAKE_CHANNELS
                            val cutFloats = spec.cut * WAKE_CHANNELS
                            p.copyInto(dst, 0, shiftFloats, shiftFloats + cutFloats)
                            tmpNeg.copyInto(dst, cutFloats, cutFloats, WAKE_INPUTS)
                        }
                        in 10..12 -> {
                            readHandle(spec.negHandle, tmpNeg, dst)
                            val shift = spec.op - 10
                            val rem = WAKE_STEPS - shift
                            p.copyInto(dst, 0, shift * WAKE_CHANNELS, WAKE_INPUTS)
                            for (s in rem until WAKE_STEPS) {
                                p.copyInto(
                                    dst,
                                    s * WAKE_CHANNELS,
                                    (WAKE_STEPS - 1) * WAKE_CHANNELS,
                                    WAKE_INPUTS,
                                )
                            }
                            val startIdx = spec.cut * WAKE_CHANNELS
                            val endIdx = max(spec.cut, spec.cut2) * WAKE_CHANNELS
                            tmpNeg.copyInto(dst, startIdx, startIdx, endIdx)
                        }
                        else -> {
                            readHandle(spec.negHandle, tmpNeg, dst)
                            p.copyInto(dst)
                            val startIdx = spec.cut * WAKE_CHANNELS
                            val endIdx = spec.cut2 * WAKE_CHANNELS
                            tmpNeg.copyInto(dst, startIdx, startIdx, endIdx)
                        }
                    }
                }
            }
        }
    }

    private fun buildNegativePool(
        negPack: NegativePack,
        normBias: FloatArray,
        normScale: FloatArray,
        normHousehold: List<FloatArray>,
        normTalks: List<FloatArray>,
        normSimilar: List<FloatArray>,
        corePos: List<FloatArray>,
        alignedSpeechEnd: Int,
        rng: MulberryRng,
    ): NegativePool {
        val localClips = ArrayList<FloatArray>(normHousehold.size + normTalks.size + normSimilar.size)

        fun collectLocalHandles(clips: List<FloatArray>): IntArray {
            var count = 0
            for (c in clips) {
                val st = c.size / WAKE_CHANNELS
                if (st >= WAKE_STEPS) count += (st - WAKE_STEPS + 1)
            }
            val handles = IntArray(count)
            var out = 0
            for (c in clips) {
                val clipIdx = localClips.size
                localClips.add(c)
                val st = c.size / WAKE_CHANNELS
                for (s in 0..st - WAKE_STEPS) {
                    handles[out++] = packHandle(KIND_LOCAL, clipIdx, s)
                }
            }
            return handles
        }

        val hhHandles = collectLocalHandles(normHousehold)
        val talkHandles = collectLocalHandles(normTalks)
        val simHandles = collectLocalHandles(normSimilar)

        var genCount = 0
        val speechClipCount = min(80, negPack.trainClipCount)
        var speechTailCount = 0
        for (i in 0 until negPack.trainClipCount) {
            val st = negPack.trainClipSteps(i)
            if (st >= WAKE_STEPS) {
                genCount += (st - WAKE_STEPS) / 2 + 1
                if (i < speechClipCount) speechTailCount += (st - WAKE_STEPS) / 3 + 1
            }
        }
        val genHandles = IntArray(genCount)
        val speechTailHandles = IntArray(speechTailCount)
        var gOut = 0
        var sOut = 0
        for (i in 0 until negPack.trainClipCount) {
            val st = negPack.trainClipSteps(i)
            var s = 0
            while (s + WAKE_STEPS <= st) {
                genHandles[gOut++] = packHandle(KIND_NEG_PACK, i, s)
                s += 2
            }
            if (i < speechClipCount) {
                var ts = 0
                while (ts + WAKE_STEPS <= st) {
                    speechTailHandles[sOut++] = packHandle(KIND_NEG_PACK, i, ts)
                    ts += 3
                }
            }
        }

        val selectedCore = if (corePos.size <= MAX_SYNTH_CORE) {
            corePos
        } else {
            val step = corePos.size.toFloat() / MAX_SYNTH_CORE
            List(MAX_SYNTH_CORE) { idx -> corePos[(idx * step).toInt().coerceIn(0, corePos.lastIndex)] }
        }
        val splicePool = if (genHandles.isNotEmpty()) genHandles else hhHandles
        val speechPool = if (speechTailHandles.isNotEmpty()) speechTailHandles else splicePool
        fun pickSuffixSpeech(): Int = if (simHandles.isNotEmpty() && rng.nextFloat() < 0.50f) {
            simHandles[rng.nextInt(simHandles.size)]
        } else {
            speechPool[rng.nextInt(speechPool.size)]
        }
        val synthSpecs = ArrayList<SynthSpec>(selectedCore.size * 22)
        for (ci in selectedCore.indices) {
            synthSpecs.add(SynthSpec(0, ci, 0, 0))
            for (op in 1..4) synthSpecs.add(SynthSpec(op, ci, 0, 0))
            if (splicePool.isNotEmpty()) {
                repeat(3) {
                    val nh = splicePool[rng.nextInt(splicePool.size)]
                    val cut = 5 + rng.nextInt(4)
                    synthSpecs.add(SynthSpec(5, ci, nh, cut))
                    synthSpecs.add(SynthSpec(6, ci, nh, cut))
                }
                val deepMax = min(10, alignedSpeechEnd - 2)
                val deepMin = max(9, deepMax - 1)
                repeat(2) {
                    val nh = splicePool[rng.nextInt(splicePool.size)]
                    val cut = deepMin + rng.nextInt((deepMax - deepMin + 1).coerceAtLeast(1))
                    synthSpecs.add(SynthSpec(5, ci, nh, cut))
                    synthSpecs.add(SynthSpec(6, ci, nh, cut))
                }
                repeat(3) {
                    val nh = splicePool[rng.nextInt(splicePool.size)]
                    val c1 = 5 + rng.nextInt(3)
                    val c2 = min(WAKE_STEPS - 2, c1 + 4)
                    synthSpecs.add(SynthSpec(7, ci, nh, c1, c2))
                }
            }
        }

        return NegativePool(
            negPack = negPack,
            normBias = normBias,
            normScale = normScale,
            localClips = localClips,
            hhHandles = hhHandles,
            talkHandles = talkHandles,
            simHandles = simHandles,
            genHandles = genHandles,
            speechTailHandles = if (speechTailHandles.isNotEmpty()) speechTailHandles else genHandles,
            corePos = selectedCore,
            synthSpecs = synthSpecs,
        )
    }

    private fun materializePositiveSample(
        speakerIdx: Int,
        bySpeaker: List<List<FloatArray>>,
        alignedSpeechEnd: Int,
        bgFrame: FloatArray,
        negPool: NegativePool,
        rng: MulberryRng,
        dst: FloatArray,
        tmpBg: FloatArray,
        tmpShift: FloatArray,
    ) {
        val wins = bySpeaker[speakerIdx]
        val a = wins[rng.nextInt(wins.size)]
        if (rng.nextFloat() < 0.12f) {
            a.copyInto(dst)
            return
        }
        val stretch = rng.nextFloat() < 0.55f
        val rate = if (stretch) 0.86f + rng.nextFloat() * 0.28f else 1f
        val spB = if (bySpeaker.size > 1 && rng.nextFloat() < 0.18f) {
            (speakerIdx + 1 + rng.nextInt(bySpeaker.size - 1)) % bySpeaker.size
        } else {
            speakerIdx
        }
        val winsB = bySpeaker[spB]
        val b = winsB[rng.nextInt(winsB.size)]
        val mixPos = if (spB != speakerIdx) {
            0.12f + rng.nextFloat() * 0.15f
        } else if (rng.nextFloat() < 0.5f) {
            0f
        } else {
            rng.nextFloat() * 0.32f
        }
        val anyBg = negPool.hhHandles.isNotEmpty() || negPool.genHandles.isNotEmpty()
        val farMode = anyBg && rng.nextFloat() < 0.34f
        val useHh = negPool.hhHandles.isNotEmpty() &&
            (negPool.genHandles.isEmpty() || rng.nextFloat() < if (farMode) 0.35f else 0.50f)
        val hasBg = useHh || negPool.genHandles.isNotEmpty()
        val mixBg = if (hasBg) {
            val bgHandle = if (useHh) {
                negPool.hhHandles[rng.nextInt(negPool.hhHandles.size)]
            } else {
                negPool.genHandles[rng.nextInt(negPool.genHandles.size)]
            }
            negPool.readHandle(bgHandle, tmpBg, tmpShift)
            if (farMode) 0.14f + rng.nextFloat() * 0.20f else rng.nextFloat() * 0.20f
        } else {
            0f
        }
        val gain = if (farMode) 0.64f + rng.nextFloat() * 0.34f else 0.86f + rng.nextFloat() * 0.34f
        val noiseStd = if (farMode) 0.05f + rng.nextFloat() * 0.14f else 0.05f + rng.nextFloat() * 0.13f
        val oneMinusMixPos = 1f - mixPos
        val oneMinusMixBg = 1f - mixBg
        val wA = oneMinusMixPos * oneMinusMixBg * gain
        val wB = mixPos * oneMinusMixBg * gain
        val wBg = mixBg * gain
        val nScale = noiseStd * 1.7320508f * (1f / 2147483648.0f)
        var ns = rng.nextUInt().let { if (it == 0) 0x9E3779B9.toInt() else it }

        if (stretch) {
            val center = (WAKE_STEPS - 1) * 0.5f
            for (s in 0 until WAKE_STEPS) {
                val src = center + (s - center) * rate
                val dstOff = s * WAKE_CHANNELS
                if (src < 0f || src > WAKE_STEPS - 1) {
                    if (hasBg) {
                        for (c in 0 until WAKE_CHANNELS) {
                            val v = bgFrame[c] * wA + b[dstOff + c] * wB + tmpBg[dstOff + c] * wBg
                            ns = ns xor (ns shl 13); ns = ns xor (ns ushr 17); ns = ns xor (ns shl 5)
                            dst[dstOff + c] = v + ns.toFloat() * nScale
                        }
                    } else {
                        for (c in 0 until WAKE_CHANNELS) {
                            val v = bgFrame[c] * wA + b[dstOff + c] * wB
                            ns = ns xor (ns shl 13); ns = ns xor (ns ushr 17); ns = ns xor (ns shl 5)
                            dst[dstOff + c] = v + ns.toFloat() * nScale
                        }
                    }
                } else {
                    val lo = floor(src).toInt()
                    val hi = min(WAKE_STEPS - 1, lo + 1)
                    val alpha = src - lo
                    val wLo = (1f - alpha) * wA
                    val wHi = alpha * wA
                    val oLo = lo * WAKE_CHANNELS
                    val oHi = hi * WAKE_CHANNELS
                    if (hasBg) {
                        for (c in 0 until WAKE_CHANNELS) {
                            val v = a[oLo + c] * wLo + a[oHi + c] * wHi + b[dstOff + c] * wB + tmpBg[dstOff + c] * wBg
                            ns = ns xor (ns shl 13); ns = ns xor (ns ushr 17); ns = ns xor (ns shl 5)
                            dst[dstOff + c] = v + ns.toFloat() * nScale
                        }
                    } else {
                        for (c in 0 until WAKE_CHANNELS) {
                            val v = a[oLo + c] * wLo + a[oHi + c] * wHi + b[dstOff + c] * wB
                            ns = ns xor (ns shl 13); ns = ns xor (ns ushr 17); ns = ns xor (ns shl 5)
                            dst[dstOff + c] = v + ns.toFloat() * nScale
                        }
                    }
                }
            }
        } else {
            if (hasBg) {
                for (i in 0 until WAKE_INPUTS) {
                    val v = a[i] * wA + b[i] * wB + tmpBg[i] * wBg
                    ns = ns xor (ns shl 13); ns = ns xor (ns ushr 17); ns = ns xor (ns shl 5)
                    dst[i] = v + ns.toFloat() * nScale
                }
            } else {
                for (i in 0 until WAKE_INPUTS) {
                    val v = a[i] * wA + b[i] * wB
                    ns = ns xor (ns shl 13); ns = ns xor (ns ushr 17); ns = ns xor (ns shl 5)
                    dst[i] = v + ns.toFloat() * nScale
                }
            }
        }
        rng.state = ns

        if (negPool.speechTailHandles.isNotEmpty() && rng.nextFloat() < 0.30f) {
            val shiftLeft = if (alignedSpeechEnd >= 14) (1 + rng.nextInt(2)) else 1
            val tailStart = (alignedSpeechEnd - shiftLeft).coerceIn(13, 14)
            val copyEnd = min(WAKE_STEPS, shiftLeft + tailStart + 1)
            dst.copyInto(dst, 0, shiftLeft * WAKE_CHANNELS, copyEnd * WAKE_CHANNELS)
            val tailHandle = negPool.speechTailHandles[rng.nextInt(negPool.speechTailHandles.size)]
            negPool.readHandle(tailHandle, tmpShift, tmpBg)
            val contScale = 0.72f + rng.nextFloat() * 0.42f
            val tailSteps = WAKE_STEPS - tailStart
            val srcStepOffset = rng.nextInt((WAKE_STEPS - tailSteps).coerceAtLeast(1))
            for (s in 0 until tailSteps) {
                val srcBase = (srcStepOffset + s) * WAKE_CHANNELS
                val dstBase = (tailStart + s) * WAKE_CHANNELS
                if (s == 0 && shiftLeft + tailStart < copyEnd) {
                    val tailWeight = contScale * 0.60f
                    for (c in 0 until WAKE_CHANNELS) {
                        dst[dstBase + c] = dst[dstBase + c] * 0.40f + tmpShift[srcBase + c] * tailWeight + rng.nextUnitNoise() * 0.05f
                    }
                } else {
                    for (c in 0 until WAKE_CHANNELS) {
                        dst[dstBase + c] = tmpShift[srcBase + c] * contScale + rng.nextUnitNoise() * 0.05f
                    }
                }
            }
        }
    }

    private class TopKHeap(private val capacity: Int) {
        val handles = IntArray(capacity)
        private val scores = FloatArray(capacity)
        var size = 0
            private set

        fun offer(handle: Int, score: Float) {
            if (capacity <= 0) return
            if (size < capacity) {
                handles[size] = handle
                scores[size] = score
                siftUp(size)
                size++
            } else if (score > scores[0]) {
                handles[0] = handle
                scores[0] = score
                siftDown(0)
            }
        }

        private fun siftUp(idx: Int) {
            var i = idx
            while (i > 0) {
                val parent = (i - 1) ushr 1
                if (scores[i] >= scores[parent]) break
                swap(i, parent)
                i = parent
            }
        }

        private fun siftDown(idx: Int) {
            var i = idx
            val half = size ushr 1
            while (i < half) {
                var child = (i shl 1) + 1
                val right = child + 1
                if (right < size && scores[right] < scores[child]) child = right
                if (scores[i] <= scores[child]) break
                swap(i, child)
                i = child
            }
        }

        private fun swap(a: Int, b: Int) {
            val th = handles[a]
            handles[a] = handles[b]
            handles[b] = th
            val ts = scores[a]
            scores[a] = scores[b]
            scores[b] = ts
        }
    }

    private class HeadTrainer(seed: Int) {
        private val rng = MulberryRng(seed)
        private var dropState = (seed xor 0x243F6A88).let { if (it == 0) 0x13579BDF else it }
        val pw = glorot(WAKE_CHANNELS * PROJ_DIM, WAKE_CHANNELS, PROJ_DIM)
        val pb = FloatArray(PROJ_DIM)
        val w1 = glorot(PROJ_INPUTS * HIDDEN_DIM, PROJ_INPUTS, HIDDEN_DIM)
        val b1 = FloatArray(HIDDEN_DIM)
        val w2 = glorot(HIDDEN_DIM, HIDDEN_DIM, 1)
        var b2 = -1.5f

        private val mPw = FloatArray(pw.size)
        private val vPw = FloatArray(pw.size)
        private val mPb = FloatArray(pb.size)
        private val vPb = FloatArray(pb.size)
        private val mW1 = FloatArray(w1.size)
        private val vW1 = FloatArray(w1.size)
        private val mB1 = FloatArray(b1.size)
        private val vB1 = FloatArray(b1.size)
        private val mW2 = FloatArray(w2.size)
        private val vW2 = FloatArray(w2.size)
        private var mB2 = 0f
        private var vB2 = 0f
        private var stepCount = 0

        private val xBuf = FloatArray(WAKE_INPUTS)
        private val tmpBg = FloatArray(WAKE_INPUTS)
        private val tmpAux = FloatArray(WAKE_INPUTS)
        private val keptCh = IntArray(WAKE_CHANNELS)
        private var nKeptCh = 0
        private val proj = FloatArray(PROJ_INPUTS)
        private val projMask = FloatArray(PROJ_INPUTS)
        private val hid = FloatArray(HIDDEN_DIM)
        private val hidMask = FloatArray(HIDDEN_DIM)
        private val activeHidIdx = IntArray(HIDDEN_DIM)
        private val activeHidVal = FloatArray(HIDDEN_DIM)
        private val dProj = FloatArray(PROJ_INPUTS)
        private val actDpSteps = IntArray(WAKE_STEPS)
        private val actDpScaled = FloatArray(PROJ_INPUTS)
        private val gPw = FloatArray(pw.size)
        private val gPb = FloatArray(pb.size)
        private val gW1 = FloatArray(w1.size)
        private val gB1 = FloatArray(b1.size)
        private val gW2 = FloatArray(w2.size)
        private var gB2 = 0f
        private val pwFused = FloatArray(pw.size)
        private val pbFused = FloatArray(pb.size)
        private var allTrainProj = FloatArray(0)
        private var trainProjOffsets = IntArray(0)
        private var allLocalProj = FloatArray(0)
        private var localProjOffsets = IntArray(0)
        private var coreProjBuf = FloatArray(0)
        private val synthProjTmp = FloatArray(PROJ_INPUTS)

        private fun glorot(size: Int, fanIn: Int, fanOut: Int): FloatArray {
            val limit = sqrt(6.0 / (fanIn + fanOut)).toFloat()
            return FloatArray(size) { (rng.nextFloat() * 2f - 1f) * limit }
        }

        fun toHead(): BottleneckHead = BottleneckHead(
            pw = pw.copyOf(),
            pb = pb.copyOf(),
            w1 = w1.copyOf(),
            b1 = b1.copyOf(),
            w2 = w2.copyOf(),
            b2 = b2,
        )

        // Compact non-suspend methods below stay under ~14 virtual registers so ART 32-bit ARMv7
        // JIT compiles every hot inner loop to native VFPv4/NEON code within the first epoch.

        private fun scoreProjectedInBuf(buf: FloatArray, startOffset: Int): Float {
            val b1 = this.b1
            val w1 = this.w1
            val w2 = this.w2
            var logit = b2
            var jOff = 0
            while (jOff < HIDDEN_DIM) {
                var h0 = b1[jOff]; var h1 = b1[jOff + 1]; var h2 = b1[jOff + 2]; var h3 = b1[jOff + 3]
                var h4 = b1[jOff + 4]; var h5 = b1[jOff + 5]; var h6 = b1[jOff + 6]; var h7 = b1[jOff + 7]
                var base = jOff
                for (i in 0 until PROJ_INPUTS) {
                    val x = buf[startOffset + i]
                    if (x != 0f) {
                        h0 += x * w1[base]; h1 += x * w1[base + 1]
                        h2 += x * w1[base + 2]; h3 += x * w1[base + 3]
                        h4 += x * w1[base + 4]; h5 += x * w1[base + 5]
                        h6 += x * w1[base + 6]; h7 += x * w1[base + 7]
                    }
                    base += HIDDEN_DIM
                }
                if (h0 > 0f) logit += h0 * w2[jOff]
                if (h1 > 0f) logit += h1 * w2[jOff + 1]
                if (h2 > 0f) logit += h2 * w2[jOff + 2]
                if (h3 > 0f) logit += h3 * w2[jOff + 3]
                if (h4 > 0f) logit += h4 * w2[jOff + 4]
                if (h5 > 0f) logit += h5 * w2[jOff + 5]
                if (h6 > 0f) logit += h6 * w2[jOff + 6]
                if (h7 > 0f) logit += h7 * w2[jOff + 7]
                jOff += 8
            }
            return 1f / (1f + exp(-logit.coerceIn(-30f, 30f)))
        }

        private fun prepareFusedQuantProjection(normBias: FloatArray, normScale: FloatArray) {
            val pw = this.pw
            val pb = this.pb
            val pwF = this.pwFused
            val pbF = this.pbFused
            pb.copyInto(pbF)
            var base = 0
            for (c in 0 until WAKE_CHANNELS) {
                val bias = normBias[c]
                val sc = normScale[c]
                for (k in 0 until PROJ_DIM) {
                    val w = pw[base + k]
                    pbF[k] += bias * w
                    pwF[base + k] = sc * w
                }
                base += PROJ_DIM
            }
        }

        private fun projectOneQuantizedFrameFused(
            data: ByteArray,
            srcOff: Int,
            dst: FloatArray,
            pOff: Int,
        ) {
            val pwF = this.pwFused
            val pbF = this.pbFused
            var p0 = pbF[0]; var p1 = pbF[1]; var p2 = pbF[2]; var p3 = pbF[3]
            var p4 = pbF[4]; var p5 = pbF[5]; var p6 = pbF[6]; var p7 = pbF[7]
            var p8 = pbF[8]; var p9 = pbF[9]; var p10 = pbF[10]; var p11 = pbF[11]
            var p12 = pbF[12]; var p13 = pbF[13]; var p14 = pbF[14]; var p15 = pbF[15]
            var base = 0
            for (c in 0 until WAKE_CHANNELS) {
                val q = (data[srcOff + c].toInt() and 0xFF).toFloat()
                if (q != 0f) {
                    p0 += q * pwF[base]; p1 += q * pwF[base + 1]; p2 += q * pwF[base + 2]; p3 += q * pwF[base + 3]
                    p4 += q * pwF[base + 4]; p5 += q * pwF[base + 5]; p6 += q * pwF[base + 6]; p7 += q * pwF[base + 7]
                    p8 += q * pwF[base + 8]; p9 += q * pwF[base + 9]; p10 += q * pwF[base + 10]; p11 += q * pwF[base + 11]
                    p12 += q * pwF[base + 12]; p13 += q * pwF[base + 13]; p14 += q * pwF[base + 14]; p15 += q * pwF[base + 15]
                }
                base += PROJ_DIM
            }
            dst[pOff] = if (p0 > 0f) p0 else 0f; dst[pOff + 1] = if (p1 > 0f) p1 else 0f
            dst[pOff + 2] = if (p2 > 0f) p2 else 0f; dst[pOff + 3] = if (p3 > 0f) p3 else 0f
            dst[pOff + 4] = if (p4 > 0f) p4 else 0f; dst[pOff + 5] = if (p5 > 0f) p5 else 0f
            dst[pOff + 6] = if (p6 > 0f) p6 else 0f; dst[pOff + 7] = if (p7 > 0f) p7 else 0f
            dst[pOff + 8] = if (p8 > 0f) p8 else 0f; dst[pOff + 9] = if (p9 > 0f) p9 else 0f
            dst[pOff + 10] = if (p10 > 0f) p10 else 0f; dst[pOff + 11] = if (p11 > 0f) p11 else 0f
            dst[pOff + 12] = if (p12 > 0f) p12 else 0f; dst[pOff + 13] = if (p13 > 0f) p13 else 0f
            dst[pOff + 14] = if (p14 > 0f) p14 else 0f; dst[pOff + 15] = if (p15 > 0f) p15 else 0f
        }

        private fun projectOneLocalFrame(src: FloatArray, xOff: Int, dst: FloatArray, pOff: Int) {
            val pw = this.pw
            val pb = this.pb
            var p0 = pb[0]; var p1 = pb[1]; var p2 = pb[2]; var p3 = pb[3]
            var p4 = pb[4]; var p5 = pb[5]; var p6 = pb[6]; var p7 = pb[7]
            var p8 = pb[8]; var p9 = pb[9]; var p10 = pb[10]; var p11 = pb[11]
            var p12 = pb[12]; var p13 = pb[13]; var p14 = pb[14]; var p15 = pb[15]
            var base = 0
            for (c in 0 until WAKE_CHANNELS) {
                val x = src[xOff + c]
                p0 += x * pw[base]; p1 += x * pw[base + 1]; p2 += x * pw[base + 2]; p3 += x * pw[base + 3]
                p4 += x * pw[base + 4]; p5 += x * pw[base + 5]; p6 += x * pw[base + 6]; p7 += x * pw[base + 7]
                p8 += x * pw[base + 8]; p9 += x * pw[base + 9]; p10 += x * pw[base + 10]; p11 += x * pw[base + 11]
                p12 += x * pw[base + 12]; p13 += x * pw[base + 13]; p14 += x * pw[base + 14]; p15 += x * pw[base + 15]
                base += PROJ_DIM
            }
            dst[pOff] = if (p0 > 0f) p0 else 0f; dst[pOff + 1] = if (p1 > 0f) p1 else 0f
            dst[pOff + 2] = if (p2 > 0f) p2 else 0f; dst[pOff + 3] = if (p3 > 0f) p3 else 0f
            dst[pOff + 4] = if (p4 > 0f) p4 else 0f; dst[pOff + 5] = if (p5 > 0f) p5 else 0f
            dst[pOff + 6] = if (p6 > 0f) p6 else 0f; dst[pOff + 7] = if (p7 > 0f) p7 else 0f
            dst[pOff + 8] = if (p8 > 0f) p8 else 0f; dst[pOff + 9] = if (p9 > 0f) p9 else 0f
            dst[pOff + 10] = if (p10 > 0f) p10 else 0f; dst[pOff + 11] = if (p11 > 0f) p11 else 0f
            dst[pOff + 12] = if (p12 > 0f) p12 else 0f; dst[pOff + 13] = if (p13 > 0f) p13 else 0f
            dst[pOff + 14] = if (p14 > 0f) p14 else 0f; dst[pOff + 15] = if (p15 > 0f) p15 else 0f
        }

        private fun forwardProjectSample(invKeepIn: Float, invKeepProj: Float) {
            val xBuf = this.xBuf
            val pw = this.pw
            val pb = this.pb
            val proj = this.proj
            val projMask = this.projMask
            val kept = this.keptCh
            var ds = dropState
            var nKept = 0
            for (c in 0 until WAKE_CHANNELS) {
                ds = ds xor (ds shl 13)
                ds = ds xor (ds ushr 17)
                ds = ds xor (ds shl 5)
                if ((ds ushr 8) >= INPUT_DROPOUT_INT) {
                    kept[nKept++] = c
                }
            }
            nKeptCh = nKept

            val pb0 = pb[0]; val pb1 = pb[1]; val pb2 = pb[2]; val pb3 = pb[3]
            val pb4 = pb[4]; val pb5 = pb[5]; val pb6 = pb[6]; val pb7 = pb[7]
            val pb8 = pb[8]; val pb9 = pb[9]; val pb10 = pb[10]; val pb11 = pb[11]
            val pb12 = pb[12]; val pb13 = pb[13]; val pb14 = pb[14]; val pb15 = pb[15]

            for (s in 0 until WAKE_STEPS) {
                val xOff = s * WAKE_CHANNELS
                val pOff = s * PROJ_DIM
                var p0 = 0f; var p1 = 0f; var p2 = 0f; var p3 = 0f
                var p4 = 0f; var p5 = 0f; var p6 = 0f; var p7 = 0f
                var p8 = 0f; var p9 = 0f; var p10 = 0f; var p11 = 0f
                var p12 = 0f; var p13 = 0f; var p14 = 0f; var p15 = 0f
                for (ki in 0 until nKept) {
                    val c = kept[ki]
                    val xv = xBuf[xOff + c]
                    val base = c * PROJ_DIM
                    p0 += xv * pw[base]; p1 += xv * pw[base + 1]; p2 += xv * pw[base + 2]; p3 += xv * pw[base + 3]
                    p4 += xv * pw[base + 4]; p5 += xv * pw[base + 5]; p6 += xv * pw[base + 6]; p7 += xv * pw[base + 7]
                    p8 += xv * pw[base + 8]; p9 += xv * pw[base + 9]; p10 += xv * pw[base + 10]; p11 += xv * pw[base + 11]
                    p12 += xv * pw[base + 12]; p13 += xv * pw[base + 13]; p14 += xv * pw[base + 14]; p15 += xv * pw[base + 15]
                }
                proj[pOff] = pb0 + p0 * invKeepIn; proj[pOff + 1] = pb1 + p1 * invKeepIn
                proj[pOff + 2] = pb2 + p2 * invKeepIn; proj[pOff + 3] = pb3 + p3 * invKeepIn
                proj[pOff + 4] = pb4 + p4 * invKeepIn; proj[pOff + 5] = pb5 + p5 * invKeepIn
                proj[pOff + 6] = pb6 + p6 * invKeepIn; proj[pOff + 7] = pb7 + p7 * invKeepIn
                proj[pOff + 8] = pb8 + p8 * invKeepIn; proj[pOff + 9] = pb9 + p9 * invKeepIn
                proj[pOff + 10] = pb10 + p10 * invKeepIn; proj[pOff + 11] = pb11 + p11 * invKeepIn
                proj[pOff + 12] = pb12 + p12 * invKeepIn; proj[pOff + 13] = pb13 + p13 * invKeepIn
                proj[pOff + 14] = pb14 + p14 * invKeepIn; proj[pOff + 15] = pb15 + p15 * invKeepIn
                for (k in 0 until PROJ_DIM) {
                    val v = proj[pOff + k]
                    if (v <= 0f) {
                        proj[pOff + k] = 0f
                        projMask[pOff + k] = 0f
                    } else {
                        ds = ds xor (ds shl 13)
                        ds = ds xor (ds ushr 17)
                        ds = ds xor (ds shl 5)
                        if ((ds ushr 8) < PROJ_DROPOUT_INT) {
                            proj[pOff + k] = 0f
                            projMask[pOff + k] = 0f
                        } else {
                            proj[pOff + k] = v * invKeepProj
                            projMask[pOff + k] = invKeepProj
                        }
                    }
                }
            }
            dropState = ds
        }

        private fun forwardHiddenAndLogit(invKeepHid: Float): Float {
            val proj = this.proj
            val w1 = this.w1
            val b1 = this.b1
            val hid = this.hid
            val hidMask = this.hidMask
            val w2 = this.w2
            var jOff = 0
            while (jOff < HIDDEN_DIM) {
                var h0 = b1[jOff]; var h1 = b1[jOff + 1]; var h2 = b1[jOff + 2]; var h3 = b1[jOff + 3]
                var h4 = b1[jOff + 4]; var h5 = b1[jOff + 5]; var h6 = b1[jOff + 6]; var h7 = b1[jOff + 7]
                var base = jOff
                for (i in 0 until PROJ_INPUTS) {
                    val pv = proj[i]
                    if (pv != 0f) {
                        h0 += pv * w1[base]; h1 += pv * w1[base + 1]
                        h2 += pv * w1[base + 2]; h3 += pv * w1[base + 3]
                        h4 += pv * w1[base + 4]; h5 += pv * w1[base + 5]
                        h6 += pv * w1[base + 6]; h7 += pv * w1[base + 7]
                    }
                    base += HIDDEN_DIM
                }
                hid[jOff] = h0; hid[jOff + 1] = h1; hid[jOff + 2] = h2; hid[jOff + 3] = h3
                hid[jOff + 4] = h4; hid[jOff + 5] = h5; hid[jOff + 6] = h6; hid[jOff + 7] = h7
                jOff += 8
            }
            var ds = dropState
            var logit = b2
            for (j in 0 until HIDDEN_DIM) {
                val v = hid[j]
                if (v <= 0f) {
                    hid[j] = 0f
                    hidMask[j] = 0f
                } else {
                    ds = ds xor (ds shl 13)
                    ds = ds xor (ds ushr 17)
                    ds = ds xor (ds shl 5)
                    if ((ds ushr 8) < HIDDEN_DROPOUT_INT) {
                        hid[j] = 0f
                        hidMask[j] = 0f
                    } else {
                        val hv = v * invKeepHid
                        hid[j] = hv
                        hidMask[j] = invKeepHid
                        logit += hv * w2[j]
                    }
                }
            }
            dropState = ds
            return logit
        }

        private fun backwardHiddenLayer(dLogit: Float): Boolean {
            val hid = this.hid
            val hidMask = this.hidMask
            val w2 = this.w2
            val gW2 = this.gW2
            val gB1 = this.gB1
            val actIdx = this.activeHidIdx
            val actVal = this.activeHidVal
            gB2 += dLogit
            var activeCount = 0
            for (j in 0 until HIDDEN_DIM) {
                val hj = hid[j]
                if (hj != 0f) {
                    gW2[j] += hj * dLogit
                    val dh = w2[j] * dLogit * hidMask[j]
                    gB1[j] += dh
                    actIdx[activeCount] = j
                    actVal[activeCount] = dh
                    activeCount++
                }
            }
            if (activeCount == 0) return false

            val proj = this.proj
            val projMask = this.projMask
            val w1 = this.w1
            val gW1 = this.gW1
            val dProj = this.dProj
            for (i in 0 until PROJ_INPUTS) {
                val pv = proj[i]
                if (pv != 0f) {
                    val base = i * HIDDEN_DIM
                    var dp = 0f
                    var a = 0
                    while (a + 4 <= activeCount) {
                        val j0 = base + actIdx[a]; val d0 = actVal[a]
                        val j1 = base + actIdx[a + 1]; val d1 = actVal[a + 1]
                        val j2 = base + actIdx[a + 2]; val d2 = actVal[a + 2]
                        val j3 = base + actIdx[a + 3]; val d3 = actVal[a + 3]
                        gW1[j0] += pv * d0; gW1[j1] += pv * d1
                        gW1[j2] += pv * d2; gW1[j3] += pv * d3
                        dp += w1[j0] * d0 + w1[j1] * d1 + w1[j2] * d2 + w1[j3] * d3
                        a += 4
                    }
                    while (a < activeCount) {
                        val j = base + actIdx[a]
                        val dh = actVal[a]
                        gW1[j] += pv * dh
                        dp += w1[j] * dh
                        a++
                    }
                    dProj[i] = dp * projMask[i]
                } else {
                    dProj[i] = 0f
                }
            }
            return true
        }

        private fun backwardProjectSample(invKeepIn: Float) {
            val dProj = this.dProj
            val gPb = this.gPb
            val actSteps = this.actDpSteps
            val actDp = this.actDpScaled
            var nAct = 0
            for (s in 0 until WAKE_STEPS) {
                val pOff = s * PROJ_DIM
                var any = false
                for (k in 0 until PROJ_DIM) {
                    if (dProj[pOff + k] != 0f) {
                        any = true
                        break
                    }
                }
                if (!any) continue
                val dstOff = nAct * PROJ_DIM
                for (k in 0 until PROJ_DIM) {
                    val dp = dProj[pOff + k]
                    gPb[k] += dp
                    actDp[dstOff + k] = dp * invKeepIn
                }
                actSteps[nAct++] = s * WAKE_CHANNELS
            }
            if (nAct == 0) return

            val xBuf = this.xBuf
            val kept = this.keptCh
            val nKept = this.nKeptCh
            val gPw = this.gPw
            // Channel-outer loop loads and stores gPw[c][0..15] once per sample instead of 16x.
            for (ki in 0 until nKept) {
                val c = kept[ki]
                val base = c * PROJ_DIM
                var g0 = gPw[base]; var g1 = gPw[base + 1]; var g2 = gPw[base + 2]; var g3 = gPw[base + 3]
                var g4 = gPw[base + 4]; var g5 = gPw[base + 5]; var g6 = gPw[base + 6]; var g7 = gPw[base + 7]
                var g8 = gPw[base + 8]; var g9 = gPw[base + 9]; var g10 = gPw[base + 10]; var g11 = gPw[base + 11]
                var g12 = gPw[base + 12]; var g13 = gPw[base + 13]; var g14 = gPw[base + 14]; var g15 = gPw[base + 15]
                var dpOff = 0
                for (si in 0 until nAct) {
                    val xv = xBuf[actSteps[si] + c]
                    g0 += xv * actDp[dpOff]; g1 += xv * actDp[dpOff + 1]
                    g2 += xv * actDp[dpOff + 2]; g3 += xv * actDp[dpOff + 3]
                    g4 += xv * actDp[dpOff + 4]; g5 += xv * actDp[dpOff + 5]
                    g6 += xv * actDp[dpOff + 6]; g7 += xv * actDp[dpOff + 7]
                    g8 += xv * actDp[dpOff + 8]; g9 += xv * actDp[dpOff + 9]
                    g10 += xv * actDp[dpOff + 10]; g11 += xv * actDp[dpOff + 11]
                    g12 += xv * actDp[dpOff + 12]; g13 += xv * actDp[dpOff + 13]
                    g14 += xv * actDp[dpOff + 14]; g15 += xv * actDp[dpOff + 15]
                    dpOff += PROJ_DIM
                }
                gPw[base] = g0; gPw[base + 1] = g1; gPw[base + 2] = g2; gPw[base + 3] = g3
                gPw[base + 4] = g4; gPw[base + 5] = g5; gPw[base + 6] = g6; gPw[base + 7] = g7
                gPw[base + 8] = g8; gPw[base + 9] = g9; gPw[base + 10] = g10; gPw[base + 11] = g11
                gPw[base + 12] = g12; gPw[base + 13] = g13; gPw[base + 14] = g14; gPw[base + 15] = g15
            }
        }

        private fun trainOneSample(
            target: Float,
            invBatch: Float,
            invKeepIn: Float,
            invKeepProj: Float,
            invKeepHid: Float,
        ) {
            forwardProjectSample(invKeepIn, invKeepProj)
            val logit = forwardHiddenAndLogit(invKeepHid)
            val pred = 1f / (1f + exp(-logit.coerceIn(-30f, 30f)))
            val dLogit = (pred - target) * invBatch
            if (backwardHiddenLayer(dLogit)) {
                backwardProjectSample(invKeepIn)
            }
        }

        private fun trainEpochNonSuspend(
            order: IntArray,
            posCount: Int,
            bySpeaker: List<List<FloatArray>>,
            alignedSpeechEnd: Int,
            bgFrame: FloatArray,
            negHandles: IntArray,
            negPool: NegativePool,
            lr: Float,
        ) {
            val total = order.size
            val numSpeakers = bySpeaker.size
            val invKeepIn = 1f / (1f - INPUT_DROPOUT)
            val invKeepProj = 1f / (1f - PROJ_DROPOUT)
            val invKeepHid = 1f / (1f - HIDDEN_DROPOUT)

            for (i in total - 1 downTo 1) {
                val j = rng.nextInt(i + 1)
                val tmp = order[i]
                order[i] = order[j]
                order[j] = tmp
            }

            var batchStart = 0
            while (batchStart < total) {
                val batchEnd = min(total, batchStart + BATCH_SIZE)
                val invBatch = 1f / (batchEnd - batchStart)
                gPw.fill(0f)
                gPb.fill(0f)
                gW1.fill(0f)
                gB1.fill(0f)
                gW2.fill(0f)
                gB2 = 0f

                for (bi in batchStart until batchEnd) {
                    val idx = order[bi]
                    val target: Float
                    if (idx < posCount) {
                        materializePositiveSample(
                            speakerIdx = idx % numSpeakers,
                            bySpeaker = bySpeaker,
                            alignedSpeechEnd = alignedSpeechEnd,
                            bgFrame = bgFrame,
                            negPool = negPool,
                            rng = rng,
                            dst = xBuf,
                            tmpBg = tmpBg,
                            tmpShift = tmpAux,
                        )
                        target = 1f
                    } else {
                        negPool.readHandle(negHandles[idx - posCount], xBuf, tmpAux)
                        target = 0f
                    }
                    trainOneSample(target, invBatch, invKeepIn, invKeepProj, invKeepHid)
                }
                stepAdamW(lr)
                batchStart = batchEnd
            }
        }

        private fun assembleSynthProjected(
            spec: SynthSpec,
            coreProj: FloatArray,
            negProjBuf: FloatArray,
            negProjOff: Int,
            dst: FloatArray,
        ) {
            val pOff = spec.coreIdx * PROJ_INPUTS
            when (spec.op) {
                0 -> {
                    for (s in 0 until WAKE_STEPS) {
                        coreProj.copyInto(
                            dst,
                            s * PROJ_DIM,
                            pOff + (WAKE_STEPS - 1 - s) * PROJ_DIM,
                            pOff + (WAKE_STEPS - s) * PROJ_DIM,
                        )
                    }
                }
                in 1..4 -> {
                    val ord = shuffleOrders[spec.op - 1]
                    for (b in 0 until 4) {
                        val srcStart = pOff + ord[b] * 4 * PROJ_DIM
                        coreProj.copyInto(dst, b * 4 * PROJ_DIM, srcStart, srcStart + 4 * PROJ_DIM)
                    }
                }
                5 -> {
                    val cutF = spec.cut * PROJ_DIM
                    coreProj.copyInto(dst, 0, pOff, pOff + cutF)
                    negProjBuf.copyInto(dst, cutF, negProjOff + cutF, negProjOff + PROJ_INPUTS)
                }
                6 -> {
                    val suffF = (WAKE_STEPS - spec.cut) * PROJ_DIM
                    negProjBuf.copyInto(dst, 0, negProjOff, negProjOff + suffF)
                    coreProj.copyInto(dst, suffF, pOff + suffF, pOff + PROJ_INPUTS)
                }
                8 -> {
                    val shiftF = spec.cut2 * PROJ_DIM
                    val cutF = spec.cut * PROJ_DIM
                    coreProj.copyInto(dst, 0, pOff + shiftF, pOff + shiftF + cutF)
                    negProjBuf.copyInto(dst, cutF, negProjOff + cutF, negProjOff + PROJ_INPUTS)
                }
                in 10..12 -> {
                    val shift = spec.op - 10
                    val rem = WAKE_STEPS - shift
                    coreProj.copyInto(dst, 0, pOff + shift * PROJ_DIM, pOff + PROJ_INPUTS)
                    for (s in rem until WAKE_STEPS) {
                        coreProj.copyInto(dst, s * PROJ_DIM, pOff + (WAKE_STEPS - 1) * PROJ_DIM, pOff + PROJ_INPUTS)
                    }
                    val startF = spec.cut * PROJ_DIM
                    val endF = max(spec.cut, spec.cut2) * PROJ_DIM
                    negProjBuf.copyInto(dst, startF, negProjOff + startF, negProjOff + endF)
                }
                else -> {
                    coreProj.copyInto(dst, 0, pOff, pOff + PROJ_INPUTS)
                    val startF = spec.cut * PROJ_DIM
                    val endF = spec.cut2 * PROJ_DIM
                    negProjBuf.copyInto(dst, startF, negProjOff + startF, negProjOff + endF)
                }
            }
        }

        suspend fun mineTopHardNegatives(
            pool: NegativePool,
            normBias: FloatArray,
            normScale: FloatArray,
            realQuota: Int,
            synthQuota: Int,
        ): IntArray {
            val realPoolSize = pool.totalSize - pool.synthSpecs.size
            val realHeap = TopKHeap(min(realQuota, realPoolSize))
            val synthHeap = TopKHeap(min(synthQuota, pool.synthSpecs.size))
            val negPack = pool.negPack
            val rawBytes = negPack.rawBytes
            val trainStarts = negPack.trainClipStarts
            prepareFusedQuantProjection(normBias, normScale)

            // Allocate reusable flat projection caches once per trainer so synth mining skips 96-dim re-projection.
            if (trainProjOffsets.size != negPack.trainClipCount) {
                trainProjOffsets = IntArray(negPack.trainClipCount)
                var tot = 0
                for (ci in 0 until negPack.trainClipCount) {
                    trainProjOffsets[ci] = tot
                    tot += negPack.trainClipSteps(ci)
                }
                allTrainProj = FloatArray(tot * PROJ_DIM)
            }
            if (localProjOffsets.size != pool.localClips.size) {
                localProjOffsets = IntArray(pool.localClips.size)
                var tot = 0
                for (ci in pool.localClips.indices) {
                    localProjOffsets[ci] = tot
                    tot += pool.localClips[ci].size / WAKE_CHANNELS
                }
                allLocalProj = FloatArray(tot * PROJ_DIM)
            }
            if (coreProjBuf.size != pool.corePos.size * PROJ_INPUTS) {
                coreProjBuf = FloatArray(pool.corePos.size * PROJ_INPUTS)
            }

            val trProj = allTrainProj
            for (ci in 0 until negPack.trainClipCount) {
                if ((ci and 15) == 0) coroutineContext.ensureActive()
                val steps = negPack.trainClipSteps(ci)
                val baseStep = trainProjOffsets[ci]
                var src = trainStarts[ci]
                for (s in 0 until steps) {
                    projectOneQuantizedFrameFused(rawBytes, src, trProj, (baseStep + s) * PROJ_DIM)
                    src += WAKE_CHANNELS
                }
                var s = 0
                while (s + WAKE_STEPS <= steps) {
                    val score = scoreProjectedInBuf(trProj, (baseStep + s) * PROJ_DIM)
                    realHeap.offer(packHandle(KIND_NEG_PACK, ci, s), score)
                    s += 2
                }
            }

            val locProj = allLocalProj
            for (ci in pool.localClips.indices) {
                val clip = pool.localClips[ci]
                val steps = clip.size / WAKE_CHANNELS
                val baseStep = localProjOffsets[ci]
                for (s in 0 until steps) {
                    projectOneLocalFrame(clip, s * WAKE_CHANNELS, locProj, (baseStep + s) * PROJ_DIM)
                }
                for (s in 0..steps - WAKE_STEPS) {
                    val score = scoreProjectedInBuf(locProj, (baseStep + s) * PROJ_DIM)
                    realHeap.offer(packHandle(KIND_LOCAL, ci, s), score)
                }
            }

            val coreP = coreProjBuf
            for (ci in pool.corePos.indices) {
                val p = pool.corePos[ci]
                val dstBase = ci * PROJ_INPUTS
                for (s in 0 until WAKE_STEPS) {
                    projectOneLocalFrame(p, s * WAKE_CHANNELS, coreP, dstBase + s * PROJ_DIM)
                }
            }

            val sTmp = synthProjTmp
            for (si in pool.synthSpecs.indices) {
                if ((si and 63) == 0) coroutineContext.ensureActive()
                val spec = pool.synthSpecs[si]
                val nh = spec.negHandle
                val negBuf: FloatArray
                val negOff: Int
                if (spec.op >= 5) {
                    if (handleKind(nh) == KIND_NEG_PACK) {
                        negBuf = trProj
                        negOff = (trainProjOffsets[handleClip(nh)] + handleStep(nh)) * PROJ_DIM
                    } else {
                        negBuf = locProj
                        negOff = (localProjOffsets[handleClip(nh)] + handleStep(nh)) * PROJ_DIM
                    }
                } else {
                    negBuf = coreP
                    negOff = 0
                }
                assembleSynthProjected(spec, coreP, negBuf, negOff, sTmp)
                val score = scoreProjectedInBuf(sTmp, 0)
                synthHeap.offer(packHandle(KIND_SYNTH, si), score)
            }

            val merged = IntArray(realHeap.size + synthHeap.size)
            realHeap.handles.copyInto(merged, 0, 0, realHeap.size)
            synthHeap.handles.copyInto(merged, realHeap.size, 0, synthHeap.size)
            return merged
        }

        suspend fun fitStage(
            posCount: Int,
            bySpeaker: List<List<FloatArray>>,
            alignedSpeechEnd: Int,
            bgFrame: FloatArray,
            negHandles: IntArray,
            negPool: NegativePool,
            lr: Float,
            epochs: Int,
            onEpochDone: () -> Unit = {},
        ) {
            val total = posCount + negHandles.size
            if (total == 0) return
            val order = IntArray(total) { it }
            repeat(epochs) {
                coroutineContext.ensureActive()
                trainEpochNonSuspend(
                    order = order,
                    posCount = posCount,
                    bySpeaker = bySpeaker,
                    alignedSpeechEnd = alignedSpeechEnd,
                    bgFrame = bgFrame,
                    negHandles = negHandles,
                    negPool = negPool,
                    lr = lr,
                )
                onEpochDone()
            }
        }

        private fun updateAdamWArray(
            p: FloatArray,
            g: FloatArray,
            m: FloatArray,
            v: FloatArray,
            lr: Float,
            invBc1: Float,
            invBc2: Float,
            decay: Float,
            fromIndex: Int = 0,
        ) {
            for (i in fromIndex until p.size) {
                val gi = g[i]
                val mi = 0.9f * m[i] + 0.1f * gi
                val vi = 0.999f * v[i] + 0.001f * gi * gi
                m[i] = mi
                v[i] = vi
                p[i] -= lr * ((mi * invBc1) / (sqrt(vi * invBc2) + 1e-8f) + decay * p[i])
            }
        }

        private fun stepAdamW(lr: Float) {
            stepCount++
            val invBc1 = 1f / (1f - 0.9f.pow(stepCount))
            val invBc2 = 1f / (1f - 0.999f.pow(stepCount))
            updateAdamWArray(pw, gPw, mPw, vPw, lr, invBc1, invBc2, WEIGHT_DECAY)
            updateAdamWArray(pb, gPb, mPb, vPb, lr, invBc1, invBc2, 0f)
            updateAdamWArray(w1, gW1, mW1, vW1, lr, invBc1, invBc2, WEIGHT_DECAY)
            updateAdamWArray(b1, gB1, mB1, vB1, lr, invBc1, invBc2, 0f)
            updateAdamWArray(w2, gW2, mW2, vW2, lr, invBc1, invBc2, WEIGHT_DECAY)

            mB2 = 0.9f * mB2 + 0.1f * gB2
            vB2 = 0.999f * vB2 + 0.001f * gB2 * gB2
            b2 -= lr * ((mB2 * invBc1) / (sqrt(vB2 * invBc2) + 1e-8f))
        }
    }

    private fun buildStageNegatives(
        hardHandles: IntArray?,
        pool: NegativePool,
        genSampleCount: Int,
        includeAllSynth: Boolean,
        rng: MulberryRng,
    ): IntArray {
        val randCount = if (hardHandles != null) min(380, pool.totalSize) else min(genSampleCount, pool.genHandles.size)
        val synthCount = if (includeAllSynth) pool.synthSpecs.size else 0
        val total = (hardHandles?.size ?: 0) + randCount + pool.hhHandles.size +
            pool.talkHandles.size * 2 + pool.simHandles.size * 2 + synthCount
        val out = IntArray(total)
        var pos = 0
        if (hardHandles != null) {
            hardHandles.copyInto(out, pos)
            pos += hardHandles.size
            val gLen = pool.genHandles.size
            val hLen = pool.hhHandles.size
            val tLen = pool.talkHandles.size
            val sLen = pool.simHandles.size
            val allLen = pool.totalSize
            repeat(randCount) {
                val r = rng.nextInt(allLen)
                out[pos++] = when {
                    r < gLen -> pool.genHandles[r]
                    r - gLen < hLen -> pool.hhHandles[r - gLen]
                    r - gLen - hLen < tLen -> pool.talkHandles[r - gLen - hLen]
                    r - gLen - hLen - tLen < sLen -> pool.simHandles[r - gLen - hLen - tLen]
                    else -> packHandle(KIND_SYNTH, r - gLen - hLen - tLen - sLen)
                }
            }
        } else if (pool.genHandles.isNotEmpty()) {
            repeat(randCount) { out[pos++] = pool.genHandles[rng.nextInt(pool.genHandles.size)] }
        }
        pool.hhHandles.copyInto(out, pos)
        pos += pool.hhHandles.size
        repeat(2) {
            pool.talkHandles.copyInto(out, pos)
            pos += pool.talkHandles.size
        }
        repeat(2) {
            pool.simHandles.copyInto(out, pos)
            pos += pool.simHandles.size
        }
        if (includeAllSynth) {
            for (i in pool.synthSpecs.indices) out[pos++] = packHandle(KIND_SYNTH, i)
        }
        return if (pos == out.size) out else out.copyOf(pos)
    }

    private class PreparedHeadInputs(
        val aligned: AlignedData,
        val bgFrame: FloatArray,
        val normHousehold: List<FloatArray>,
        val normTalks: List<FloatArray>,
        val normSimilar: List<FloatArray>,
        val spCounts: IntArray,
        val flatSpWins: FloatArray,
        val flatCore: FloatArray,
        val flatLocal: FloatArray,
        val localOffsets: IntArray,
        val localSteps: IntArray,
        val normBias: FloatArray,
        val normScale: FloatArray,
    )

    private fun prepareHeadInputs(
        speakerTrainClips: List<List<FloatArray>>,
        householdClips: List<FloatArray>,
        talkClips: List<FloatArray>,
        similarClips: List<FloatArray>,
        negPack: NegativePack,
        norm: NormStats,
    ): PreparedHeadInputs {
        val mean = norm.mean
        val scale = norm.scale
        val normHousehold = householdClips.map { normalizeClip(it, mean, scale) }
        val normTalks = talkClips.map { normalizeClip(it, mean, scale) }
        val normSimilar = similarClips.map { normalizeClip(it, mean, scale) }

        val bgFrame = FloatArray(WAKE_CHANNELS)
        var bgCount = 0
        for (h in normHousehold) {
            val steps = h.size / WAKE_CHANNELS
            for (s in 0 until steps) {
                val base = s * WAKE_CHANNELS
                for (c in 0 until WAKE_CHANNELS) bgFrame[c] += h[base + c]
                bgCount++
            }
        }
        if (bgCount > 0) {
            for (c in 0 until WAKE_CHANNELS) bgFrame[c] /= bgCount
        }

        val speakerNorms = speakerTrainClips.map { list -> list.map { normalizeClip(it, mean, scale) } }
        val aligned = alignSpeakers(speakerNorms, bgFrame)

        val spCounts = IntArray(aligned.bySpeaker.size) { aligned.bySpeaker[it].size }
        val totalSpWins = spCounts.sum()
        val flatSpWins = FloatArray(totalSpWins * WAKE_INPUTS)
        var spOff = 0
        for (wins in aligned.bySpeaker) {
            for (w in wins) {
                w.copyInto(flatSpWins, spOff)
                spOff += WAKE_INPUTS
            }
        }
        val flatCore = FloatArray(aligned.core.size * WAKE_INPUTS)
        for (i in aligned.core.indices) aligned.core[i].copyInto(flatCore, i * WAKE_INPUTS)

        val allLocal = ArrayList<FloatArray>(normHousehold.size + normTalks.size + normSimilar.size).apply {
            addAll(normHousehold)
            addAll(normTalks)
            addAll(normSimilar)
        }
        val localOffsets = IntArray(allLocal.size)
        val localSteps = IntArray(allLocal.size)
        var totalLocalFloats = 0
        for (i in allLocal.indices) {
            localOffsets[i] = totalLocalFloats
            localSteps[i] = allLocal[i].size / WAKE_CHANNELS
            totalLocalFloats += allLocal[i].size
        }
        val flatLocal = FloatArray(totalLocalFloats)
        for (i in allLocal.indices) allLocal[i].copyInto(flatLocal, localOffsets[i])

        val (normBias, normScale) = negPack.buildNormAffine(mean, scale)
        return PreparedHeadInputs(
            aligned = aligned,
            bgFrame = bgFrame,
            normHousehold = normHousehold,
            normTalks = normTalks,
            normSimilar = normSimilar,
            spCounts = spCounts,
            flatSpWins = flatSpWins,
            flatCore = flatCore,
            flatLocal = flatLocal,
            localOffsets = localOffsets,
            localSteps = localSteps,
            normBias = normBias,
            normScale = normScale,
        )
    }

    private suspend fun runPreparedNativeHead(
        seed: Int,
        negPack: NegativePack,
        prep: PreparedHeadInputs,
        stage1Epochs: Int,
        stage2Epochs: Int,
        stage3Epochs: Int,
        initWeights: FloatArray?,
        onEpochDone: () -> Unit,
    ): Pair<FloatArray, BottleneckHead> {
        val posTarget = (prep.spCounts.size * 240).coerceIn(480, 780)
        val outWeights = FloatArray(NativeWakeTrainer.TOTAL_WEIGHTS)
        val cancelFlag = IntArray(1)
        val parentCtx = coroutineContext
        val cb = NativeEpochCallback {
            try {
                parentCtx.ensureActive()
                onEpochDone()
            } catch (_: Throwable) {
                cancelFlag[0] = 1
            }
        }
        val rc = NativeWakeTrainer.nativeTrainHead(
            seed = seed,
            negPackBytes = negPack.rawBytes,
            trainClipStarts = negPack.trainClipStarts,
            trainClipSteps = negPack.trainClipStepsArray,
            normBias = prep.normBias,
            normScale = prep.normScale,
            speakerWindows = prep.flatSpWins,
            speakerWinCounts = prep.spCounts,
            corePos = prep.flatCore,
            coreCount = prep.aligned.core.size,
            alignedSpeechEnd = prep.aligned.alignedSpeechEnd,
            bgFrame = prep.bgFrame,
            localClips = prep.flatLocal,
            localClipOffsets = prep.localOffsets,
            localClipSteps = prep.localSteps,
            hhClipCount = prep.normHousehold.size,
            talkClipCount = prep.normTalks.size,
            simClipCount = prep.normSimilar.size,
            posTarget = posTarget,
            stage1Epochs = stage1Epochs,
            stage2Epochs = stage2Epochs,
            stage3Epochs = stage3Epochs,
            initWeights = initWeights,
            outWeights = outWeights,
            cancelFlag = cancelFlag,
            progressCallback = cb,
        )
        parentCtx.ensureActive()
        check(rc == 0) { "Native wake trainer failed with status=$rc" }
        return outWeights to NativeWakeTrainer.unpackHead(outWeights)
    }

    private suspend fun trainKotlinFallbackHead(
        seed: Int,
        negPack: NegativePack,
        prep: PreparedHeadInputs,
        onEpochDone: () -> Unit,
    ): BottleneckHead {
        val rng = MulberryRng(seed)
        val negPool = buildNegativePool(
            negPack = negPack,
            normBias = prep.normBias,
            normScale = prep.normScale,
            normHousehold = prep.normHousehold,
            normTalks = prep.normTalks,
            normSimilar = prep.normSimilar,
            corePos = prep.aligned.core,
            alignedSpeechEnd = prep.aligned.alignedSpeechEnd,
            rng = rng,
        )

        val trainer = HeadTrainer(seed xor 0x5A5A5A)
        val posTarget = (prep.spCounts.size * 200).coerceIn(420, 660)

        val s1Neg = buildStageNegatives(
            hardHandles = null,
            pool = negPool,
            genSampleCount = 660,
            includeAllSynth = true,
            rng = rng,
        )
        trainer.fitStage(
            posCount = posTarget,
            bySpeaker = prep.aligned.bySpeaker,
            alignedSpeechEnd = prep.aligned.alignedSpeechEnd,
            bgFrame = prep.bgFrame,
            negHandles = s1Neg,
            negPool = negPool,
            lr = 0.0024f,
            epochs = 10,
            onEpochDone = onEpochDone,
        )

        val stages = arrayOf(0.0010f to 8, 0.00045f to 6)
        for ((lr, epochs) in stages) {
            coroutineContext.ensureActive()
            val hard = trainer.mineTopHardNegatives(negPool, prep.normBias, prep.normScale, realQuota = 400, synthQuota = 160)
            val negBatch = buildStageNegatives(
                hardHandles = hard,
                pool = negPool,
                genSampleCount = 0,
                includeAllSynth = false,
                rng = rng,
            )
            trainer.fitStage(
                posCount = posTarget + 40,
                bySpeaker = prep.aligned.bySpeaker,
                alignedSpeechEnd = prep.aligned.alignedSpeechEnd,
                bgFrame = prep.bgFrame,
                negHandles = negBatch,
                negPool = negPool,
                lr = lr,
                epochs = epochs,
                onEpochDone = onEpochDone,
            )
        }
        return trainer.toHead()
    }

    private fun padPositiveClip(clip: FloatArray, padClip: FloatArray, padSteps: Int = 5): FloatArray {
        val clipSteps = clip.size / WAKE_CHANNELS
        val padLen = (padClip.size / WAKE_CHANNELS).coerceAtLeast(1)
        val out = FloatArray((clipSteps + padSteps * 2) * WAKE_CHANNELS)
        for (s in 0 until padSteps) {
            val a = (s % padLen) * WAKE_CHANNELS
            val b = ((s + 10) % padLen) * WAKE_CHANNELS
            padClip.copyInto(out, s * WAKE_CHANNELS, a, a + WAKE_CHANNELS)
            padClip.copyInto(out, (padSteps + clipSteps + s) * WAKE_CHANNELS, b, b + WAKE_CHANNELS)
        }
        clip.copyInto(out, padSteps * WAKE_CHANNELS)
        return out
    }

    private fun scoreClipPairwise(
        clip: FloatArray,
        mean: FloatArray,
        scale: FloatArray,
        heads: List<BottleneckHead>,
        suffixGate: SuffixPrototypeGate? = null,
    ): Float {
        val steps = clip.size / WAKE_CHANNELS
        if (steps < WAKE_STEPS) return 0f
        val norm = normalizeClip(clip, mean, scale)
        val projBufs = Array(heads.size) { FloatArray(steps * PROJ_DIM) }
        val scratch = FloatArray(HIDDEN_DIM)
        for (h in heads.indices) {
            val head = heads[h]
            val buf = projBufs[h]
            for (s in 0 until steps) {
                head.projectNormalizedFrame(norm, s * WAKE_CHANNELS, buf, s * PROJ_DIM)
            }
        }
        val numWins = steps - WAKE_STEPS + 1
        var prev = 0f
        var best = 0f
        for (w in 0 until numWins) {
            val pOff = w * PROJ_DIM
            var sum = 0f
            var maxScore = -1f
            for (h in heads.indices) {
                val s = heads[h].scoreProjectedAt(projBufs[h], pOff, scratch)
                sum += s
                if (s > maxScore) maxScore = s
            }
            val mlpRaw = CustomWakeModel.aggregateScores(sum, maxScore, heads.size)
            val raw = if (suffixGate != null && mlpRaw > 0.02f) {
                mlpRaw * suffixGate.multiplierForNormalized(norm, w)
            } else {
                mlpRaw
            }
            if (numWins == 1) return raw
            if (w > 0) best = max(best, min(prev, raw))
            prev = raw
        }
        return best
    }

    private fun scoreValPackEnsemblePairwise(
        negPack: NegativePack,
        valIdx: Int,
        lut: FloatArray,
        heads: List<BottleneckHead>,
        projBufs: Array<FloatArray>,
    ): Float {
        var steps = 0
        for (h in heads.indices) {
            steps = negPack.projectValClipFrames(valIdx, lut, heads[h].pw, heads[h].pb, projBufs[h])
        }
        if (steps < WAKE_STEPS) return 0f
        val scratch = FloatArray(HIDDEN_DIM)
        val numWins = steps - WAKE_STEPS + 1
        var prev = 0f
        var best = 0f
        for (w in 0 until numWins) {
            val pOff = w * PROJ_DIM
            var sum = 0f
            var maxScore = -1f
            for (h in heads.indices) {
                val s = heads[h].scoreProjectedAt(projBufs[h], pOff, scratch)
                sum += s
                if (s > maxScore) maxScore = s
            }
            val raw = CustomWakeModel.aggregateScores(sum, maxScore, heads.size)
            if (numWins == 1) return raw
            if (w > 0) best = max(best, min(prev, raw))
            prev = raw
        }
        return best
    }

    private const val NATIVE_CV_STAGE1_EPOCHS = 16
    private const val NATIVE_CV_STAGE2_EPOCHS = 14
    private const val NATIVE_CV_STAGE3_EPOCHS = 10
    private const val NATIVE_WARM_FINETUNE_EPOCHS = 10

    suspend fun trainProfile(
        profile: WakeProfile,
        householdSounds: List<String>,
        negativePackBytes: ByteArray,
        newName: String = profile.name,
        newAliases: Map<Int, String> = emptyMap(),
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        onProgress: (Int) -> Unit = {},
    ): TrainedCandidate = trainProfileWithPack(
        profile = profile,
        householdSounds = householdSounds,
        negPack = NegativePack.parse(negativePackBytes),
        newName = newName,
        newAliases = newAliases,
        dispatcher = dispatcher,
        onProgress = onProgress,
    )

    internal suspend fun trainProfileWithPack(
        profile: WakeProfile,
        householdSounds: List<String>,
        negPack: NegativePack,
        newName: String = profile.name,
        newAliases: Map<Int, String> = emptyMap(),
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        onProgress: (Int) -> Unit = {},
    ): TrainedCandidate = coroutineScope {
        require(householdSounds.size >= MIN_HOUSEHOLD_SOUNDS) { "At least $MIN_HOUSEHOLD_SOUNDS household sounds required" }
        require(profile.speakers.isNotEmpty() && profile.speakers.all { it.clips.size >= MIN_SPEAKER_CLIPS }) {
            "Each speaker needs at least $MIN_SPEAKER_CLIPS clips"
        }

        val startMs = System.nanoTime() / 1_000_000L
        onProgress(2)
        val decodedHousehold = householdSounds.map { it.unpackClipFrames() }
        val decodedSimilar = profile.similarPhrases.map { it.unpackClipFrames() }

        data class DecodedSpeaker(
            val number: Int,
            val primaries: List<FloatArray>,
            val variants: List<List<FloatArray>>,
            val talks: List<FloatArray>,
        )

        val decodedSpeakers = profile.speakers.map { sp ->
            val primaries = sp.clips.map { it.unpackClipFrames() }
            val variants = List(sp.clips.size) { idx -> sp.variantsFor(idx).map { it.unpackClipFrames() } }
            val talks = sp.talkClips.map { it.unpackClipFrames() }
            DecodedSpeaker(sp.number, primaries, variants, talks)
        }

        val useNative = NativeWakeTrainer.isAvailable
        val cvFolds = if (useNative) 4 else 3
        val totalEpochs = if (useNative) {
            cvFolds * (NATIVE_CV_STAGE1_EPOCHS + NATIVE_CV_STAGE2_EPOCHS + NATIVE_CV_STAGE3_EPOCHS + NATIVE_WARM_FINETUNE_EPOCHS)
        } else {
            (cvFolds + ENSEMBLE_SEEDS) * (10 + 8 + 6)
        }
        val completedEpochs = AtomicInteger(0)
        var lastReported = 2
        val reportLock = Any()
        fun tickEpoch() {
            val done = completedEpochs.incrementAndGet()
            val pct = (4 + (done * 91) / totalEpochs.coerceAtLeast(1)).coerceIn(4, 95)
            synchronized(reportLock) {
                if (pct > lastReported) {
                    lastReported = pct
                    onProgress(pct)
                }
            }
        }

        val workerLimit = Semaphore(min(4, Runtime.getRuntime().availableProcessors().coerceAtLeast(1)))
        onProgress(4)

        val fullSpeakerClips = decodedSpeakers.map { sp ->
            val all = ArrayList<FloatArray>(sp.primaries.size * 4)
            for (i in sp.primaries.indices) {
                all.add(sp.primaries[i])
                all.addAll(sp.variants[i])
            }
            all
        }
        val fullTalks = decodedSpeakers.flatMap { it.talks }
        val fullExtraNorm = ArrayList<FloatArray>(decodedHousehold.size + fullTalks.size + decodedSimilar.size + 48)
        fullExtraNorm.addAll(decodedHousehold)
        fullExtraNorm.addAll(fullTalks)
        fullExtraNorm.addAll(decodedSimilar)
        for (tr in fullSpeakerClips) fullExtraNorm.addAll(tr)
        val fullNorm = computeNormWithPack(negPack, fullExtraNorm)
        val sharedFullPrep = prepareHeadInputs(
            fullSpeakerClips,
            decodedHousehold,
            fullTalks,
            decodedSimilar,
            negPack,
            fullNorm,
        )

        data class FoldEval(
            val speakerScores: Map<Int, List<Float>>,
            val householdScore: Float?,
            val talkScores: List<Float>,
            val warmEnsembleHead: BottleneckHead?,
        )

        val ensembleSeeds = intArrayOf(4201, 7331, 9973, 13337)

        val foldDeferreds = (0 until cvFolds).map { fold ->
            async(dispatcher) {
                workerLimit.withPermit {
                    val trainSpeakerClips = ArrayList<List<FloatArray>>(decodedSpeakers.size)
                    val valSpeakerClips = LinkedHashMap<Int, List<FloatArray>>()
                    val trainTalks = ArrayList<FloatArray>()
                    val valTalks = ArrayList<FloatArray>()

                    for (sp in decodedSpeakers) {
                        val tr = ArrayList<FloatArray>()
                        val vl = ArrayList<FloatArray>()
                        for (idx in sp.primaries.indices) {
                            if (idx % cvFolds == fold) {
                                vl.add(sp.primaries[idx])
                            } else {
                                tr.add(sp.primaries[idx])
                                tr.addAll(sp.variants[idx])
                            }
                        }
                        trainSpeakerClips.add(tr)
                        valSpeakerClips[sp.number] = vl

                        if (sp.talks.size >= 2) {
                            for (tIdx in sp.talks.indices) {
                                if (tIdx % cvFolds == fold) valTalks.add(sp.talks[tIdx])
                                else trainTalks.add(sp.talks[tIdx])
                            }
                        } else {
                            trainTalks.addAll(sp.talks)
                        }
                    }

                    val heldHouseholdIdx = if (fold < decodedHousehold.size) fold else -1
                    val trainHousehold = decodedHousehold.filterIndexed { idx, _ -> idx != heldHouseholdIdx }
                    val valHousehold = decodedHousehold.getOrNull(heldHouseholdIdx)

                    val extraNorm = ArrayList<FloatArray>(trainHousehold.size + trainTalks.size + decodedSimilar.size + 48)
                    extraNorm.addAll(trainHousehold)
                    extraNorm.addAll(trainTalks)
                    extraNorm.addAll(decodedSimilar)
                    for (tr in trainSpeakerClips) extraNorm.addAll(tr)
                    val foldNorm = computeNormWithPack(negPack, extraNorm)
                    val foldPrep = prepareHeadInputs(
                        trainSpeakerClips,
                        trainHousehold,
                        trainTalks,
                        decodedSimilar,
                        negPack,
                        foldNorm,
                    )

                    val cvWeights: FloatArray?
                    val cvHead: BottleneckHead
                    if (useNative) {
                        val (rawW, h) = runPreparedNativeHead(
                            seed = 1000 + fold * 97,
                            negPack = negPack,
                            prep = foldPrep,
                            stage1Epochs = NATIVE_CV_STAGE1_EPOCHS,
                            stage2Epochs = NATIVE_CV_STAGE2_EPOCHS,
                            stage3Epochs = NATIVE_CV_STAGE3_EPOCHS,
                            initWeights = null,
                            onEpochDone = ::tickEpoch,
                        )
                        cvWeights = rawW
                        cvHead = h
                    } else {
                        cvWeights = null
                        cvHead = trainKotlinFallbackHead(
                            seed = 1000 + fold * 97,
                            negPack = negPack,
                            prep = foldPrep,
                            onEpochDone = ::tickEpoch,
                        )
                    }

                    val padBg = trainHousehold.first()
                    val foldGate = buildSuffixPrototypeGate(foldPrep.aligned, foldPrep.bgFrame)
                    val singleList = listOf(cvHead)
                    val spScores = valSpeakerClips.mapValues { (_, clips) ->
                        clips.map { c ->
                            scoreClipPairwise(padPositiveClip(c, padBg, 5), foldNorm.mean, foldNorm.scale, singleList, foldGate)
                        }
                    }
                    val hhScore = valHousehold?.let {
                        scoreClipPairwise(it, foldNorm.mean, foldNorm.scale, singleList, foldGate)
                    }
                    val tkScores = valTalks.map {
                        scoreClipPairwise(it, foldNorm.mean, foldNorm.scale, singleList, foldGate)
                    }

                    // Warm-start fine-tune each fold's CV head onto 100% pre-aligned data in a single wave
                    val warmHead = if (useNative && cvWeights != null) {
                        runPreparedNativeHead(
                            seed = ensembleSeeds[fold % ensembleSeeds.size],
                            negPack = negPack,
                            prep = sharedFullPrep,
                            stage1Epochs = 0,
                            stage2Epochs = 0,
                            stage3Epochs = NATIVE_WARM_FINETUNE_EPOCHS,
                            initWeights = cvWeights,
                            onEpochDone = ::tickEpoch,
                        ).second
                    } else {
                        null
                    }

                    FoldEval(spScores, hhScore, tkScores, warmHead)
                }
            }
        }

        val fallbackEnsembleDeferreds = if (useNative) {
            emptyList()
        } else {
            (0 until ENSEMBLE_SEEDS).map { idx ->
                async(dispatcher) {
                    workerLimit.withPermit {
                        trainKotlinFallbackHead(
                            seed = ensembleSeeds[idx],
                            negPack = negPack,
                            prep = sharedFullPrep,
                            onEpochDone = ::tickEpoch,
                        )
                    }
                }
            }
        }

        val foldResults = foldDeferreds.awaitAll()
        val ensembleHeads = if (useNative) {
            foldResults.map { checkNotNull(it.warmEnsembleHead) }
        } else {
            fallbackEnsembleDeferreds.awaitAll()
        }

        // Align single-head OOF positive scores with 4-head upper-trimmed-mean runtime expectation (-0.343 * std)
        var posUpperTrimShrink = 0f
        if (ensembleHeads.size >= 3) {
            val padBg = decodedHousehold.first()
            var stdSum = 0.0
            var stdCount = 0
            for (sp in decodedSpeakers) {
                val sampleClip = padPositiveClip(sp.primaries.first(), padBg, 5)
                val perHead = ensembleHeads.map { h ->
                    scoreClipPairwise(sampleClip, fullNorm.mean, fullNorm.scale, listOf(h))
                }
                val mean = perHead.average()
                val variance = perHead.sumOf { (it - mean) * (it - mean) } / perHead.size
                stdSum += sqrt(variance)
                stdCount++
            }
            if (stdCount > 0) {
                posUpperTrimShrink = ((stdSum / stdCount) * 0.343).toFloat().coerceIn(0f, 0.045f)
            }
        }

        val allOutHits = ArrayList<Float>()
        val speakerMedians = LinkedHashMap<Int, Float>()
        for (sp in decodedSpeakers) {
            val scores = foldResults.flatMap { it.speakerScores[sp.number].orEmpty() }
                .map { (it - posUpperTrimShrink).coerceAtLeast(0f) }
                .sorted()
            allOutHits.addAll(scores)
            val mid = if (scores.isEmpty()) 0f else if (scores.size % 2 == 1) {
                scores[scores.size / 2]
            } else {
                (scores[scores.size / 2 - 1] + scores[scores.size / 2]) * 0.5f
            }
            speakerMedians[sp.number] = mid
        }
        allOutHits.sort()
        fun upperTrimmedCvBound(scores: List<Float>): Float? {
            if (scores.isEmpty()) return null
            if (scores.size < 3 || ensembleHeads.size < 3) return scores.maxOrNull()
            val desc = scores.sortedDescending()
            return (desc[0] + 2f * desc[1]) / 3f
        }
        val householdMax = upperTrimmedCvBound(foldResults.mapNotNull { it.householdScore }) ?: 0f
        val allTalkScores = foldResults.flatMap { it.talkScores }
        val talkMax = upperTrimmedCvBound(allTalkScores)

        val genericScores = FloatArray(negPack.valClipCount)
        if (useNative) {
            val packed = NativeWakeTrainer.packHeads(ensembleHeads)
            val rc = NativeWakeTrainer.nativeScoreValPackEnsemble(
                negPackBytes = negPack.rawBytes,
                valClipStarts = negPack.valClipStarts,
                valClipSteps = negPack.valClipStepsArray,
                normBias = sharedFullPrep.normBias,
                normScale = sharedFullPrep.normScale,
                packedHeads = packed,
                headCount = ensembleHeads.size,
                outScores = genericScores,
            )
            check(rc == 0) { "nativeScoreValPackEnsemble failed: $rc" }
        } else {
            val fullLut = negPack.buildNormLut(fullNorm.mean, fullNorm.scale)
            val valProjBufs = Array(ensembleHeads.size) { FloatArray(negPack.maxClipSteps * PROJ_DIM) }
            for (vi in 0 until negPack.valClipCount) {
                genericScores[vi] = scoreValPackEnsemblePairwise(negPack, vi, fullLut, ensembleHeads, valProjBufs)
            }
        }
        genericScores.sort()
        val genericMax = if (genericScores.isNotEmpty()) genericScores.last() else 0f
        val genericP95 = if (genericScores.size >= 3) {
            val p95Idx = ((genericScores.size - 1) * 0.95f).roundToInt().coerceIn(0, genericScores.lastIndex)
            genericScores[p95Idx]
        } else {
            genericMax
        }

        val fullSuffixGate = buildSuffixPrototypeGate(sharedFullPrep.aligned, sharedFullPrep.bgFrame)

        val similarMax = if (decodedSimilar.isNotEmpty()) {
            decodedSimilar.maxOf { scoreClipPairwise(it, fullNorm.mean, fullNorm.scale, ensembleHeads, fullSuffixGate) }
        } else {
            null
        }

        val q20Idx = ((allOutHits.size - 1) * 0.20f).coerceAtLeast(0f)
        val qLo = allOutHits[floor(q20Idx).toInt()]
        val qHi = allOutHits[ceil(q20Idx).toInt()]
        val q20 = qLo + (qHi - qLo) * (q20Idx - floor(q20Idx))
        val minSpeakerHit = speakerMedians.values.minOrNull() ?: 0f

        val familyCutoff = min(
            (q20 * 100f).roundToInt() - 6,
            (minSpeakerHit * 100f).roundToInt() - 6,
        )
        val negFloor = maxOf(
            ceil(householdMax * 100f).toInt() + 5,
            ceil((talkMax ?: 0f) * 100f).toInt() + 5,
            ceil((similarMax ?: 0f) * 100f).toInt() + 5,
            ceil(genericP95 * 100f).toInt() + 8,
        )
        val target = if (familyCutoff >= negFloor) min(familyCutoff, 75) else negFloor
        val threshold = target.coerceIn(max(50, negFloor.coerceAtMost(93)), 95)

        val warning = when {
            minSpeakerHit < 0.55f || q20 < 0.45f -> QualityWarning.LOW_SPEAKER_HIT
            negFloor > familyCutoff + 5 || genericMax > 0.88f || (talkMax ?: 0f) > 0.82f ->
                QualityWarning.HIGH_FALSE_TRIGGER_RISK
            else -> null
        }

        val elapsedMs = System.nanoTime() / 1_000_000L - startMs
        val rt = Runtime.getRuntime()
        val usedMb = (rt.totalMemory() - rt.freeMemory()) / (1024 * 1024)
        try {
            Log.i(
                TAG,
                "Trained model=${profile.number} engine=${if (useNative) "native-neon" else "kotlin"} " +
                    "in ${elapsedMs}ms (heap=${usedMb}MB, threshold=$threshold, " +
                    "minHit=${"%.3f".format(minSpeakerHit)}, hhMax=${"%.3f".format(householdMax)}, " +
                    "genMax=${"%.3f".format(genericMax)})",
            )
        } catch (_: Throwable) {
        }

        val finalModel = CustomWakeModel(
            threshold = threshold,
            center = fullNorm.mean,
            scale = fullNorm.scale,
            heads = ensembleHeads,
            suffixGate = fullSuffixGate,
            trainerVersion = CustomWakeModel.CURRENT_TRAINER_VERSION,
        )
        val evaluation = TrainingEvaluation(
            speakerHits = speakerMedians,
            minSpeakerHit = minSpeakerHit,
            householdMax = householdMax,
            talkMax = talkMax,
            similarMax = similarMax,
            genericMax = genericMax,
            recommendedThreshold = threshold,
            qualityWarning = warning,
        )
        onProgress(100)
        TrainedCandidate(
            modelNumber = profile.number,
            name = newName.checkedWakeLabel().ifBlank { profile.name },
            model = finalModel,
            evaluation = evaluation,
            aliases = newAliases.mapValues { (_, v) -> v.checkedWakeLabel() },
        )
    }
}
