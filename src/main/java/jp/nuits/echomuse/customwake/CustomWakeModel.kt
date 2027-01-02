package jp.nuits.echomuse.customwake

import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.sqrt

internal const val WAKE_CHANNELS = 96
internal const val WAKE_STEPS = 16
internal const val WAKE_INPUTS = WAKE_STEPS * WAKE_CHANNELS
internal const val WAKE_EXTRACTOR = "oww-0.5.1-24k-v1"
internal const val MODEL_VERSION_SINGLE = 2
internal const val MODEL_VERSION_ENSEMBLE = 3

internal const val PROJ_DIM = 16
internal const val PROJ_INPUTS = WAKE_STEPS * PROJ_DIM
internal const val HIDDEN_DIM = 32

internal fun FloatArray.packedBase64(): String {
    val bytes = ByteBuffer.allocate(size * 4).order(ByteOrder.LITTLE_ENDIAN)
    bytes.asFloatBuffer().put(this)
    return Base64.getEncoder().encodeToString(bytes.array())
}

internal fun String.unpackFloats(expectedCount: Int? = null): FloatArray {
    val bytes = Base64.getDecoder().decode(this)
    require(bytes.size % 4 == 0 && (expectedCount == null || bytes.size == expectedCount * 4))
    val count = bytes.size / 4
    val result = FloatArray(count)
    ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(result)
    require(result.all { it.isFinite() && it in -10000f..10000f })
    return result
}

internal fun String.unpackClipFrames(): FloatArray {
    val values = unpackFloats()
    require(values.size >= WAKE_INPUTS && values.size % WAKE_CHANNELS == 0)
    return values
}

/** Validates and trims a wake-word or speaker display label (up to 40 non-control characters). */
fun String.checkedWakeLabel(): String = trim().also { label ->
    require(
        label.length <= 40 &&
            label.none { it.isISOControl() || it in '\u202a'..'\u202e' || it in '\u2066'..'\u2069' },
    )
}

internal class BottleneckHead(
    val pw: FloatArray,
    val pb: FloatArray,
    val w1: FloatArray,
    val b1: FloatArray,
    val w2: FloatArray,
    val b2: Float,
) {
    init {
        require(
            pw.size == WAKE_CHANNELS * PROJ_DIM &&
                pb.size == PROJ_DIM &&
                w1.size == PROJ_INPUTS * HIDDEN_DIM &&
                b1.size == HIDDEN_DIM &&
                w2.size == HIDDEN_DIM &&
                b2.isFinite(),
        )
    }

    /** Projects one normalized 96-dim feature frame into [PROJ_DIM] channels with ReLU. */
    fun projectNormalizedFrame(normFrame: FloatArray, frameOffset: Int, dest: FloatArray, destOffset: Int) {
        val pw = this.pw
        val pb = this.pb
        var p0 = pb[0]; var p1 = pb[1]; var p2 = pb[2]; var p3 = pb[3]
        var p4 = pb[4]; var p5 = pb[5]; var p6 = pb[6]; var p7 = pb[7]
        var p8 = pb[8]; var p9 = pb[9]; var p10 = pb[10]; var p11 = pb[11]
        var p12 = pb[12]; var p13 = pb[13]; var p14 = pb[14]; var p15 = pb[15]
        var base = 0
        for (c in 0 until WAKE_CHANNELS) {
            val x = normFrame[frameOffset + c]
            p0 += x * pw[base]; p1 += x * pw[base + 1]; p2 += x * pw[base + 2]; p3 += x * pw[base + 3]
            p4 += x * pw[base + 4]; p5 += x * pw[base + 5]; p6 += x * pw[base + 6]; p7 += x * pw[base + 7]
            p8 += x * pw[base + 8]; p9 += x * pw[base + 9]; p10 += x * pw[base + 10]; p11 += x * pw[base + 11]
            p12 += x * pw[base + 12]; p13 += x * pw[base + 13]; p14 += x * pw[base + 14]; p15 += x * pw[base + 15]
            base += PROJ_DIM
        }
        dest[destOffset] = if (p0 > 0f) p0 else 0f
        dest[destOffset + 1] = if (p1 > 0f) p1 else 0f
        dest[destOffset + 2] = if (p2 > 0f) p2 else 0f
        dest[destOffset + 3] = if (p3 > 0f) p3 else 0f
        dest[destOffset + 4] = if (p4 > 0f) p4 else 0f
        dest[destOffset + 5] = if (p5 > 0f) p5 else 0f
        dest[destOffset + 6] = if (p6 > 0f) p6 else 0f
        dest[destOffset + 7] = if (p7 > 0f) p7 else 0f
        dest[destOffset + 8] = if (p8 > 0f) p8 else 0f
        dest[destOffset + 9] = if (p9 > 0f) p9 else 0f
        dest[destOffset + 10] = if (p10 > 0f) p10 else 0f
        dest[destOffset + 11] = if (p11 > 0f) p11 else 0f
        dest[destOffset + 12] = if (p12 > 0f) p12 else 0f
        dest[destOffset + 13] = if (p13 > 0f) p13 else 0f
        dest[destOffset + 14] = if (p14 > 0f) p14 else 0f
        dest[destOffset + 15] = if (p15 > 0f) p15 else 0f
    }

    /** Zero-allocation scorer using a caller-owned [hiddenScratch] (`HIDDEN_DIM`) buffer. */
    fun scoreProjectedAt(projected: FloatArray, startOffset: Int, hiddenScratch: FloatArray): Float {
        val w1 = this.w1
        val b1 = this.b1
        val w2 = this.w2
        var output = b2
        var jOff = 0
        while (jOff < HIDDEN_DIM) {
            var h0 = b1[jOff]; var h1 = b1[jOff + 1]; var h2 = b1[jOff + 2]; var h3 = b1[jOff + 3]
            var h4 = b1[jOff + 4]; var h5 = b1[jOff + 5]; var h6 = b1[jOff + 6]; var h7 = b1[jOff + 7]
            var base = jOff
            for (i in 0 until PROJ_INPUTS) {
                val x = projected[startOffset + i]
                if (x != 0f) {
                    h0 += x * w1[base]; h1 += x * w1[base + 1]
                    h2 += x * w1[base + 2]; h3 += x * w1[base + 3]
                    h4 += x * w1[base + 4]; h5 += x * w1[base + 5]
                    h6 += x * w1[base + 6]; h7 += x * w1[base + 7]
                }
                base += HIDDEN_DIM
            }
            if (h0 > 0f) output += h0 * w2[jOff]
            if (h1 > 0f) output += h1 * w2[jOff + 1]
            if (h2 > 0f) output += h2 * w2[jOff + 2]
            if (h3 > 0f) output += h3 * w2[jOff + 3]
            if (h4 > 0f) output += h4 * w2[jOff + 4]
            if (h5 > 0f) output += h5 * w2[jOff + 5]
            if (h6 > 0f) output += h6 * w2[jOff + 6]
            if (h7 > 0f) output += h7 * w2[jOff + 7]
            jOff += 8
        }
        return 1f / (1f + exp(-output))
    }

    /** Scores a contiguous [WAKE_STEPS] * [PROJ_DIM] projected window starting at [startOffset]. */
    fun scoreProjectedAt(projected: FloatArray, startOffset: Int): Float =
        scoreProjectedAt(projected, startOffset, FloatArray(HIDDEN_DIM))

    /** Scores a contiguous [WAKE_STEPS] * [PROJ_DIM] projected window. */
    fun scoreProjected(projected: FloatArray): Float = scoreProjectedAt(projected, 0)

    fun scoreProjected(projected: FloatArray, hiddenScratch: FloatArray): Float =
        scoreProjectedAt(projected, 0, hiddenScratch)

    fun scoreNormalizedWindow(normWindow: FloatArray): Float {
        val projected = FloatArray(PROJ_INPUTS)
        val scratch = FloatArray(HIDDEN_DIM)
        for (s in 0 until WAKE_STEPS) {
            projectNormalizedFrame(normWindow, s * WAKE_CHANNELS, projected, s * PROJ_DIM)
        }
        return scoreProjected(projected, scratch)
    }

    fun toJson(): JSONObject = JSONObject()
        .put("pw", pw.packedBase64())
        .put("pb", pb.packedBase64())
        .put("w1", w1.packedBase64())
        .put("b1", b1.packedBase64())
        .put("w2", w2.packedBase64())
        .put("b2", floatArrayOf(b2).packedBase64())

    companion object {
        fun parse(json: JSONObject): BottleneckHead {
            fun weights(key: String, length: Int): FloatArray {
                val encoded = json.opt(key)
                require(encoded is String)
                return encoded.unpackFloats(length)
            }
            return BottleneckHead(
                pw = weights("pw", WAKE_CHANNELS * PROJ_DIM),
                pb = weights("pb", PROJ_DIM),
                w1 = weights("w1", PROJ_INPUTS * HIDDEN_DIM),
                b1 = weights("b1", HIDDEN_DIM),
                w2 = weights("w2", HIDDEN_DIM),
                b2 = weights("b2", 1).single(),
            )
        }
    }
}

internal class SuffixPrototypeGate(
    val bgUnit: FloatArray,
    val protoStart: Int,
    val protoLen: Int,
    val regSq: Float,
    val lowCos: Float,
    val highCos: Float,
    val prototypes: List<FloatArray>,
) {
    private val vecLen = protoLen * WAKE_CHANNELS
    val minSearchStart: Int = (protoStart - 2).coerceAtLeast(8)
    val maxSearchStart: Int = (protoStart + 1).coerceAtMost(WAKE_STEPS - protoLen)

    init {
        require(
            bgUnit.size == WAKE_CHANNELS &&
                protoLen in 2..6 &&
                protoStart in 6..(WAKE_STEPS - protoLen) &&
                regSq >= 0f &&
                regSq.isFinite() &&
                lowCos.isFinite() &&
                highCos.isFinite() &&
                highCos > lowCos &&
                prototypes.isNotEmpty() &&
                prototypes.all { it.size == vecLen },
        )
    }

    private val stepNormScratch = FloatArray(WAKE_STEPS)
    private val protoArray: Array<FloatArray> = prototypes.toTypedArray()

    fun projectFrameOrthogonal(normFrame: FloatArray, srcOffset: Int, dest: FloatArray, destOffset: Int) {
        val bg = bgUnit
        var dotB = 0f
        var c = 0
        while (c < WAKE_CHANNELS) {
            dotB += normFrame[srcOffset + c] * bg[c] +
                normFrame[srcOffset + c + 1] * bg[c + 1] +
                normFrame[srcOffset + c + 2] * bg[c + 2] +
                normFrame[srcOffset + c + 3] * bg[c + 3]
            c += 4
        }
        for (i in 0 until WAKE_CHANNELS) {
            dest[destOffset + i] = normFrame[srcOffset + i] - dotB * bg[i]
        }
    }

    fun maxSimilarityOrthAt(orthWindow: FloatArray, baseOffset: Int): Float {
        val firstStep = minSearchStart
        val lastStep = maxSearchStart + protoLen - 1
        val stepNorm = stepNormScratch
        for (s in firstStep..lastStep) {
            val off = baseOffset + s * WAKE_CHANNELS
            var sq = 0f
            var c = 0
            while (c < WAKE_CHANNELS) {
                val v0 = orthWindow[off + c]
                val v1 = orthWindow[off + c + 1]
                val v2 = orthWindow[off + c + 2]
                val v3 = orthWindow[off + c + 3]
                sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3
                c += 4
            }
            stepNorm[s] = sq
        }
        var best = -1f
        val protos = protoArray
        val pCount = protos.size
        val len = vecLen
        for (u in minSearchStart..maxSearchStart) {
            var normSq = regSq
            for (k in 0 until protoLen) normSq += stepNorm[u + k]
            val invDenom = (1.0 / sqrt(normSq.toDouble().coerceAtLeast(1e-8))).toFloat()
            val winBase = baseOffset + u * WAKE_CHANNELS
            var pi = 0
            while (pi + 4 <= pCount) {
                val p0 = protos[pi]
                val p1 = protos[pi + 1]
                val p2 = protos[pi + 2]
                val p3 = protos[pi + 3]
                var d0 = 0f; var d1 = 0f; var d2 = 0f; var d3 = 0f
                for (i in 0 until len) {
                    val x = orthWindow[winBase + i]
                    d0 += x * p0[i]
                    d1 += x * p1[i]
                    d2 += x * p2[i]
                    d3 += x * p3[i]
                }
                val s0 = d0 * invDenom; if (s0 > best) best = s0
                val s1 = d1 * invDenom; if (s1 > best) best = s1
                val s2 = d2 * invDenom; if (s2 > best) best = s2
                val s3 = d3 * invDenom; if (s3 > best) best = s3
                pi += 4
            }
            while (pi < pCount) {
                val p0 = protos[pi++]
                var d0 = 0f
                for (i in 0 until len) d0 += orthWindow[winBase + i] * p0[i]
                val s0 = d0 * invDenom
                if (s0 > best) best = s0
            }
        }
        return best
    }

    fun maxSimilarityOrth(orthWindow: FloatArray): Float = maxSimilarityOrthAt(orthWindow, 0)

    fun multiplierForOrthAt(orthWindow: FloatArray, baseOffset: Int): Float {
        val sim = maxSimilarityOrthAt(orthWindow, baseOffset)
        return ((sim - lowCos) / (highCos - lowCos)).coerceIn(0f, 1f)
    }

    fun multiplierForOrth(orthWindow: FloatArray): Float = multiplierForOrthAt(orthWindow, 0)

    fun multiplierForNormalized(normFrames: FloatArray, startStepOffset: Int = 0): Float {
        val orthStep = FloatArray(WAKE_CHANNELS)
        val orthWin = FloatArray(WAKE_INPUTS)
        for (s in minSearchStart..(maxSearchStart + protoLen - 1)) {
            projectFrameOrthogonal(normFrames, (startStepOffset + s) * WAKE_CHANNELS, orthStep, 0)
            orthStep.copyInto(orthWin, s * WAKE_CHANNELS)
        }
        return multiplierForOrth(orthWin)
    }

    fun toJson(): JSONObject = JSONObject()
        .put("protoStart", protoStart)
        .put("protoLen", protoLen)
        .put("regSq", regSq.toDouble())
        .put("lowCos", lowCos.toDouble())
        .put("highCos", highCos.toDouble())
        .put("bg", bgUnit.packedBase64())
        .put("protos", JSONArray(prototypes.map { it.packedBase64() }))

    companion object {
        fun parse(json: JSONObject): SuffixPrototypeGate {
            val protoStart = json.getInt("protoStart")
            val protoLen = json.getInt("protoLen")
            require(protoLen in 2..6)
            val regSq = json.getDouble("regSq").toFloat()
            val lowCos = json.getDouble("lowCos").toFloat()
            val highCos = json.getDouble("highCos").toFloat()
            val bgEncoded = json.opt("bg")
            require(bgEncoded is String)
            val bg = bgEncoded.unpackFloats(WAKE_CHANNELS)
            val arr = json.optJSONArray("protos")
            require(arr != null && arr.length() in 1..32)
            val vecLen = protoLen * WAKE_CHANNELS
            val protos = List(arr.length()) { idx ->
                val enc = arr.opt(idx)
                require(enc is String)
                enc.unpackFloats(vecLen)
            }
            return SuffixPrototypeGate(
                bgUnit = bg,
                protoStart = protoStart,
                protoLen = protoLen,
                regSq = regSq,
                lowCos = lowCos,
                highCos = highCos,
                prototypes = protos,
            )
        }
    }
}

/** Opaque trained on-device wake-word ensemble model. */
class CustomWakeModel internal constructor(
    val threshold: Int,
    internal val center: FloatArray,
    internal val scale: FloatArray,
    internal val heads: List<BottleneckHead>,
    internal val suffixGate: SuffixPrototypeGate? = null,
    val trainerVersion: Int? = null,
) {
    init {
        require(threshold in 5..99)
        require(center.size == WAKE_CHANNELS && scale.size == WAKE_CHANNELS && scale.all { it > 0f })
        require(heads.size in 1..8)
        require(trainerVersion == null || trainerVersion >= 1)
    }

    val headCount: Int get() = heads.size

    /** True when this model was trained by an older (or unversioned) trainer than [CURRENT_TRAINER_VERSION]. */
    val needsTrainerUpgrade: Boolean get() = trainerVersion != CURRENT_TRAINER_VERSION

    /** Stable identity of the trained ensemble weights across threshold-only copies ([withThreshold]). */
    val weightsIdentity: Any get() = heads

    internal fun withThreshold(newThreshold: Int): CustomWakeModel =
        CustomWakeModel(newThreshold, center, scale, heads, suffixGate, trainerVersion)

    internal fun scoreNormalizedWindow(normWindow: FloatArray): Float {
        val raw = if (heads.size == 1) {
            heads[0].scoreNormalizedWindow(normWindow)
        } else {
            var sum = 0f
            var maxScore = -1f
            for (head in heads) {
                val s = head.scoreNormalizedWindow(normWindow)
                sum += s
                if (s > maxScore) maxScore = s
            }
            aggregateScores(sum, maxScore, heads.size)
        }
        val gate = suffixGate
        return if (gate != null && raw > 0.02f) raw * gate.multiplierForNormalized(normWindow) else raw
    }

    internal fun score(features: FloatArray): Float {
        require(features.size == WAKE_INPUTS)
        val norm = FloatArray(WAKE_INPUTS)
        for (s in 0 until WAKE_STEPS) {
            val base = s * WAKE_CHANNELS
            for (c in 0 until WAKE_CHANNELS) {
                norm[base + c] = (features[base + c] - center[c]) * scale[c]
            }
        }
        return scoreNormalizedWindow(norm)
    }

    internal fun toJson(): JSONObject {
        val base = if (heads.size == 1) {
            heads.single().toJson()
                .put("version", MODEL_VERSION_SINGLE)
                .put("extractor", WAKE_EXTRACTOR)
                .put("threshold", threshold)
                .put("center", center.packedBase64())
                .put("scale", scale.packedBase64())
        } else {
            JSONObject()
                .put("version", MODEL_VERSION_ENSEMBLE)
                .put("extractor", WAKE_EXTRACTOR)
                .put("threshold", threshold)
                .put("center", center.packedBase64())
                .put("scale", scale.packedBase64())
                .put("heads", JSONArray(heads.map { it.toJson() }))
        }
        if (suffixGate != null) {
            base.put("suffixGate", suffixGate.toJson())
        }
        if (trainerVersion != null) {
            base.put("trainerVersion", trainerVersion)
        }
        return base
    }

    companion object {
        /** Monotonic trainer revision written into newly trained models for automatic SDK-side upgrades. */
        const val CURRENT_TRAINER_VERSION = 1

        internal fun aggregateScores(sum: Float, maxScore: Float, count: Int): Float =
            if (count >= 3) (sum - maxScore) / (count - 1) else sum / count

        internal fun parse(json: JSONObject): CustomWakeModel {
            val version = json.opt("version")
            require(
                (version == MODEL_VERSION_SINGLE || version == MODEL_VERSION_ENSEMBLE) &&
                    json.opt("extractor") == WAKE_EXTRACTOR,
            )
            val threshold = json.opt("threshold")
            require(threshold is Int && threshold in 5..99)
            fun weights(key: String, length: Int): FloatArray {
                val encoded = json.opt(key)
                require(encoded is String)
                return encoded.unpackFloats(length)
            }
            val center = weights("center", WAKE_CHANNELS)
            val scale = weights("scale", WAKE_CHANNELS).also { require(it.all { x -> x > 0f }) }
            val heads = if (version == MODEL_VERSION_SINGLE) {
                listOf(BottleneckHead.parse(json))
            } else {
                val rows = json.optJSONArray("heads")
                require(rows != null && rows.length() in 1..8)
                List(rows.length()) { idx ->
                    val obj = rows.optJSONObject(idx) ?: throw IllegalArgumentException("Invalid ensemble head")
                    BottleneckHead.parse(obj)
                }
            }
            val suffixGate = json.optJSONObject("suffixGate")?.let(SuffixPrototypeGate::parse)
            val rawTrainerVer = json.opt("trainerVersion")
            val trainerVersion = when (rawTrainerVer) {
                null, JSONObject.NULL -> null
                is Int -> rawTrainerVer.also { require(it >= 1) }
                is Number -> rawTrainerVer.toInt().also { require(it >= 1 && rawTrainerVer.toDouble() == it.toDouble()) }
                else -> throw IllegalArgumentException("Invalid trainerVersion")
            }
            return CustomWakeModel(threshold, center, scale, heads, suffixGate, trainerVersion)
        }
    }
}

/** Ring-buffered streaming scorer across single-head (v2) or ensemble (v3) models. */
internal class EnsembleScorer(val model: CustomWakeModel) {
    private val normFrame = FloatArray(WAKE_CHANNELS)
    // Mirrored 2x ring buffers provide a contiguous 16-step slice with zero per-frame copyInto shifts.
    private val projected = Array(model.heads.size) { FloatArray(PROJ_INPUTS * 2) }
    private val centeredWindow = if (model.suffixGate != null) FloatArray(WAKE_INPUTS * 2) else null
    private val hiddenScratch = FloatArray(HIDDEN_DIM)
    private var writeStep = 0
    private var warmed = false
    private var previous = 0f
    var latestRaw = 0f
        private set
    var peak = 0f
        private set
    var score = 0f
        private set

    fun resetWindow() {
        previous = 0f
        latestRaw = 0f
        peak = 0f
        score = 0f
    }

    fun resetAll() {
        warmed = false
        writeStep = 0
        for (buf in projected) buf.fill(0f)
        centeredWindow?.fill(0f)
        resetWindow()
    }

    fun append(vector: FloatArray): Float {
        val center = model.center
        val scale = model.scale
        val nf = normFrame
        for (c in 0 until WAKE_CHANNELS) {
            nf[c] = (vector[c] - center[c]) * scale[c]
        }
        val gate = model.suffixGate
        val cWin = centeredWindow
        val heads = model.heads
        val headCount = heads.size
        val windowStartStep: Int
        if (!warmed) {
            for (h in 0 until headCount) {
                val buf = projected[h]
                heads[h].projectNormalizedFrame(nf, 0, buf, 0)
                for (s in 1 until WAKE_STEPS * 2) {
                    buf.copyInto(buf, s * PROJ_DIM, 0, PROJ_DIM)
                }
            }
            if (gate != null && cWin != null) {
                gate.projectFrameOrthogonal(nf, 0, cWin, 0)
                for (s in 1 until WAKE_STEPS * 2) {
                    cWin.copyInto(cWin, s * WAKE_CHANNELS, 0, WAKE_CHANNELS)
                }
            }
            writeStep = 0
            windowStartStep = 0
            warmed = true
        } else {
            val slot = writeStep
            val pOff1 = slot * PROJ_DIM
            val pOff2 = pOff1 + PROJ_INPUTS
            for (h in 0 until headCount) {
                val buf = projected[h]
                heads[h].projectNormalizedFrame(nf, 0, buf, pOff1)
                buf.copyInto(buf, pOff2, pOff1, pOff1 + PROJ_DIM)
            }
            if (gate != null && cWin != null) {
                val cOff1 = slot * WAKE_CHANNELS
                val cOff2 = cOff1 + WAKE_INPUTS
                gate.projectFrameOrthogonal(nf, 0, cWin, cOff1)
                cWin.copyInto(cWin, cOff2, cOff1, cOff1 + WAKE_CHANNELS)
            }
            val nextStep = (slot + 1) and (WAKE_STEPS - 1)
            writeStep = nextStep
            windowStartStep = nextStep
        }
        val projStart = windowStartStep * PROJ_DIM
        var sum = 0f
        var maxScore = -1f
        for (h in 0 until headCount) {
            val s = heads[h].scoreProjectedAt(projected[h], projStart, hiddenScratch)
            sum += s
            if (s > maxScore) maxScore = s
        }
        val mlpRaw = CustomWakeModel.aggregateScores(sum, maxScore, headCount)
        val raw = if (gate != null && cWin != null && mlpRaw > 0.02f) {
            mlpRaw * gate.multiplierForOrthAt(cWin, windowStartStep * WAKE_CHANNELS)
        } else {
            mlpRaw
        }
        latestRaw = raw
        peak = maxOf(peak, raw)
        score = min(raw, previous)
        previous = raw
        return score
    }
}
