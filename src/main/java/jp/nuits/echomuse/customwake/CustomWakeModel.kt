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
        for (k in 0 until PROJ_DIM) dest[destOffset + k] = pb[k]
        for (c in 0 until WAKE_CHANNELS) {
            val x = normFrame[frameOffset + c]
            val base = c * PROJ_DIM
            for (k in 0 until PROJ_DIM) dest[destOffset + k] += x * pw[base + k]
        }
        for (k in 0 until PROJ_DIM) {
            if (dest[destOffset + k] < 0f) dest[destOffset + k] = 0f
        }
    }

    /** Zero-allocation scorer using a caller-owned [hiddenScratch] (`HIDDEN_DIM`) buffer. */
    fun scoreProjectedAt(projected: FloatArray, startOffset: Int, hiddenScratch: FloatArray): Float {
        b1.copyInto(hiddenScratch)
        for (i in 0 until PROJ_INPUTS) {
            val x = projected[startOffset + i]
            if (x == 0f) continue
            val base = i * HIDDEN_DIM
            for (j in 0 until HIDDEN_DIM) hiddenScratch[j] += x * w1[base + j]
        }
        var output = b2
        for (j in 0 until HIDDEN_DIM) {
            val h = hiddenScratch[j]
            if (h > 0f) output += h * w2[j]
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

    fun projectFrameOrthogonal(normFrame: FloatArray, srcOffset: Int, dest: FloatArray, destOffset: Int) {
        var dotB = 0.0
        for (c in 0 until WAKE_CHANNELS) {
            dotB += normFrame[srcOffset + c].toDouble() * bgUnit[c].toDouble()
        }
        val proj = dotB.toFloat()
        for (c in 0 until WAKE_CHANNELS) {
            dest[destOffset + c] = normFrame[srcOffset + c] - proj * bgUnit[c]
        }
    }

    fun maxSimilarityOrth(orthWindow: FloatArray): Float {
        var best = -1f
        for (u in minSearchStart..maxSearchStart) {
            var normSq = regSq.toDouble()
            val winBase = u * WAKE_CHANNELS
            for (i in 0 until vecLen) {
                val d = orthWindow[winBase + i].toDouble()
                normSq += d * d
            }
            val invDenom = 1.0 / sqrt(normSq.coerceAtLeast(1e-8))
            for (p in prototypes) {
                var dot = 0.0
                for (i in 0 until vecLen) {
                    dot += orthWindow[winBase + i].toDouble() * p[i].toDouble()
                }
                val sim = (dot * invDenom).toFloat()
                if (sim > best) best = sim
            }
        }
        return best
    }

    fun multiplierForOrth(orthWindow: FloatArray): Float {
        val sim = maxSimilarityOrth(orthWindow)
        return ((sim - lowCos) / (highCos - lowCos)).coerceIn(0f, 1f)
    }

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
    private val projected = Array(model.heads.size) { FloatArray(PROJ_INPUTS) }
    private val centeredWindow = if (model.suffixGate != null) FloatArray(WAKE_INPUTS) else null
    private val hiddenScratch = FloatArray(HIDDEN_DIM)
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
        for (buf in projected) buf.fill(0f)
        centeredWindow?.fill(0f)
        resetWindow()
    }

    fun append(vector: FloatArray): Float {
        val center = model.center
        val scale = model.scale
        for (c in 0 until WAKE_CHANNELS) {
            normFrame[c] = (vector[c] - center[c]) * scale[c]
        }
        val gate = model.suffixGate
        val cWin = centeredWindow
        val heads = model.heads
        if (!warmed) {
            for (h in heads.indices) {
                val buf = projected[h]
                heads[h].projectNormalizedFrame(normFrame, 0, buf, 0)
                for (s in 1 until WAKE_STEPS) {
                    buf.copyInto(buf, s * PROJ_DIM, 0, PROJ_DIM)
                }
            }
            if (gate != null && cWin != null) {
                gate.projectFrameOrthogonal(normFrame, 0, cWin, 0)
                for (s in 1 until WAKE_STEPS) {
                    cWin.copyInto(cWin, s * WAKE_CHANNELS, 0, WAKE_CHANNELS)
                }
            }
            warmed = true
        } else {
            for (h in heads.indices) {
                val buf = projected[h]
                buf.copyInto(buf, 0, PROJ_DIM)
                heads[h].projectNormalizedFrame(normFrame, 0, buf, PROJ_INPUTS - PROJ_DIM)
            }
            if (gate != null && cWin != null) {
                cWin.copyInto(cWin, 0, WAKE_CHANNELS)
                gate.projectFrameOrthogonal(normFrame, 0, cWin, WAKE_INPUTS - WAKE_CHANNELS)
            }
        }
        var sum = 0f
        var maxScore = -1f
        for (h in heads.indices) {
            val s = heads[h].scoreProjected(projected[h], hiddenScratch)
            sum += s
            if (s > maxScore) maxScore = s
        }
        val mlpRaw = CustomWakeModel.aggregateScores(sum, maxScore, heads.size)
        val raw = if (gate != null && cWin != null && mlpRaw > 0.02f) {
            mlpRaw * gate.multiplierForOrth(cWin)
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
