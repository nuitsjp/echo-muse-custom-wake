package jp.nuits.echomuse.customwake

import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Base64
import kotlin.math.exp
import kotlin.math.min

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

/** Opaque trained on-device wake-word ensemble model. */
class CustomWakeModel internal constructor(
    val threshold: Int,
    internal val center: FloatArray,
    internal val scale: FloatArray,
    internal val heads: List<BottleneckHead>,
) {
    init {
        require(threshold in 5..99)
        require(center.size == WAKE_CHANNELS && scale.size == WAKE_CHANNELS && scale.all { it > 0f })
        require(heads.size in 1..8)
    }

    val headCount: Int get() = heads.size

    /** Stable identity of the trained ensemble weights across threshold-only copies ([withThreshold]). */
    val weightsIdentity: Any get() = heads

    internal fun withThreshold(newThreshold: Int): CustomWakeModel =
        CustomWakeModel(newThreshold, center, scale, heads)

    internal fun scoreNormalizedWindow(normWindow: FloatArray): Float {
        if (heads.size == 1) return heads[0].scoreNormalizedWindow(normWindow)
        var sum = 0f
        var maxScore = -1f
        for (head in heads) {
            val s = head.scoreNormalizedWindow(normWindow)
            sum += s
            if (s > maxScore) maxScore = s
        }
        return aggregateScores(sum, maxScore, heads.size)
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
        if (heads.size == 1) {
            return heads.single().toJson()
                .put("version", MODEL_VERSION_SINGLE)
                .put("extractor", WAKE_EXTRACTOR)
                .put("threshold", threshold)
                .put("center", center.packedBase64())
                .put("scale", scale.packedBase64())
        }
        return JSONObject()
            .put("version", MODEL_VERSION_ENSEMBLE)
            .put("extractor", WAKE_EXTRACTOR)
            .put("threshold", threshold)
            .put("center", center.packedBase64())
            .put("scale", scale.packedBase64())
            .put("heads", JSONArray(heads.map { it.toJson() }))
    }

    companion object {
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
            return CustomWakeModel(threshold, center, scale, heads)
        }
    }
}

/** Ring-buffered streaming scorer across single-head (v2) or ensemble (v3) models. */
internal class EnsembleScorer(val model: CustomWakeModel) {
    private val normFrame = FloatArray(WAKE_CHANNELS)
    private val projected = Array(model.heads.size) { FloatArray(PROJ_INPUTS) }
    private val hiddenScratch = FloatArray(HIDDEN_DIM)
    private var warmed = false
    private var previous = 0f
    var peak = 0f
        private set
    var score = 0f
        private set

    fun resetWindow() {
        previous = 0f
        peak = 0f
        score = 0f
    }

    fun resetAll() {
        warmed = false
        for (buf in projected) buf.fill(0f)
        resetWindow()
    }

    fun append(vector: FloatArray): Float {
        val center = model.center
        val scale = model.scale
        for (c in 0 until WAKE_CHANNELS) {
            normFrame[c] = (vector[c] - center[c]) * scale[c]
        }
        val heads = model.heads
        if (!warmed) {
            for (h in heads.indices) {
                val buf = projected[h]
                heads[h].projectNormalizedFrame(normFrame, 0, buf, 0)
                for (s in 1 until WAKE_STEPS) {
                    buf.copyInto(buf, s * PROJ_DIM, 0, PROJ_DIM)
                }
            }
            warmed = true
        } else {
            for (h in heads.indices) {
                val buf = projected[h]
                buf.copyInto(buf, 0, PROJ_DIM)
                heads[h].projectNormalizedFrame(normFrame, 0, buf, PROJ_INPUTS - PROJ_DIM)
            }
        }
        var sum = 0f
        var maxScore = -1f
        for (h in heads.indices) {
            val s = heads[h].scoreProjected(projected[h], hiddenScratch)
            sum += s
            if (s > maxScore) maxScore = s
        }
        val raw = CustomWakeModel.aggregateScores(sum, maxScore, heads.size)
        peak = maxOf(peak, raw)
        score = min(raw, previous)
        previous = raw
        return score
    }
}
