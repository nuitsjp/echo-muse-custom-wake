package jp.nuits.echomuse.customwake

import org.json.JSONArray
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.nio.file.StandardCopyOption

const val MIN_SPEAKER_CLIPS = 5
const val GUIDED_NEAR_CLIPS = 5
const val GUIDED_FAR_CLIPS = 3
const val GUIDED_TALK_CLIPS = 2
const val MAX_SPEAKER_CLIPS = 12
const val MAX_TALK_CLIPS = 6
const val MIN_HOUSEHOLD_SOUNDS = 3
const val MAX_NEGATIVE_CLIPS = 20

/**
 * 5-step user-facing sensitivity scale mapped deterministically around a model's
 * cross-validated recommended threshold:
 * 1 = strictest (fewest false triggers), 3 = standard (recommended), 5 = most responsive.
 */
object WakeSensitivity {
    const val MIN_LEVEL = 1
    const val MAX_LEVEL = 5
    const val DEFAULT_LEVEL = 3

    private val offsets = intArrayOf(+10, +5, 0, -6, -12)

    fun thresholdForLevel(recommendedThreshold: Int, level: Int): Int {
        val clampedLevel = level.coerceIn(MIN_LEVEL, MAX_LEVEL)
        return (recommendedThreshold + offsets[clampedLevel - 1]).coerceIn(20, 98)
    }

    fun levelForThreshold(recommendedThreshold: Int, threshold: Int): Int {
        var bestLevel = DEFAULT_LEVEL
        var bestDiff = Int.MAX_VALUE
        for (lv in MIN_LEVEL..MAX_LEVEL) {
            val diff = kotlin.math.abs(thresholdForLevel(recommendedThreshold, lv) - threshold)
            if (diff < bestDiff) {
                bestDiff = diff
                bestLevel = lv
            }
        }
        return bestLevel
    }
}

private fun JSONArray.strings() = List(length()) { getString(it) }

private fun numbered(number: Int, name: String) = "#${number.toString().padStart(2, '0')} · $name"

/** One captured wake-word utterance (base features plus in-memory waveform-augmented feature variants). */
data class EnrolledUtterance(
    val primaryClip: String,
    val augmentedClips: List<String> = emptyList(),
)

/**
 * In-memory draft buffer for a single speaker's enrollment clips.
 * Keeps incomplete recordings strictly in RAM until committed atomically via [WakeEngine],
 * so cancelling mid-enrollment never modifies or erases existing persisted profiles.
 */
data class SpeakerDraft(
    val alias: String = "",
    val clips: List<String> = emptyList(),
    val augmentedClips: List<List<String>> = emptyList(),
    val talkClips: List<String> = emptyList(),
) {
    val hasAnyClips: Boolean get() = clips.isNotEmpty() || talkClips.isNotEmpty()

    fun appendUtterance(utterance: EnrolledUtterance): SpeakerDraft {
        val alignedAugmented = List(clips.size) { idx -> augmentedClips.getOrNull(idx).orEmpty() } +
            listOf(utterance.augmentedClips)
        return copy(
            clips = clips + utterance.primaryClip,
            augmentedClips = alignedAugmented,
        )
    }

    fun dropLastClip(): SpeakerDraft {
        if (clips.isEmpty()) return this
        val nextSize = clips.size - 1
        return copy(
            clips = clips.take(nextSize),
            augmentedClips = augmentedClips.take(nextSize),
        )
    }

    fun appendTalkClip(clip: String): SpeakerDraft = copy(talkClips = talkClips + clip)

    fun dropLastTalkClip(): SpeakerDraft = if (talkClips.isEmpty()) this else copy(talkClips = talkClips.dropLast(1))

    internal fun asSpeaker(number: Int = 0): Speaker = Speaker(
        number = number,
        alias = alias.checkedWakeLabel(),
        clips = clips,
        augmentedClips = augmentedClips,
        talkClips = talkClips,
    )
}

data class Speaker(
    val number: Int,
    val alias: String = "",
    val clips: List<String> = emptyList(),
    val augmentedClips: List<List<String>> = emptyList(),
    val talkClips: List<String> = emptyList(),
) {
    fun variantsFor(clipIndex: Int): List<String> = augmentedClips.getOrNull(clipIndex).orEmpty()

    fun appendUtterance(utterance: EnrolledUtterance): Speaker {
        val alignedAugmented = List(clips.size) { idx -> variantsFor(idx) } + listOf(utterance.augmentedClips)
        return copy(
            clips = clips + utterance.primaryClip,
            augmentedClips = alignedAugmented,
        )
    }

    fun dropLastClip(): Speaker {
        if (clips.isEmpty()) return this
        val nextSize = clips.size - 1
        return copy(
            clips = clips.take(nextSize),
            augmentedClips = augmentedClips.take(nextSize),
        )
    }

    fun appendTalkClip(clip: String): Speaker = copy(talkClips = talkClips + clip)

    fun dropLastTalkClip(): Speaker = if (talkClips.isEmpty()) this else copy(talkClips = talkClips.dropLast(1))

    fun clearClips(): Speaker = copy(clips = emptyList(), augmentedClips = emptyList(), talkClips = emptyList())

    internal fun toJson(): JSONObject = JSONObject()
        .put("number", number)
        .put("alias", alias)
        .put("clips", JSONArray(clips))
        .apply {
            if (augmentedClips.any { it.isNotEmpty() }) {
                put("augmentedClips", JSONArray(List(clips.size) { idx -> JSONArray(variantsFor(idx)) }))
            }
            if (talkClips.isNotEmpty()) {
                put("talkClips", JSONArray(talkClips))
            }
        }

    companion object {
        internal fun parse(row: JSONObject): Speaker {
            val alias = row.getString("alias").checkedWakeLabel()
            val clips = row.getJSONArray("clips").strings()
            val augArray = row.optJSONArray("augmentedClips")
            val augmented = if (augArray == null) {
                emptyList()
            } else {
                require(augArray.length() <= clips.size)
                List(augArray.length()) { i -> augArray.getJSONArray(i).strings() }
            }
            val talk = row.optJSONArray("talkClips")?.strings().orEmpty()
            return Speaker(
                number = row.getInt("number"),
                alias = alias,
                clips = clips,
                augmentedClips = augmented,
                talkClips = talk,
            )
        }
    }
}

enum class QualityWarning {
    LOW_SPEAKER_HIT,
    HIGH_FALSE_TRIGGER_RISK,
}

data class TrainingEvaluation(
    val speakerHits: Map<Int, Float>,
    val minSpeakerHit: Float,
    val householdMax: Float,
    val talkMax: Float?,
    val similarMax: Float?,
    val genericMax: Float,
    val recommendedThreshold: Int,
    val qualityWarning: QualityWarning? = null,
)

data class TrainedCandidate(
    val modelNumber: Int,
    val name: String,
    val model: CustomWakeModel,
    val evaluation: TrainingEvaluation,
    val aliases: Map<Int, String> = emptyMap(),
)

/** One custom wake-word profile and its enrolled speakers. Household sounds are shared across the library. */
data class WakeProfile(
    val number: Int,
    val name: String,
    val nextMember: Int = 1,
    val speakers: List<Speaker> = emptyList(),
    val similarPhrases: List<String> = emptyList(),
    val model: CustomWakeModel? = null,
    val threshold: Int = 85,
    val recommendedThreshold: Int = threshold,
    val sensitivityLevel: Int = WakeSensitivity.DEFAULT_LEVEL,
) {
    fun speaker(memberNumber: Int): Speaker = speakers.first { it.number == memberNumber }

    fun speakerByLabelOrNull(query: String): Speaker? {
        val key = query.trim()
        if (key.isEmpty()) return null
        return speakers.firstOrNull { it.alias.equals(key, ignoreCase = true) }
    }

    fun withSensitivityLevel(level: Int): WakeProfile {
        val lv = level.coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
        val cutoff = WakeSensitivity.thresholdForLevel(recommendedThreshold, lv)
        return copy(
            sensitivityLevel = lv,
            threshold = cutoff,
            model = model?.withThreshold(cutoff),
        )
    }

    fun withThreshold(cutoff: Int): WakeProfile {
        val clamped = cutoff.coerceIn(5, 99)
        val lv = WakeSensitivity.levelForThreshold(recommendedThreshold, clamped)
        return copy(
            threshold = clamped,
            sensitivityLevel = lv,
            model = model?.withThreshold(clamped),
        )
    }

    fun addSpeaker(alias: String = ""): WakeProfile = copy(
        nextMember = nextMember + 1,
        speakers = speakers + Speaker(nextMember, alias.checkedWakeLabel()),
    )

    fun addSpeaker(draft: SpeakerDraft): WakeProfile = copy(
        nextMember = nextMember + 1,
        speakers = speakers + draft.asSpeaker(nextMember),
    )

    fun removeSpeaker(memberNumber: Int): WakeProfile = copy(
        speakers = speakers.filterNot { it.number == memberNumber },
    )

    fun updateSpeaker(memberNumber: Int, change: (Speaker) -> Speaker): WakeProfile {
        require(speakers.any { it.number == memberNumber }) { "Unknown speaker $memberNumber" }
        return copy(speakers = speakers.map { if (it.number == memberNumber) change(it) else it })
    }

    fun rename(newName: String): WakeProfile {
        val checked = newName.checkedWakeLabel()
        require(checked.isNotBlank()) { "Model name must not be blank" }
        return copy(name = checked)
    }

    fun renameSpeaker(memberNumber: Int, newAlias: String): WakeProfile =
        updateSpeaker(memberNumber) { it.copy(alias = newAlias.checkedWakeLabel()) }

    fun memberLabel(member: Speaker, default: (Int) -> String): String {
        fun label(s: Speaker) = s.alias.ifBlank { default(s.number) }
        val resolved = label(member)
        return if (speakers.any { it.number != member.number && label(it) == resolved }) {
            numbered(member.number, resolved)
        } else {
            resolved
        }
    }

    internal fun toJson(): JSONObject = JSONObject()
        .put("modelNumber", number)
        .put("name", name)
        .put("nextMember", nextMember)
        .put("speakers", JSONArray(speakers.map { it.toJson() }))
        .put("similarPhrases", JSONArray(similarPhrases))
        .put("model", model?.toJson())
        .put("threshold", threshold)
        .put("recommendedThreshold", recommendedThreshold)
        .put("sensitivityLevel", sensitivityLevel)

    companion object {
        internal fun parse(json: JSONObject): WakeProfile {
            val name = json.getString("name").checkedWakeLabel()
            require(name.isNotBlank())
            val rows = json.getJSONArray("speakers")
            val modelJson = if (json.isNull("model")) null else json.optJSONObject("model")
            val threshold = json.getInt("threshold")
            val recommended = if (json.has("recommendedThreshold") && !json.isNull("recommendedThreshold")) {
                json.getInt("recommendedThreshold")
            } else {
                threshold
            }
            val level = if (json.has("sensitivityLevel") && !json.isNull("sensitivityLevel")) {
                json.getInt("sensitivityLevel").coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
            } else {
                WakeSensitivity.levelForThreshold(recommended, threshold)
            }
            return WakeProfile(
                number = json.getInt("modelNumber"),
                name = name,
                nextMember = json.getInt("nextMember"),
                speakers = List(rows.length()) { i -> Speaker.parse(rows.getJSONObject(i)) },
                similarPhrases = json.getJSONArray("similarPhrases").strings(),
                model = modelJson?.let(CustomWakeModel::parse),
                threshold = threshold,
                recommendedThreshold = recommended,
                sensitivityLevel = level,
            )
        }
    }
}

data class WakeLibrary(
    val nextModel: Int = 1,
    val profiles: List<WakeProfile> = emptyList(),
    val activeNumber: Int? = null,
    val householdSounds: List<String> = emptyList(),
) {
    fun profile(number: Int): WakeProfile = profiles.first { it.number == number }
    fun profileOrNull(number: Int): WakeProfile? = profiles.firstOrNull { it.number == number }
    val active: WakeProfile? get() = activeNumber?.let(::profile)

    fun clearCustomProfiles(): WakeLibrary = copy(profiles = emptyList(), activeNumber = null)

    fun appendHouseholdSounds(clips: List<String>): WakeLibrary =
        if (clips.isEmpty()) this else copy(householdSounds = (householdSounds + clips).takeLast(MAX_NEGATIVE_CLIPS))

    fun modelLabel(number: Int, reservedLabel: String = "", name: String = profile(number).name): String =
        if ((reservedLabel.isNotEmpty() && name == reservedLabel) ||
            profiles.any { it.number != number && it.name == name }
        ) {
            numbered(number, name)
        } else {
            name
        }

    fun canTrain(profile: WakeProfile): Boolean =
        householdSounds.size >= MIN_HOUSEHOLD_SOUNDS &&
            profile.speakers.isNotEmpty() &&
            profile.speakers.all { it.clips.size >= MIN_SPEAKER_CLIPS }

    fun addModel(name: String): WakeLibrary {
        val checked = name.checkedWakeLabel()
        require(checked.isNotBlank())
        return copy(
            nextModel = nextModel + 1,
            profiles = profiles + WakeProfile(nextModel, checked),
        )
    }

    fun removeModel(number: Int): WakeLibrary = copy(
        profiles = profiles.filterNot { it.number == number },
        activeNumber = activeNumber?.takeUnless { it == number },
    )

    fun select(number: Int?): WakeLibrary {
        require(number == null || profile(number).model != null)
        return copy(activeNumber = number)
    }

    fun update(number: Int, change: (WakeProfile) -> WakeProfile): WakeLibrary {
        require(profiles.any { it.number == number }) { "Unknown model $number" }
        return copy(profiles = profiles.map { if (it.number == number) change(it) else it })
    }

    fun renameModel(number: Int, newName: String): WakeLibrary = update(number) { it.rename(newName) }

    fun renameMember(modelNumber: Int, memberNumber: Int, newAlias: String): WakeLibrary =
        update(modelNumber) { it.renameSpeaker(memberNumber, newAlias) }

    fun applyCandidate(
        candidate: TrainedCandidate,
        cutoff: Int,
        sensitivityLevel: Int = WakeSensitivity.levelForThreshold(candidate.evaluation.recommendedThreshold, cutoff),
        select: Boolean = true,
    ): WakeLibrary {
        require(cutoff in 5..99)
        val checkedName = candidate.name.checkedWakeLabel()
        require(checkedName.isNotBlank())
        val rec = candidate.evaluation.recommendedThreshold.coerceIn(5, 99)
        val lv = sensitivityLevel.coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
        val updated = update(candidate.modelNumber) { profile ->
            profile.copy(
                name = checkedName,
                speakers = profile.speakers.map { speaker ->
                    val updatedAlias = candidate.aliases[speaker.number]?.checkedWakeLabel() ?: speaker.alias
                    speaker.copy(alias = updatedAlias)
                },
                model = candidate.model.withThreshold(cutoff),
                threshold = cutoff,
                recommendedThreshold = rec,
                sensitivityLevel = lv,
            )
        }
        return if (select) updated.select(candidate.modelNumber) else updated
    }

    internal fun toJson(): JSONObject = JSONObject()
        .put("nextModel", nextModel)
        .put("activeNumber", activeNumber)
        .put("extractor", WAKE_EXTRACTOR)
        .put("householdSounds", JSONArray(householdSounds))
        .put("profiles", JSONArray(profiles.map { it.toJson() }))

    companion object {
        internal fun parse(json: JSONObject): WakeLibrary {
            require(json.getString("extractor") == WAKE_EXTRACTOR)
            val rows = json.getJSONArray("profiles")
            val activeNumber = if (json.has("activeNumber") && !json.isNull("activeNumber")) {
                json.getInt("activeNumber")
            } else {
                null
            }
            return WakeLibrary(
                nextModel = json.getInt("nextModel"),
                profiles = List(rows.length()) { WakeProfile.parse(rows.getJSONObject(it)) },
                activeNumber = activeNumber,
                householdSounds = json.getJSONArray("householdSounds").strings(),
            ).also { library ->
                val profiles = library.profiles
                require(profiles.map { it.number }.distinct().size == profiles.size)
                require(library.nextModel > 0 && profiles.all { it.number in 1 until library.nextModel })
                require(library.activeNumber == null || profiles.any { it.number == library.activeNumber && it.model != null })
                for (profile in profiles) {
                    require(profile.threshold in 5..99 && profile.nextMember > 0)
                    require(profile.speakers.all { it.number in 1 until profile.nextMember })
                    require(profile.speakers.map { it.number }.distinct().size == profile.speakers.size)
                }
            }
        }
    }
}

/** Atomic JSON store for custom wake-word profiles. */
class WakeStore(private val file: File) {
    @Volatile
    private var loaded: WakeLibrary? = try {
        if (Files.notExists(file.toPath())) WakeLibrary() else WakeLibrary.parse(JSONObject(file.readText()))
    } catch (_: IOException) {
        null
    } catch (_: JSONException) {
        null
    } catch (_: IllegalArgumentException) {
        null
    }

    val loadFailed: Boolean get() = loaded == null
    val library: WakeLibrary get() = checkNotNull(loaded)

    @Synchronized
    fun update(change: (WakeLibrary) -> WakeLibrary): WakeLibrary {
        val current = library
        val next = change(current)
        if (next === current) return current
        write(next)
        return next
    }

    @Synchronized
    fun resetUnreadable(): WakeLibrary {
        check(loadFailed)
        val fresh = WakeLibrary()
        write(fresh)
        return fresh
    }

    private fun write(next: WakeLibrary) {
        file.parentFile?.mkdirs()
        val temp = File(file.parentFile, file.name + ".new")
        try {
            temp.writeText(next.toJson().toString())
            Files.move(
                temp.toPath(),
                file.toPath(),
                StandardCopyOption.ATOMIC_MOVE,
                StandardCopyOption.REPLACE_EXISTING,
            )
            loaded = next
        } finally {
            temp.delete()
        }
    }
}
