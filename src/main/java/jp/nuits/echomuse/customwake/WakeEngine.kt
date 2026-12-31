package jp.nuits.echomuse.customwake

import android.content.Context
import android.os.SystemClock
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import org.json.JSONArray
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/**
 * Adapter interface for a host app's built-in standard wake-word detector (such as "Hey Muse").
 * Keeps `:custom-wake` completely independent of any specific SDK or communication library.
 */
interface StandardWakeDetector : Closeable {
    fun setSuppressed(suppressed: Boolean)
    fun resetWithThreshold(cutoff: Float)
    fun resetWindow(cutoff: Float)
    fun reset()
    fun feed24k(pcm: ShortArray, size: Int): Boolean
    fun feedPcm(pcm: ByteArray, sampleRateHz: Int): Boolean
    fun takePeakScore(): Float
    fun takePeakWindowMean(): Float
}

enum class WakeParamType {
    STRING,
    INTEGER,
    BOOLEAN,
}

data class WakeCommandParam(
    val type: WakeParamType,
    val description: String,
)

data class WakeCommandSpec(
    val name: String,
    val description: String,
    val required: Map<String, WakeCommandParam> = emptyMap(),
    val optional: Map<String, WakeCommandParam> = emptyMap(),
    val execute: (JSONObject) -> JSONObject,
)

class WakeCommandException(val code: String, override val message: String) : RuntimeException(message)

enum class WakeDialogMode(val wireName: String) {
    NEW("new"),
    ADD_MEMBER("add_member"),
    EDIT("edit"),
    TROUBLESHOOT("troubleshoot");

    companion object {
        fun parse(raw: String?): WakeDialogMode? = when (raw?.trim()?.lowercase()) {
            "new" -> NEW
            "add_member" -> ADD_MEMBER
            "edit" -> EDIT
            "troubleshoot" -> TROUBLESHOOT
            else -> null
        }
    }
}

enum class WakeEnrollmentMode(val wireName: String) {
    NEW("new"),
    ADD_MEMBER("add_member"),
    SIMILAR_PHRASE("similar_phrase");

    companion object {
        fun parse(raw: String?): WakeEnrollmentMode? = when (raw?.trim()?.lowercase()) {
            "new" -> NEW
            "add_member" -> ADD_MEMBER
            "similar_phrase" -> SIMILAR_PHRASE
            else -> null
        }
    }
}

/** Live confirmation state shown on screen while Muse guides wake-word setup one question at a time. */
data class WakeDialogDraft(
    val mode: WakeDialogMode,
    val wakeName: String = "",
    val memberName: String = "",
    val detail: String = "",
)

/** Handoff payload emitted when Muse finishes confirming setup and asks the device to open local recording. */
data class WakeEnrollmentRequest(
    val id: Long,
    val mode: WakeEnrollmentMode,
    val wakeName: String = "",
    val memberName: String = "",
    val phrase: String = "",
)

/** Live hit notification during continuous wake-word testing on the test/sensitivity screen. */
data class WakeLiveHit(
    val count: Int,
    val score: Float,
    val timestampMs: Long,
)

data class WakeEngineState(
    val loadFailed: Boolean = false,
    val library: WakeLibrary? = null,
    val activeCustomLabel: String? = null,
    val activeThreshold: Int? = null,
    val activeSensitivityLevel: Int? = null,
    val trainingModelNumber: Int? = null,
    val trainingProgress: Int? = null,
)

/**
 * Single audio-thread detector session multiplexing the built-in [StandardWakeDetector],
 * custom [EnsembleScorer], and enrollment [CaptureRequest] without opening a second AudioRecord.
 */
class WakeAudioSession internal constructor(
    private val loadAsset: (String) -> ByteArray,
    private val standardFactory: () -> StandardWakeDetector,
) : Closeable {
    private var standard: StandardWakeDetector? = null
    private var extractor: SpeechFeatures? = null
    private var scorer: EnsembleScorer? = null
    private var threshold = 0f
    private var suppressed = false

    fun setSuppressed(suppressed: Boolean) {
        this.suppressed = suppressed
        standard?.setSuppressed(suppressed)
        if (suppressed) scorer?.resetWindow()
    }

    fun select(model: CustomWakeModel?, cutoff: Float, enrolling: Boolean) {
        threshold = cutoff
        scorer = if (enrolling) null else model?.let(::EnsembleScorer)
        if (model != null || enrolling) {
            standard?.close()
            standard = null
            if (extractor == null) extractor = SpeechFeatures(loadAsset)
            extractor!!.reset()
        } else {
            extractor?.close()
            extractor = null
            if (standard == null) standard = standardFactory()
            standard!!.setSuppressed(suppressed)
            standard!!.resetWithThreshold(cutoff)
        }
    }

    fun resetWindow(cutoff: Float) {
        threshold = cutoff
        standard?.resetWindow(cutoff)
        scorer?.resetWindow()
    }

    fun reset() {
        standard?.reset()
        extractor?.reset()
        scorer?.resetAll()
    }

    fun feed24k(
        pcm: ShortArray,
        size: Int,
        capture: CaptureRequest? = null,
        captureReady: Boolean = true,
    ): Boolean {
        val pipeline = extractor ?: return standard!!.feed24k(pcm, size)
        var hit = false
        pipeline.feedWithBlock(pcm, size) { features, energy, block16k ->
            if (capture != null) {
                if (captureReady) capture.append(features, energy, block16k)
            } else if (!suppressed && scorer!!.append(features) > threshold) {
                hit = true
            }
        }
        return hit
    }

    fun feedCaptured(
        nativePcm: ByteArray,
        nativeSampleRate: Int,
        pcm24k: ByteArray,
        capture: CaptureRequest? = null,
        captureReady: Boolean = true,
    ): Boolean {
        val pipeline = extractor ?: return standard!!.feedPcm(nativePcm, sampleRateHz = nativeSampleRate)
        var hit = false
        pipeline.feedPcmWithBlock(nativePcm, nativeSampleRate, pcm24k) { features, energy, block16k ->
            if (capture != null) {
                if (captureReady) capture.append(features, energy, block16k)
            } else if (!suppressed && scorer!!.append(features) > threshold) {
                hit = true
            }
        }
        return hit
    }

    fun takePeakScore(): Float = scorer?.peak ?: standard!!.takePeakScore()
    fun takePeakWindowMean(): Float = scorer?.score ?: standard!!.takePeakWindowMean()

    override fun close() {
        extractor?.close()
        extractor = null
        standard?.close()
        standard = null
    }
}

/**
 * Main facade for `:custom-wake`: manages persistence, headless state flow, audio-thread sessions,
 * multi-condition waveform augmentation, on-device ensemble training, live continuous testing,
 * and Muse conversational scenario commands.
 */
class WakeEngine(
    val store: WakeStore,
    internal val loadAsset: (String) -> ByteArray,
    private val standardDetectorFactory: () -> StandardWakeDetector,
    private val standardWakeLabel: () -> String = { "Hey Muse" },
    private val onLibraryChanged: () -> Unit = {},
    private val onDialogDraftChanged: (WakeDialogDraft?) -> Unit = {},
    private val onEnrollmentRequested: (WakeEnrollmentRequest) -> Unit = {},
) : Closeable {

    constructor(
        context: Context,
        standardDetectorFactory: () -> StandardWakeDetector,
        file: File = File(context.applicationContext.noBackupFilesDir, "family-wake.json"),
        standardWakeLabel: () -> String = { "Hey Muse" },
        onLibraryChanged: () -> Unit = {},
        onDialogDraftChanged: (WakeDialogDraft?) -> Unit = {},
        onEnrollmentRequested: (WakeEnrollmentRequest) -> Unit = {},
    ) : this(
        store = WakeStore(file),
        loadAsset = { name -> context.applicationContext.assets.open("wake/$name").use { it.readBytes() } },
        standardDetectorFactory = standardDetectorFactory,
        standardWakeLabel = standardWakeLabel,
        onLibraryChanged = onLibraryChanged,
        onDialogDraftChanged = onDialogDraftChanged,
        onEnrollmentRequested = onEnrollmentRequested,
    )

    val recording = AtomicReference<CaptureRequest?>()

    /** > 0 while the live continuous wake-test screen is listening (value is cutoff in hundredths). */
    val liveTestThreshold = AtomicInteger(0)

    @Volatile
    var trialModel: CustomWakeModel? = null

    private val augmentMutex = Mutex()
    private var augmentExtractor: SpeechFeatures? = null
    private val nextEnrollmentId = AtomicLong(0L)
    private val liveHitCounter = AtomicInteger(0)

    private val _state = MutableStateFlow(snapshotState())
    val state: StateFlow<WakeEngineState> = _state.asStateFlow()

    private val _dialogDraft = MutableStateFlow<WakeDialogDraft?>(null)
    val dialogDraft: StateFlow<WakeDialogDraft?> = _dialogDraft.asStateFlow()

    private val _pendingEnrollment = MutableStateFlow<WakeEnrollmentRequest?>(null)
    val pendingEnrollment: StateFlow<WakeEnrollmentRequest?> = _pendingEnrollment.asStateFlow()

    private val _liveTestHit = MutableStateFlow<WakeLiveHit?>(null)
    val liveTestHit: StateFlow<WakeLiveHit?> = _liveTestHit.asStateFlow()

    private fun snapshotState(trainingModel: Int? = null, progress: Int? = null): WakeEngineState {
        if (store.loadFailed) {
            return WakeEngineState(loadFailed = true)
        }
        val lib = store.library
        val active = lib.active
        val std = standardWakeLabel()
        return WakeEngineState(
            loadFailed = false,
            library = lib,
            activeCustomLabel = active?.let { lib.modelLabel(it.number, std) },
            activeThreshold = active?.threshold,
            activeSensitivityLevel = active?.sensitivityLevel,
            trainingModelNumber = trainingModel,
            trainingProgress = progress,
        )
    }

    fun refreshState() {
        _state.update { prev ->
            snapshotState(prev.trainingModelNumber, prev.trainingProgress)
        }
    }

    fun updateLibrary(change: (WakeLibrary) -> WakeLibrary): WakeLibrary {
        val updated = store.update(change)
        refreshState()
        onLibraryChanged()
        return updated
    }

    fun resetUnreadableLibrary(): WakeLibrary {
        val fresh = store.resetUnreadable()
        refreshState()
        onLibraryChanged()
        return fresh
    }

    fun setDialogDraft(draft: WakeDialogDraft?) {
        _dialogDraft.value = draft
        onDialogDraftChanged(draft)
    }

    fun clearDialogDraft() = setDialogDraft(null)

    fun consumePendingEnrollment(id: Long): WakeEnrollmentRequest? {
        val cur = _pendingEnrollment.value
        if (cur != null && cur.id == id) {
            _pendingEnrollment.value = null
            return cur
        }
        return null
    }

    fun clearPendingEnrollment() {
        _pendingEnrollment.value = null
    }

    fun startContinuousTest(threshold: Int) {
        liveHitCounter.set(0)
        _liveTestHit.value = null
        liveTestThreshold.set(threshold.coerceIn(5, 99))
    }

    fun updateContinuousTestThreshold(threshold: Int) {
        if (liveTestThreshold.get() > 0) {
            liveTestThreshold.set(threshold.coerceIn(5, 99))
        }
    }

    fun stopContinuousTest() {
        liveTestThreshold.set(0)
        liveHitCounter.set(0)
        _liveTestHit.value = null
    }

    fun reportLiveTestHit(score: Float) {
        val count = liveHitCounter.incrementAndGet()
        _liveTestHit.value = WakeLiveHit(
            count = count,
            score = score,
            timestampMs = elapsedRealtimeSafe(),
        )
    }

    fun createAudioSession(): WakeAudioSession = WakeAudioSession(loadAsset, standardDetectorFactory)

    fun clearActiveSessionState() {
        trialModel = null
        stopContinuousTest()
        recording.getAndSet(null)?.cancel()
    }

    suspend fun releaseAugmentResources() {
        augmentMutex.withLock {
            augmentExtractor?.close()
            augmentExtractor = null
        }
    }

    /**
     * Records one positive wake-word utterance (~3.6s window) and extracts 3 multi-condition
     * ONNX waveform variants off the audio thread, discarding all raw PCM immediately.
     */
    suspend fun recordUtterance(
        timeoutMs: Long = 11_000L,
        startedAtElapsedMs: Long = elapsedRealtimeSafe(),
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        onStart: () -> Unit = {},
    ): EnrolledUtterance {
        val request = CaptureRequest(
            negative = false,
            totalSteps = ENROLL_POSITIVE_STEPS,
            startedAtElapsedMs = startedAtElapsedMs,
            onStart = onStart,
        )
        check(recording.compareAndSet(null, request)) { "Recording already in progress" }
        val captured = try {
            withTimeout(timeoutMs) { request.result.await() }
        } finally {
            recording.compareAndSet(request, null)
        }
        return try {
            val slice = captured.slice16k
            val variants = if (slice != null) {
                withContext(dispatcher) {
                    augmentMutex.withLock {
                        val feat = augmentExtractor ?: SpeechFeatures(loadAsset).also { augmentExtractor = it }
                        WaveformAugmenter.extractVariants(
                            slice16k = slice,
                            warmupBlocks = captured.warmupBlocks,
                            windowBlocks = captured.windowBlocks,
                            features = feat,
                        )
                    }
                }
            } else {
                emptyList()
            }
            EnrolledUtterance(captured.primaryClip, variants)
        } finally {
            captured.zeroPcm()
        }
    }

    /** Records a 4.0-second negative feature clip (normal everyday talk, household sound, or similar phrase). */
    suspend fun recordNegativeClip(
        steps: Int = ENROLL_NEGATIVE_STEPS,
        timeoutMs: Long = 11_000L,
        startedAtElapsedMs: Long = elapsedRealtimeSafe(),
        onStart: () -> Unit = {},
    ): String {
        val request = CaptureRequest(
            negative = true,
            totalSteps = steps,
            startedAtElapsedMs = startedAtElapsedMs,
            onStart = onStart,
        )
        check(recording.compareAndSet(null, request)) { "Recording already in progress" }
        try {
            val captured = withTimeout(timeoutMs) { request.result.await() }
            return captured.primaryClip
        } finally {
            recording.compareAndSet(request, null)
        }
    }

    /** Runs 4-head ensemble training completely on the device. */
    suspend fun trainOnDevice(
        modelNumber: Int,
        newName: String? = null,
        newAliases: Map<Int, String> = emptyMap(),
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        onProgress: (Int) -> Unit = {},
    ): TrainedCandidate {
        if (store.loadFailed) throw IllegalStateException("Wake data unreadable")
        val lib = store.library
        val profile = lib.profile(modelNumber)
        check(lib.canTrain(profile)) { "Model $modelNumber does not have enough training clips" }
        _state.update { snapshotState(modelNumber, 0) }
        try {
            val negBytes = withContext(Dispatchers.IO) { loadAsset("negatives.bin") }
            return WakeTrainer.trainProfile(
                profile = profile,
                householdSounds = lib.householdSounds,
                negativePackBytes = negBytes,
                newName = newName ?: profile.name,
                newAliases = newAliases,
                dispatcher = dispatcher,
            ) { pct ->
                _state.update { prev -> prev.copy(trainingModelNumber = modelNumber, trainingProgress = pct) }
                onProgress(pct)
            }
        } finally {
            _state.update { snapshotState(null, null) }
        }
    }

    fun deviceGuideSection(): String = defaultGuideSection(standardWakeLabel())

    fun commandSpecs(): List<WakeCommandSpec> = commandSpecsFor { this }

    fun isWakeCommand(name: String): Boolean = isWakeCommandName(name)

    fun executeCommand(name: String, params: JSONObject): JSONObject = when (name) {
        "wakeword.status" -> executeStatusCommand()
        "wakeword.set_draft" -> executeSetDraftCommand(params)
        "wakeword.start_enrollment" -> executeStartEnrollmentCommand(params)
        "wakeword.select" -> executeSelectCommand(params)
        "wakeword.set_sensitivity" -> executeSetSensitivityCommand(params)
        "wakeword.rename" -> executeRenameCommand(params)
        "wakeword.remove_member" -> executeRemoveMemberCommand(params)
        else -> throw WakeCommandException("unsupported", "unknown command: $name")
    }

    private fun requireReadableLibrary(): WakeLibrary {
        if (store.loadFailed) {
            throw WakeCommandException("unavailable", "wake-word data could not be read")
        }
        return store.library
    }

    private fun strictIntParam(params: JSONObject, key: String): Int? {
        if (!params.has(key) || params.isNull(key)) return null
        val raw = params.opt(key)
        if (raw is Boolean || raw !is Number) {
            throw WakeCommandException("invalid_params", "$key must be an integer")
        }
        val d = raw.toDouble()
        if (!d.isFinite() || d % 1.0 != 0.0 || d < Int.MIN_VALUE || d > Int.MAX_VALUE) {
            throw WakeCommandException("invalid_params", "$key must be an integer")
        }
        return d.toInt()
    }

    private fun optionalLabel(params: JSONObject, key: String): String? {
        if (!params.has(key) || params.isNull(key)) return null
        val raw = params.opt(key)
        if (raw !is String) {
            throw WakeCommandException("invalid_params", "$key must be a string")
        }
        return try {
            raw.checkedWakeLabel()
        } catch (_: IllegalArgumentException) {
            throw WakeCommandException("invalid_params", "$key must be up to 40 valid characters")
        }
    }

    private fun statusPayload(lib: WakeLibrary): JSONObject {
        val std = standardWakeLabel()
        val custom = lib.primaryProfile
        val active = lib.active
        val draft = _dialogDraft.value
        val out = JSONObject()
            .put("standard_name", std)
            .put("active_mode", if (active != null) "custom" else "standard")
            .put("active_name", active?.let { lib.modelLabel(it.number, std) } ?: std)
            .put("household_sounds", lib.householdSounds.size)
        if (custom != null) {
            out.put(
                "custom",
                JSONObject()
                    .put("name", custom.name)
                    .put("trained", custom.model != null)
                    .put("sensitivity_level", custom.sensitivityLevel)
                    .put("similar_phrases", custom.similarPhrases.size)
                    .put(
                        "members",
                        JSONArray(
                            custom.speakers.map { sp ->
                                JSONObject()
                                    .put("member_number", sp.number)
                                    .put("name", sp.alias.ifBlank { "メンバー${sp.number}" })
                                    .put("clips", sp.clips.size)
                            },
                        ),
                    ),
            )
        } else {
            out.put("custom", JSONObject.NULL)
        }
        if (draft != null) {
            out.put(
                "dialog_draft",
                JSONObject()
                    .put("mode", draft.mode.wireName)
                    .put("wake_name", draft.wakeName)
                    .put("member_name", draft.memberName)
                    .put("detail", draft.detail),
            )
        }
        return out
    }

    private fun executeStatusCommand(): JSONObject = statusPayload(requireReadableLibrary())

    private fun executeSetDraftCommand(params: JSONObject): JSONObject {
        val prev = _dialogDraft.value
        val mode = if (params.has("mode") && !params.isNull("mode")) {
            WakeDialogMode.parse(params.opt("mode") as? String)
                ?: throw WakeCommandException("invalid_params", "mode must be new, add_member, edit, or troubleshoot")
        } else {
            prev?.mode ?: WakeDialogMode.NEW
        }
        val wakeName = optionalLabel(params, "wake_name") ?: prev?.wakeName ?: ""
        val memberName = optionalLabel(params, "member_name") ?: prev?.memberName ?: ""
        val detail = optionalLabel(params, "detail") ?: prev?.detail ?: ""
        val next = WakeDialogDraft(
            mode = mode,
            wakeName = wakeName,
            memberName = memberName,
            detail = detail,
        )
        setDialogDraft(next)
        return JSONObject()
            .put("ok", true)
            .put("mode", next.mode.wireName)
            .put("wake_name", next.wakeName)
            .put("member_name", next.memberName)
            .put("detail", next.detail)
    }

    private fun executeStartEnrollmentCommand(params: JSONObject): JSONObject {
        val lib = requireReadableLibrary()
        val mode = WakeEnrollmentMode.parse(params.opt("mode") as? String)
            ?: throw WakeCommandException("invalid_params", "mode must be new, add_member, or similar_phrase")
        val wakeName = optionalLabel(params, "wake_name").orEmpty().ifBlank {
            _dialogDraft.value?.wakeName.orEmpty().ifBlank { lib.primaryProfile?.name.orEmpty() }
        }
        val memberName = optionalLabel(params, "member_name").orEmpty().ifBlank {
            _dialogDraft.value?.memberName.orEmpty()
        }
        val phrase = optionalLabel(params, "phrase").orEmpty().ifBlank {
            _dialogDraft.value?.detail.orEmpty()
        }
        if ((mode == WakeEnrollmentMode.ADD_MEMBER || mode == WakeEnrollmentMode.SIMILAR_PHRASE) &&
            lib.primaryProfile == null
        ) {
            throw WakeCommandException("not_found", "no custom wake word is configured yet")
        }
        val request = WakeEnrollmentRequest(
            id = nextEnrollmentId.incrementAndGet(),
            mode = mode,
            wakeName = wakeName,
            memberName = memberName,
            phrase = phrase,
        )
        _pendingEnrollment.value = request
        onEnrollmentRequested(request)
        return JSONObject()
            .put("ok", true)
            .put("mode", request.mode.wireName)
            .put("wake_name", request.wakeName)
            .put("member_name", request.memberName)
            .put("phrase", request.phrase)
            .put("next_step", "Say one short closing sentence that local recording is starting, then stop speaking.")
    }

    private fun executeSelectCommand(params: JSONObject): JSONObject {
        val lib = requireReadableLibrary()
        val mode = (params.opt("mode") as? String)?.trim()?.lowercase()
            ?: throw WakeCommandException("invalid_params", "mode must be standard or custom")
        val updated = when (mode) {
            "standard" -> updateLibrary { it.select(null) }
            "custom" -> {
                val target = lib.primaryProfile
                    ?: throw WakeCommandException("not_found", "no custom wake word is configured")
                if (target.model == null) {
                    throw WakeCommandException("untrained", "custom wake word is not trained yet")
                }
                updateLibrary { it.select(target.number) }
            }
            else -> throw WakeCommandException("invalid_params", "mode must be standard or custom")
        }
        return statusPayload(updated)
    }

    private fun executeSetSensitivityCommand(params: JSONObject): JSONObject {
        val lib = requireReadableLibrary()
        val level = strictIntParam(params, "level")
            ?: throw WakeCommandException("invalid_params", "level must be an integer from 1 to 5")
        if (level !in WakeSensitivity.MIN_LEVEL..WakeSensitivity.MAX_LEVEL) {
            throw WakeCommandException("invalid_params", "level must be an integer from 1 to 5")
        }
        val target = lib.primaryProfile
            ?: throw WakeCommandException("not_found", "no custom wake word is configured")
        val updated = updateLibrary { cur ->
            cur.update(target.number) { it.withSensitivityLevel(level) }
        }
        return statusPayload(updated)
    }

    private fun executeRenameCommand(params: JSONObject): JSONObject {
        val lib = requireReadableLibrary()
        val target = lib.primaryProfile
            ?: throw WakeCommandException("not_found", "no custom wake word is configured")
        val newWake = optionalLabel(params, "wake_name")
        val oldMember = optionalLabel(params, "member_name")
        val newMember = optionalLabel(params, "new_member_name")
        if (newWake == null && oldMember == null) {
            throw WakeCommandException("invalid_params", "provide wake_name and/or member_name with new_member_name")
        }
        var updated = lib
        if (newWake != null) {
            if (newWake.isBlank()) throw WakeCommandException("invalid_params", "wake_name must not be blank")
            updated = updateLibrary { it.renameModel(target.number, newWake) }
        }
        if (oldMember != null) {
            if (newMember == null || newMember.isBlank()) {
                throw WakeCommandException("invalid_params", "new_member_name must not be blank")
            }
            val currentProfile = updated.profile(target.number)
            val speaker = currentProfile.speakerByLabelOrNull(oldMember)
                ?: throw WakeCommandException("not_found", "unknown member: $oldMember")
            updated = updateLibrary { it.renameMember(target.number, speaker.number, newMember) }
        }
        return statusPayload(updated)
    }

    private fun executeRemoveMemberCommand(params: JSONObject): JSONObject {
        val lib = requireReadableLibrary()
        val target = lib.primaryProfile
            ?: throw WakeCommandException("not_found", "no custom wake word is configured")
        val memberName = optionalLabel(params, "member_name")
        if (memberName.isNullOrBlank()) {
            throw WakeCommandException("invalid_params", "member_name must not be blank")
        }
        val speaker = target.speakerByLabelOrNull(memberName)
            ?: throw WakeCommandException("not_found", "unknown member: $memberName")
        val updated = updateLibrary { cur ->
            val after = cur.update(target.number) { it.removeSpeaker(speaker.number) }
            if (after.profile(target.number).speakers.isEmpty()) after.removeModel(target.number) else after
        }
        return statusPayload(updated)
            .put("removed_member", memberName)
            .put("needs_retrain", updated.primaryProfile != null)
    }

    override fun close() {
        clearActiveSessionState()
        augmentExtractor?.close()
        augmentExtractor = null
    }

    companion object {
        private val COMMAND_NAMES = setOf(
            "wakeword.status",
            "wakeword.set_draft",
            "wakeword.start_enrollment",
            "wakeword.select",
            "wakeword.set_sensitivity",
            "wakeword.rename",
            "wakeword.remove_member",
        )

        fun isWakeCommandName(name: String): Boolean = name in COMMAND_NAMES

        fun defaultGuideSection(standardLabel: String = "Hey Muse"): String =
            "- Custom on-device wake word alongside \"$standardLabel\": use `wakeword.status`, `wakeword.set_draft`, `wakeword.start_enrollment`, `wakeword.select`, `wakeword.set_sensitivity` (1=fewest false triggers to 5=most responsive), `wakeword.rename`, and `wakeword.remove_member`.\n" +
                "- Wake-word setup rule: ask strictly ONE question per turn (never ask two items at once). " +
                "For a new wake word: (1) if unknown, ask only for the desired wake word (recommend 4-7 characters); " +
                "(2) once answered, immediately call `wakeword.set_draft` with `mode=new` and `wake_name` so it appears on screen, then ask only for the first speaker's name (in Japanese: 「最初に声を登録する人のお名前を教えてください」); " +
                "(3) once answered, call `wakeword.set_draft` with both `wake_name` and `member_name`, confirm briefly, and on agreement call `wakeword.start_enrollment(mode=new)`.\n" +
                "- For adding a family member: ask only for the person's name (「声を登録する人のお名前を教えてください」), call `wakeword.set_draft(mode=add_member)`, then `wakeword.start_enrollment(mode=add_member)`. " +
                "For false triggers or misses: offer sensitivity 1-5 (`wakeword.set_sensitivity`) or recording the confusing word for 4s (`wakeword.start_enrollment(mode=similar_phrase, phrase=...)`). " +
                "After `wakeword.start_enrollment`, say one brief closing sentence that local recording is starting, then stop speaking."

        fun commandSpecsFor(engineProvider: () -> WakeEngine): List<WakeCommandSpec> = listOf(
            WakeCommandSpec(
                name = "wakeword.status",
                description = "Inspect active wake word, custom wake word name, 1-5 sensitivity level, enrolled family members, and any active setup draft.",
            ) { params -> engineProvider().executeCommand("wakeword.status", params) },
            WakeCommandSpec(
                name = "wakeword.set_draft",
                description = "Display confirmed wake word and/or speaker name on the Echo Show 5 screen immediately during setup dialogue.",
                optional = mapOf(
                    "mode" to WakeCommandParam(WakeParamType.STRING, "One of: new, add_member, edit, troubleshoot."),
                    "wake_name" to WakeCommandParam(WakeParamType.STRING, "Confirmed custom wake word label (up to 40 chars)."),
                    "member_name" to WakeCommandParam(WakeParamType.STRING, "Confirmed person's name whose voice will be enrolled."),
                    "detail" to WakeCommandParam(WakeParamType.STRING, "Optional short note (e.g. confusing word for troubleshoot)."),
                ),
            ) { params -> engineProvider().executeCommand("wakeword.set_draft", params) },
            WakeCommandSpec(
                name = "wakeword.start_enrollment",
                description = "End the voice call cleanly after one closing sentence and open local on-device hands-free recording.",
                required = mapOf(
                    "mode" to WakeCommandParam(WakeParamType.STRING, "One of: new, add_member, similar_phrase."),
                ),
                optional = mapOf(
                    "wake_name" to WakeCommandParam(WakeParamType.STRING, "Custom wake word name (for mode=new)."),
                    "member_name" to WakeCommandParam(WakeParamType.STRING, "Speaker name (for mode=new or add_member)."),
                    "phrase" to WakeCommandParam(WakeParamType.STRING, "Confusing phrase to reject (for mode=similar_phrase)."),
                ),
            ) { params -> engineProvider().executeCommand("wakeword.start_enrollment", params) },
            WakeCommandSpec(
                name = "wakeword.select",
                description = "Switch active wake word between standard (Hey Muse) and custom.",
                required = mapOf(
                    "mode" to WakeCommandParam(WakeParamType.STRING, "Either 'standard' or 'custom'."),
                ),
            ) { params -> engineProvider().executeCommand("wakeword.select", params) },
            WakeCommandSpec(
                name = "wakeword.set_sensitivity",
                description = "Set custom wake-word responsiveness from 1 (fewest false triggers) to 5 (most responsive; 3 is standard).",
                required = mapOf(
                    "level" to WakeCommandParam(WakeParamType.INTEGER, "Integer from 1 to 5."),
                ),
            ) { params -> engineProvider().executeCommand("wakeword.set_sensitivity", params) },
            WakeCommandSpec(
                name = "wakeword.rename",
                description = "Rename the custom wake word label and/or a family member's name.",
                optional = mapOf(
                    "wake_name" to WakeCommandParam(WakeParamType.STRING, "New custom wake word display label."),
                    "member_name" to WakeCommandParam(WakeParamType.STRING, "Existing family member name to rename."),
                    "new_member_name" to WakeCommandParam(WakeParamType.STRING, "New name for member_name."),
                ),
            ) { params -> engineProvider().executeCommand("wakeword.rename", params) },
            WakeCommandSpec(
                name = "wakeword.remove_member",
                description = "Remove an enrolled family member by name.",
                required = mapOf(
                    "member_name" to WakeCommandParam(WakeParamType.STRING, "Family member name from wakeword.status."),
                ),
            ) { params -> engineProvider().executeCommand("wakeword.remove_member", params) },
        )

        private fun elapsedRealtimeSafe(): Long = try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            0L
        }
    }
}
