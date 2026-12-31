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
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference

/**
 * Loads required wake-word asset files (`melspectrogram.onnx`, `embedding_model.onnx`, `negatives.bin`).
 */
fun interface WakeAssetLoader {
    fun load(name: String): ByteArray
}

/** Live hit notification during continuous wake-word testing. */
data class WakeLiveHit(
    val count: Int,
    val score: Float,
    val timestampMs: Long,
)

/** Result of feeding one audio frame into [CustomWakeAudioSession]. */
data class WakeDetectionResult(
    val detected: Boolean = false,
    val decisionScore: Float = 0f,
    val peakScore: Float = 0f,
)

/** Immutable snapshot of the custom wake-word engine's persisted and training state. */
data class WakeEngineState(
    val loadFailed: Boolean = false,
    val library: WakeLibrary? = null,
    val activeProfile: WakeProfile? = null,
    val trainingModelNumber: Int? = null,
    val trainingProgress: Int? = null,
)

private fun elapsedRealtimeSafe(): Long = try {
    SystemClock.elapsedRealtime()
} catch (_: Throwable) {
    0L
}

internal data class LiveTestConfig(
    val model: CustomWakeModel,
    val threshold: Int,
)

/**
 * Single audio-thread session for custom wake-word feature extraction, enrollment capture,
 * continuous live testing, and standby inference.
 *
 * Host applications feed captured PCM frames on their audio thread without accessing internal
 * capture or live-test synchronization primitives directly.
 */
class CustomWakeAudioSession internal constructor(
    private val engine: WakeEngine,
    private val assetLoader: WakeAssetLoader,
) : Closeable {
    private var extractor: SpeechFeatures? = null
    private var scorer: EnsembleScorer? = null
    private var currentModel: CustomWakeModel? = null
    private var currentCapture: CaptureRequest? = null
    private var threshold = 0f
    private var suppressed = false
    private var lastLiveHitMs = 0L
    private var lastLiveCutoff = 0

    fun setSuppressed(suppressed: Boolean) {
        this.suppressed = suppressed
        if (suppressed) scorer?.resetWindow()
    }

    /**
     * Selects the active custom model for standby detection (or `null` when custom standby is idle).
     * Active enrollment capture and live testing started via [WakeEngine] automatically take precedence.
     */
    fun selectModel(model: CustomWakeModel?, thresholdPercent: Int) {
        threshold = thresholdPercent.coerceIn(5, 99) / 100f
        if (currentModel !== model) {
            currentModel = model
            scorer = model?.let(::EnsembleScorer)
            if (model != null) {
                ensureExtractor().reset()
            } else if (!engine.isSessionActive) {
                closeExtractor()
            }
        }
    }

    fun resetWindow(thresholdPercent: Int) {
        threshold = thresholdPercent.coerceIn(5, 99) / 100f
        scorer?.resetWindow()
    }

    fun reset() {
        extractor?.reset()
        scorer?.resetAll()
        currentCapture = null
        lastLiveCutoff = 0
    }

    /**
     * Feeds one captured PCM chunk (preferring native 16 kHz PCM when available, otherwise 24 kHz PCM)
     * into enrollment capture, live continuous test, or standby wake-word inference.
     */
    fun feedPcm(
        nativePcm: ByteArray,
        nativeSampleRate: Int,
        pcm24k: ByteArray,
        captureStartElapsedMs: Long = 0L,
        captureEndElapsedMs: Long? = null,
        nowElapsedMs: Long = elapsedRealtimeSafe(),
    ): WakeDetectionResult {
        val capture = engine.activeCapture()
        if (capture != null) {
            if (currentCapture !== capture) {
                currentCapture = capture
                ensureExtractor().reset()
            }
            val ready = capture.startedAtElapsedMs == 0L ||
                (captureEndElapsedMs != null && captureStartElapsedMs >= capture.startedAtElapsedMs + ENROLL_SETTLE_MS)
            ensureExtractor().feedPcmWithBlock(nativePcm, nativeSampleRate, pcm24k) { features, energy, block16k ->
                if (ready) capture.append(features, energy, block16k)
            }
            return WakeDetectionResult()
        }
        if (currentCapture != null) {
            currentCapture = null
            extractor?.reset()
            scorer?.resetAll()
        }

        val liveTest = engine.activeLiveTest()
        if (liveTest != null) {
            val activeScorer = ensureScorerFor(liveTest.model)
            val cutoff = liveTest.threshold.coerceIn(5, 99)
            val cutoffFloat = cutoff / 100f
            if (lastLiveCutoff != cutoff) {
                activeScorer.resetWindow()
                lastLiveCutoff = cutoff
            }
            var hit = false
            ensureExtractor().feedPcmWithBlock(nativePcm, nativeSampleRate, pcm24k) { features, _, _ ->
                if (!suppressed && activeScorer.append(features) > cutoffFloat) {
                    hit = true
                }
            }
            val decision = activeScorer.score
            val peak = activeScorer.peak
            if (hit && nowElapsedMs - lastLiveHitMs >= LIVE_TEST_DEBOUNCE_MS) {
                lastLiveHitMs = nowElapsedMs
                engine.emitLiveTestHit(decision, nowElapsedMs)
                activeScorer.resetWindow()
            }
            return WakeDetectionResult(detected = hit, decisionScore = decision, peakScore = peak)
        }
        lastLiveCutoff = 0

        val standbyModel = currentModel ?: return WakeDetectionResult()
        val activeScorer = ensureScorerFor(standbyModel)
        var detected = false
        ensureExtractor().feedPcmWithBlock(nativePcm, nativeSampleRate, pcm24k) { features, _, _ ->
            if (!suppressed && activeScorer.append(features) > threshold) {
                detected = true
            }
        }
        return WakeDetectionResult(
            detected = detected,
            decisionScore = activeScorer.score,
            peakScore = activeScorer.peak,
        )
    }

    /** Convenience overload for 24 kHz 16-bit PCM short arrays. */
    fun feed24k(
        pcm: ShortArray,
        size: Int,
        captureStartElapsedMs: Long = 0L,
        captureEndElapsedMs: Long? = null,
        nowElapsedMs: Long = elapsedRealtimeSafe(),
    ): WakeDetectionResult {
        val capture = engine.activeCapture()
        if (capture != null) {
            if (currentCapture !== capture) {
                currentCapture = capture
                ensureExtractor().reset()
            }
            val ready = capture.startedAtElapsedMs == 0L ||
                (captureEndElapsedMs != null && captureStartElapsedMs >= capture.startedAtElapsedMs + ENROLL_SETTLE_MS)
            ensureExtractor().feedWithBlock(pcm, size) { features, energy, block16k ->
                if (ready) capture.append(features, energy, block16k)
            }
            return WakeDetectionResult()
        }
        val standbyModel = currentModel ?: return WakeDetectionResult()
        val activeScorer = ensureScorerFor(standbyModel)
        var detected = false
        ensureExtractor().feedWithBlock(pcm, size) { features, _, _ ->
            if (!suppressed && activeScorer.append(features) > threshold) {
                detected = true
            }
        }
        return WakeDetectionResult(
            detected = detected,
            decisionScore = activeScorer.score,
            peakScore = activeScorer.peak,
        )
    }

    private fun ensureExtractor(): SpeechFeatures =
        extractor ?: SpeechFeatures(assetLoader::load).also { extractor = it }

    private fun ensureScorerFor(model: CustomWakeModel): EnsembleScorer {
        val existing = scorer
        if (existing != null && existing.model === model) return existing
        ensureExtractor().reset()
        return EnsembleScorer(model).also { scorer = it }
    }

    private fun closeExtractor() {
        extractor?.close()
        extractor = null
    }

    override fun close() {
        closeExtractor()
        scorer = null
        currentModel = null
        currentCapture = null
    }

    companion object {
        private const val LIVE_TEST_DEBOUNCE_MS = 1_400L
    }
}

/**
 * Headless on-device custom wake-word engine:
 * - ONNX speech feature extraction & streaming inference ([CustomWakeAudioSession])
 * - Memory-only utterance capture & multi-condition waveform augmentation
 * - C++17 ARM NEON 4-head ensemble training against bundled negative speech/noise embeddings
 * - Transaction-safe profile persistence ([WakeStore]) with zero UI or chat-protocol coupling
 */
class WakeEngine(
    val store: WakeStore,
    private val assetLoader: WakeAssetLoader,
    private val onLibraryChanged: () -> Unit = {},
) : Closeable {

    constructor(
        context: Context,
        file: File = File(context.applicationContext.noBackupFilesDir, "family-wake.json"),
        assetSubdir: String = "wake",
        onLibraryChanged: () -> Unit = {},
    ) : this(
        store = WakeStore(file),
        assetLoader = WakeAssetLoader { name ->
            context.applicationContext.assets.open("$assetSubdir/$name").use { it.readBytes() }
        },
        onLibraryChanged = onLibraryChanged,
    )

    private val recordingRef = AtomicReference<CaptureRequest?>()
    private val liveTestRef = AtomicReference<LiveTestConfig?>()
    private val liveHitCounter = AtomicInteger(0)

    private val augmentMutex = Mutex()
    private var augmentExtractor: SpeechFeatures? = null

    private val _state = MutableStateFlow(snapshotState())
    val state: StateFlow<WakeEngineState> = _state.asStateFlow()

    private val _liveTestHit = MutableStateFlow<WakeLiveHit?>(null)
    val liveTestHit: StateFlow<WakeLiveHit?> = _liveTestHit.asStateFlow()

    val isCaptureActive: Boolean get() = recordingRef.get() != null
    val isLiveTestActive: Boolean get() = liveTestRef.get() != null
    val isSessionActive: Boolean get() = isCaptureActive || isLiveTestActive

    internal fun activeCapture(): CaptureRequest? = recordingRef.get()
    internal fun activeLiveTest(): LiveTestConfig? = liveTestRef.get()

    /**
     * Fails fast if any required wake-word asset (`melspectrogram.onnx`, `embedding_model.onnx`,
     * `negatives.bin`) is missing or unreadable from the configured [WakeAssetLoader].
     */
    fun verifyRequiredAssets() {
        for (name in REQUIRED_ASSETS) {
            val bytes = try {
                assetLoader.load(name)
            } catch (e: Exception) {
                throw IllegalStateException("Missing required custom wake-word asset: $name", e)
            }
            check(bytes.isNotEmpty()) { "Empty custom wake-word asset: $name" }
        }
    }

    private fun snapshotState(trainingModel: Int? = null, progress: Int? = null): WakeEngineState {
        if (store.loadFailed) return WakeEngineState(loadFailed = true)
        val lib = store.library
        return WakeEngineState(
            loadFailed = false,
            library = lib,
            activeProfile = lib.active,
            trainingModelNumber = trainingModel,
            trainingProgress = progress,
        )
    }

    fun refreshState() {
        _state.update { prev -> snapshotState(prev.trainingModelNumber, prev.trainingProgress) }
    }

    fun createAudioSession(): CustomWakeAudioSession = CustomWakeAudioSession(this, assetLoader)

    fun startLiveTest(model: CustomWakeModel, thresholdPercent: Int) {
        liveHitCounter.set(0)
        _liveTestHit.value = null
        liveTestRef.set(LiveTestConfig(model, thresholdPercent.coerceIn(5, 99)))
    }

    fun updateLiveTestThreshold(thresholdPercent: Int) {
        val current = liveTestRef.get() ?: return
        liveHitCounter.set(0)
        _liveTestHit.value = null
        liveTestRef.set(current.copy(threshold = thresholdPercent.coerceIn(5, 99)))
    }

    fun stopLiveTest() {
        liveTestRef.set(null)
        liveHitCounter.set(0)
        _liveTestHit.value = null
    }

    fun cancelActiveCapture(cause: Throwable? = null) {
        recordingRef.getAndSet(null)?.cancel(cause)
    }

    fun clearActiveSessionState() {
        stopLiveTest()
        cancelActiveCapture()
    }

    internal fun emitLiveTestHit(score: Float, timestampMs: Long) {
        val count = liveHitCounter.incrementAndGet()
        _liveTestHit.value = WakeLiveHit(count = count, score = score, timestampMs = timestampMs)
    }

    suspend fun releaseAugmentResources() {
        augmentMutex.withLock {
            augmentExtractor?.close()
            augmentExtractor = null
        }
    }

    /**
     * Records one positive wake-word utterance (~3.6s window) and extracts 3 multi-condition
     * ONNX waveform variants off the audio thread, zeroing all raw PCM immediately.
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
        check(recordingRef.compareAndSet(null, request)) { "Recording already in progress" }
        val captured = try {
            withTimeout(timeoutMs) { request.result.await() }
        } finally {
            recordingRef.compareAndSet(request, null)
        }
        return try {
            val slice = captured.slice16k
            val variants = if (slice != null) {
                withContext(dispatcher) {
                    augmentMutex.withLock {
                        val feat = augmentExtractor ?: SpeechFeatures(assetLoader::load).also { augmentExtractor = it }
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

    /** Records a 4.0-second negative feature clip (everyday talk, household sound, or similar phrase). */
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
        check(recordingRef.compareAndSet(null, request)) { "Recording already in progress" }
        try {
            val captured = withTimeout(timeoutMs) { request.result.await() }
            return captured.primaryClip
        } finally {
            recordingRef.compareAndSet(request, null)
        }
    }

    /** Runs C++17 ARM NEON (with pure-Kotlin JVM fallback) 4-head ensemble training on device. */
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
            val negBytes = withContext(Dispatchers.IO) { assetLoader.load("negatives.bin") }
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

    // -------------------------------------------------------------------------
    // Typed, Transaction-Safe Persistence Operations
    // -------------------------------------------------------------------------

    fun updateLibrary(change: (WakeLibrary) -> WakeLibrary): WakeLibrary {
        val updated = store.update(change)
        refreshState()
        onLibraryChanged()
        return updated
    }

    /**
     * Atomically creates a new profile populated with [draft] (and any newly recorded
     * [newHouseholdSounds]). Because nothing is written until enrollment finishes, cancelling
     * mid-enrollment preserves any existing profiles completely untouched.
     */
    fun commitNewProfile(
        name: String,
        draft: SpeakerDraft,
        newHouseholdSounds: List<String> = emptyList(),
        replaceExisting: Boolean = false,
    ): WakeProfile {
        var createdNumber = 0
        val updated = updateLibrary { lib ->
            val withSounds = lib.appendHouseholdSounds(newHouseholdSounds)
            val base = if (replaceExisting) withSounds.clearCustomProfiles() else withSounds
            val modelNum = base.nextModel
            createdNumber = modelNum
            base.addModel(name).update(modelNum) { profile ->
                profile.addSpeaker(draft)
            }
        }
        return updated.profile(createdNumber)
    }

    /**
     * Atomically appends [draft] (and any newly recorded [newHouseholdSounds]) to an existing
     * profile. Cancelling mid-enrollment leaves zero empty speaker stubs behind.
     */
    fun commitAddedSpeaker(
        modelNumber: Int,
        draft: SpeakerDraft,
        newHouseholdSounds: List<String> = emptyList(),
    ): WakeProfile {
        val updated = updateLibrary { lib ->
            lib.appendHouseholdSounds(newHouseholdSounds)
                .update(modelNumber) { profile -> profile.addSpeaker(draft) }
        }
        return updated.profile(modelNumber)
    }

    fun appendHouseholdSounds(clips: List<String>): WakeLibrary =
        updateLibrary { it.appendHouseholdSounds(clips) }

    fun appendSimilarPhrase(modelNumber: Int, clip: String): WakeLibrary =
        updateLibrary { lib ->
            lib.update(modelNumber) { p ->
                p.copy(similarPhrases = (p.similarPhrases + clip).takeLast(MAX_NEGATIVE_CLIPS))
            }
        }

    fun applyTrainedCandidate(
        candidate: TrainedCandidate,
        cutoff: Int,
        sensitivityLevel: Int = WakeSensitivity.levelForThreshold(candidate.evaluation.recommendedThreshold, cutoff),
    ): WakeLibrary = updateLibrary { it.applyCandidate(candidate, cutoff, sensitivityLevel) }

    fun selectProfile(modelNumber: Int?): WakeLibrary = updateLibrary { it.select(modelNumber) }

    fun setSensitivityLevel(modelNumber: Int, level: Int): WakeLibrary =
        updateLibrary { lib -> lib.update(modelNumber) { it.withSensitivityLevel(level) } }

    fun renameProfile(modelNumber: Int, newName: String): WakeLibrary =
        updateLibrary { it.renameModel(modelNumber, newName) }

    fun renameSpeaker(modelNumber: Int, memberNumber: Int, newAlias: String): WakeLibrary =
        updateLibrary { it.renameMember(modelNumber, memberNumber, newAlias) }

    fun removeSpeaker(modelNumber: Int, memberNumber: Int, removeEmptyProfile: Boolean = true): WakeLibrary =
        updateLibrary { lib ->
            val after = lib.update(modelNumber) { it.removeSpeaker(memberNumber) }
            if (removeEmptyProfile && after.profile(modelNumber).speakers.isEmpty()) {
                after.removeModel(modelNumber)
            } else {
                after
            }
        }

    fun deleteProfile(modelNumber: Int): WakeLibrary = updateLibrary { it.removeModel(modelNumber) }

    fun clearAllProfiles(): WakeLibrary = updateLibrary { WakeLibrary() }

    fun resetUnreadableLibrary(): WakeLibrary {
        val fresh = store.resetUnreadable()
        refreshState()
        onLibraryChanged()
        return fresh
    }

    override fun close() {
        clearActiveSessionState()
        augmentExtractor?.close()
        augmentExtractor = null
    }

    companion object {
        val REQUIRED_ASSETS: List<String> = listOf(
            "melspectrogram.onnx",
            "embedding_model.onnx",
            "negatives.bin",
        )
    }
}
