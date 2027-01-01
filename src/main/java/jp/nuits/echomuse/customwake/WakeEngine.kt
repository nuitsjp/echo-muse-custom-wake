package jp.nuits.echomuse.customwake

import android.content.Context
import android.os.SystemClock
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import java.io.Closeable
import java.io.File
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock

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
 */
class CustomWakeAudioSession internal constructor(
    private val engine: WakeEngine,
    private val assetLoader: WakeAssetLoader,
) : Closeable {
    private var extractor: SpeechFeatures? = null
    private var vadGate: SileroVadGate? = null
    private var scorer: EnsembleScorer? = null
    private var currentModel: CustomWakeModel? = null
    private var currentCapture: CaptureRequest? = null
    private var threshold = 0f
    private var suppressed = false
    private var lastLiveHitMs = 0L
    private var lastLiveCutoff = 0
    private var vadCooldownBlocks = 0
    internal var vadEnabled: Boolean = true

    // Pre-allocated state & non-allocating block consumers for steady-state standby / live-test inference
    private var pendingCaptureReq: CaptureRequest? = null
    private var pendingCaptureReady = false
    private var pendingActiveScorer: EnsembleScorer? = null
    private var pendingCutoffFloat = 0f
    private var pendingDetected = false

    private val captureConsumer = BlockFeatureConsumer { features, energy, block16k ->
        if (pendingCaptureReady) pendingCaptureReq?.append(features, energy, block16k)
    }

    private val scoreConsumer = BlockFeatureConsumer { features, _, _ ->
        val sc = pendingActiveScorer
        val exceeded = !suppressed && sc != null && sc.append(features) > pendingCutoffFloat
        if (vadCooldownBlocks > 0) {
            vadCooldownBlocks--
            return@BlockFeatureConsumer
        }
        if (exceeded && !pendingDetected) {
            if (!vadEnabled) {
                pendingDetected = true
            } else {
                val ext = extractor
                if (ext != null) {
                    val summary = ensureVadGate().verifyRing(
                        ring = ext.pcm16kRing,
                        writePos = ext.pcm16kRingWritePos,
                        filledSamples = ext.pcm16kRingFilled,
                    )
                    if (summary.isSpeech) {
                        pendingDetected = true
                    } else {
                        vadCooldownBlocks = summary.cooldownBlocks
                    }
                }
            }
        }
    }

    internal fun currentExtractorForTest(): SpeechFeatures? = extractor
    internal fun currentVadGateForTest(): SileroVadGate? = vadGate

    fun setSuppressed(suppressed: Boolean) {
        this.suppressed = suppressed
        if (suppressed) scorer?.resetWindow()
    }

    fun selectModel(model: CustomWakeModel?, thresholdPercent: Int) {
        threshold = thresholdPercent.coerceIn(5, 99) / 100f
        if (currentModel !== model) {
            currentModel = model
            scorer = model?.let(::EnsembleScorer)
            if (model != null) {
                ensureExtractor().reset()
            }
        }
        if (model == null && !engine.isSessionActive) {
            closeExtractor()
        }
    }

    fun resetWindow(thresholdPercent: Int) {
        threshold = thresholdPercent.coerceIn(5, 99) / 100f
        vadCooldownBlocks = 0
        scorer?.resetWindow()
    }

    fun reset() {
        extractor?.reset()
        scorer?.resetAll()
        currentCapture = null
        lastLiveCutoff = 0
        vadCooldownBlocks = 0
    }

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
            pendingCaptureReq = capture
            pendingCaptureReady = capture.startedAtElapsedMs == 0L ||
                (captureEndElapsedMs != null && captureStartElapsedMs >= capture.startedAtElapsedMs + ENROLL_SETTLE_MS)
            ensureExtractor().feedPcmBorrowing(
                nativePcm = nativePcm,
                nativeSampleRate = nativeSampleRate,
                pcm24k = pcm24k,
                allowSilenceSkip = false,
                consumer = captureConsumer,
            )
            pendingCaptureReq = null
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
            pendingActiveScorer = activeScorer
            pendingCutoffFloat = cutoffFloat
            pendingDetected = false
            ensureExtractor().feedPcmBorrowing(
                nativePcm = nativePcm,
                nativeSampleRate = nativeSampleRate,
                pcm24k = pcm24k,
                allowSilenceSkip = false,
                consumer = scoreConsumer,
            )
            val hit = pendingDetected
            pendingActiveScorer = null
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
        pendingActiveScorer = activeScorer
        pendingCutoffFloat = threshold
        pendingDetected = false
        ensureExtractor().feedPcmBorrowing(
            nativePcm = nativePcm,
            nativeSampleRate = nativeSampleRate,
            pcm24k = pcm24k,
            allowSilenceSkip = true,
            consumer = scoreConsumer,
        )
        val detected = pendingDetected
        pendingActiveScorer = null
        return WakeDetectionResult(
            detected = detected,
            decisionScore = activeScorer.score,
            peakScore = activeScorer.peak,
        )
    }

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
            pendingCaptureReq = capture
            pendingCaptureReady = capture.startedAtElapsedMs == 0L ||
                (captureEndElapsedMs != null && captureStartElapsedMs >= capture.startedAtElapsedMs + ENROLL_SETTLE_MS)
            ensureExtractor().feedWithBlockBorrowing(
                samples = pcm,
                frames = size,
                allowSilenceSkip = false,
                consumer = captureConsumer,
            )
            pendingCaptureReq = null
            return WakeDetectionResult()
        }
        val standbyModel = currentModel ?: return WakeDetectionResult()
        val activeScorer = ensureScorerFor(standbyModel)
        pendingActiveScorer = activeScorer
        pendingCutoffFloat = threshold
        pendingDetected = false
        ensureExtractor().feedWithBlockBorrowing(
            samples = pcm,
            frames = size,
            allowSilenceSkip = true,
            consumer = scoreConsumer,
        )
        val detected = pendingDetected
        pendingActiveScorer = null
        return WakeDetectionResult(
            detected = detected,
            decisionScore = activeScorer.score,
            peakScore = activeScorer.peak,
        )
    }

    private fun ensureExtractor(): SpeechFeatures =
        extractor ?: SpeechFeatures(assetLoader::load).also { extractor = it }

    private fun ensureVadGate(): SileroVadGate =
        vadGate ?: SileroVadGate(assetLoader::load).also { vadGate = it }

    private fun ensureScorerFor(model: CustomWakeModel): EnsembleScorer {
        val existing = scorer
        if (existing != null && existing.model === model) return existing
        ensureExtractor().reset()
        vadCooldownBlocks = 0
        return EnsembleScorer(model).also { scorer = it }
    }

    private fun closeExtractor() {
        vadGate?.close()
        vadGate = null
        extractor?.close()
        extractor = null
        vadCooldownBlocks = 0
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
 * Headless on-device custom wake-word engine.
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

    private val augmentLock = ReentrantLock()
    private var augmentExtractor: SpeechFeatures? = null
    private var augmentVadGate: SileroVadGate? = null

    private val _state = MutableStateFlow(snapshotState())
    val state: StateFlow<WakeEngineState> = _state.asStateFlow()

    private val _liveTestHit = MutableStateFlow<WakeLiveHit?>(null)
    val liveTestHit: StateFlow<WakeLiveHit?> = _liveTestHit.asStateFlow()

    val isCaptureActive: Boolean get() = recordingRef.get() != null
    val isLiveTestActive: Boolean get() = liveTestRef.get() != null
    val isSessionActive: Boolean get() = isCaptureActive || isLiveTestActive

    internal val hasActiveAugmentExtractor: Boolean
        get() = augmentLock.withLock { augmentExtractor != null || augmentVadGate != null }

    internal fun activeCapture(): CaptureRequest? = recordingRef.get()
    internal fun activeLiveTest(): LiveTestConfig? = liveTestRef.get()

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

    internal fun closeAugmentExtractorSync() {
        augmentLock.withLock {
            augmentVadGate?.close()
            augmentVadGate = null
            augmentExtractor?.close()
            augmentExtractor = null
        }
    }

    suspend fun releaseAugmentResources(dispatcher: CoroutineDispatcher = Dispatchers.IO) {
        withContext(dispatcher) { closeAugmentExtractorSync() }
    }

    suspend fun recordUtterance(
        timeoutMs: Long = 11_000L,
        startedAtElapsedMs: Long = elapsedRealtimeSafe(),
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        onStart: () -> Unit = {},
    ): EnrolledUtterance = recordUtteranceInternal(
        timeoutMs = timeoutMs,
        startedAtElapsedMs = startedAtElapsedMs,
        dispatcher = dispatcher,
        requireSpeechVad = true,
        onStart = onStart,
    )

    internal suspend fun recordUtteranceInternal(
        timeoutMs: Long = 11_000L,
        startedAtElapsedMs: Long = elapsedRealtimeSafe(),
        dispatcher: CoroutineDispatcher = Dispatchers.Default,
        requireSpeechVad: Boolean = true,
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
                    augmentLock.withLock {
                        if (requireSpeechVad) {
                            val vad = augmentVadGate ?: SileroVadGate(assetLoader::load).also { augmentVadGate = it }
                            if (!vad.hasSpeechInSlice(slice)) {
                                throw UtteranceNotDetectedException("No human speech detected during enrollment")
                            }
                        }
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
        // Free duplicate enrollment ONNX sessions immediately before allocating C++ training memory.
        closeAugmentExtractorSync()
        _state.update { snapshotState(modelNumber, 0) }
        try {
            val negPack = withContext(Dispatchers.IO) { NegativePack.cachedOrLoad(assetLoader) }
            return WakeTrainer.trainProfileWithPack(
                profile = profile,
                householdSounds = lib.householdSounds,
                negPack = negPack,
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

    fun updateLibrary(change: (WakeLibrary) -> WakeLibrary): WakeLibrary {
        val updated = store.update(change)
        refreshState()
        onLibraryChanged()
        return updated
    }

    fun commitNewProfile(
        name: String,
        draft: SpeakerDraft,
        newHouseholdSounds: List<String> = emptyList(),
        replaceExisting: Boolean = false,
    ): WakeProfile {
        closeAugmentExtractorSync()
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

    fun commitAddedSpeaker(
        modelNumber: Int,
        draft: SpeakerDraft,
        newHouseholdSounds: List<String> = emptyList(),
    ): WakeProfile {
        closeAugmentExtractorSync()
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
        select: Boolean = true,
    ): WakeLibrary = updateLibrary { it.applyCandidate(candidate, cutoff, sensitivityLevel, select = select) }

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
        closeAugmentExtractorSync()
    }

    companion object {
        val REQUIRED_ASSETS: List<String> = listOf(
            "melspectrogram.onnx",
            "embedding_model.onnx",
            "negatives.bin",
            SILERO_VAD_ASSET,
        )
    }
}
