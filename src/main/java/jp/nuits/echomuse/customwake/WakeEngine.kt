package jp.nuits.echomuse.customwake

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeout
import java.io.Closeable
import java.io.File
import java.util.concurrent.Callable
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.Future
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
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
    @Volatile
    private var vadGate: SileroVadGate? = null
    private var vadExecutor: ExecutorService? = null
    private var vadSessionCancelled = AtomicBoolean(false)
    private var specRingCopy: ShortArray? = null
    private var speculativeFuture: Future<VadWindowSummary>? = null
    private var speculativeBlockSeq: Long = -1L
    private var blockSeq: Long = 0L
    internal var speculativeVadHitCount: Long = 0L
        private set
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
    private var pendingSuppressDetection = false
    private var pendingDetected = false

    private val captureConsumer = BlockFeatureConsumer { features, energy, block16k ->
        if (pendingCaptureReady) pendingCaptureReq?.append(features, energy, block16k)
    }

    private val scoreConsumer = BlockFeatureConsumer { features, _, _ ->
        val sc = pendingActiveScorer
        // Always advance the 16-step sliding window in real time so suppression/debounce never freezes old peaks.
        val score = sc?.append(features) ?: 0f
        val raw = sc?.latestRaw ?: 0f
        val seq = ++blockSeq
        val active = !suppressed && !pendingSuppressDetection && sc != null
        if (vadCooldownBlocks > 0) {
            vadCooldownBlocks--
            invalidateSpeculativeVad()
            return@BlockFeatureConsumer
        }
        if (active && score > pendingCutoffFloat && !pendingDetected) {
            if (!vadEnabled) {
                pendingDetected = true
            } else {
                val ext = extractor
                if (ext != null) {
                    val summary = resolveVadForCurrentBlock(ext, seq)
                    if (summary.isSpeech) {
                        pendingDetected = true
                    } else {
                        vadCooldownBlocks = summary.cooldownBlocks
                    }
                }
            }
            return@BlockFeatureConsumer
        }
        if (active && vadEnabled && raw > pendingCutoffFloat && !pendingDetected) {
            val ext = extractor
            if (ext != null) {
                scheduleSpeculativeVad(ext, seq)
            }
        }
    }

    internal fun currentExtractorForTest(): SpeechFeatures? = extractor
    internal fun currentVadGateForTest(): SileroVadGate? = vadGate

    private fun invalidateSpeculativeVad() {
        // Keep speculativeFuture reference so scheduleSpeculativeVad / resolveVadForCurrentBlock
        // never overwrite specRingCopy while an in-flight worker is still reading it.
        speculativeBlockSeq = -1L
    }

    fun setSuppressed(suppressed: Boolean) {
        this.suppressed = suppressed
        if (suppressed) {
            scorer?.resetWindow()
            vadCooldownBlocks = 0
            invalidateSpeculativeVad()
        }
    }

    fun selectModel(model: CustomWakeModel?, thresholdPercent: Int) {
        threshold = thresholdPercent.coerceIn(5, 99) / 100f
        if (currentModel !== model) {
            currentModel = model
            scorer = model?.let(::EnsembleScorer)
            invalidateSpeculativeVad()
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
        invalidateSpeculativeVad()
        scorer?.resetWindow()
    }

    fun reset() {
        extractor?.reset()
        scorer?.resetAll()
        currentCapture = null
        lastLiveHitMs = 0L
        lastLiveCutoff = 0
        vadCooldownBlocks = 0
        invalidateSpeculativeVad()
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
            val inLiveDebounce = lastLiveHitMs > 0L && nowElapsedMs - lastLiveHitMs < LIVE_TEST_DEBOUNCE_MS
            pendingActiveScorer = activeScorer
            pendingCutoffFloat = cutoffFloat
            pendingSuppressDetection = inLiveDebounce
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
            pendingSuppressDetection = false
            val decision = activeScorer.score
            val peak = activeScorer.peak
            val emittedHit = hit && !inLiveDebounce
            if (emittedHit) {
                lastLiveHitMs = nowElapsedMs
                engine.emitLiveTestHit(decision, nowElapsedMs)
                activeScorer.resetWindow()
            }
            val hideScore = suppressed || inLiveDebounce
            return WakeDetectionResult(
                detected = emittedHit,
                decisionScore = if (hideScore) 0f else decision,
                peakScore = if (hideScore) 0f else peak,
            )
        }
        lastLiveCutoff = 0
        lastLiveHitMs = 0L

        val standbyModel = currentModel ?: return WakeDetectionResult()
        val activeScorer = ensureScorerFor(standbyModel)
        pendingActiveScorer = activeScorer
        pendingCutoffFloat = threshold
        pendingSuppressDetection = false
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
        extractor ?: SpeechFeatures(assetLoader::load).also {
            extractor = it
            if (vadEnabled) prewarmVadGateAsync()
        }

    private fun ensureVadExecutor(): ExecutorService {
        val existing = vadExecutor
        if (existing != null && !existing.isShutdown) return existing
        vadSessionCancelled = AtomicBoolean(false)
        return Executors.newSingleThreadExecutor { r ->
            Thread(r, "customwake-vad").apply { isDaemon = true }
        }.also { vadExecutor = it }
    }

    private fun ensureVadGateOnWorker(): SileroVadGate =
        vadGate ?: SileroVadGate(assetLoader::load).also { vadGate = it }

    private fun prewarmVadGateAsync() {
        if (vadGate != null) return
        val exec = ensureVadExecutor()
        val cancelled = vadSessionCancelled
        exec.execute {
            if (cancelled.get() || vadGate != null) return@execute
            runCatching { ensureVadGateOnWorker() }
        }
    }

    private fun scheduleSpeculativeVad(ext: SpeechFeatures, seq: Long) {
        val prev = speculativeFuture
        if (prev != null && !prev.isDone) return
        val filled = ext.pcm16kRingFilled
        if (filled < SileroVadGate.MIN_STRONG_CHUNKS * VAD_CHUNK_SAMPLES) return
        val copy = specRingCopy ?: ShortArray(VAD_RING_SAMPLES).also { specRingCopy = it }
        System.arraycopy(ext.pcm16kRing, 0, copy, 0, copy.size)
        val writePos = ext.pcm16kRingWritePos
        speculativeBlockSeq = seq
        speculativeFuture = ensureVadExecutor().submit(
            Callable {
                ensureVadGateOnWorker().verifyRing(
                    ring = copy,
                    writePos = writePos,
                    filledSamples = filled,
                )
            },
        )
    }

    private fun resolveVadForCurrentBlock(ext: SpeechFeatures, seq: Long): VadWindowSummary {
        val fut = speculativeFuture
        val specSeq = speculativeBlockSeq
        speculativeBlockSeq = -1L
        if (fut != null && specSeq == seq - 1L) {
            speculativeFuture = null
            val spec = try {
                fut.get()
            } catch (_: Throwable) {
                null
            }
            if (spec != null) {
                if (spec.isSpeech) {
                    speculativeVadHitCount++
                    return spec
                }
                // One 80 ms block supplies 2.5 chunks (at most 3 across phase shift), so cooldownBlocks >= 1
                // guarantees block seq still cannot satisfy the minimum speech chunk count.
                if (spec.cooldownBlocks >= 1) {
                    return spec.copy(cooldownBlocks = spec.cooldownBlocks - 1)
                }
            }
        } else if (fut != null && !fut.isDone) {
            // Wait for any stale speculative task reading specRingCopy before overwriting it.
            runCatching { fut.get() }
            speculativeFuture = null
        } else {
            speculativeFuture = null
        }
        val copy = specRingCopy ?: ShortArray(VAD_RING_SAMPLES).also { specRingCopy = it }
        System.arraycopy(ext.pcm16kRing, 0, copy, 0, copy.size)
        val writePos = ext.pcm16kRingWritePos
        val filled = ext.pcm16kRingFilled
        return ensureVadExecutor().submit(
            Callable {
                ensureVadGateOnWorker().verifyRing(
                    ring = copy,
                    writePos = writePos,
                    filledSamples = filled,
                )
            },
        ).get()
    }

    private fun ensureScorerFor(model: CustomWakeModel): EnsembleScorer {
        val existing = scorer
        if (existing != null && existing.model === model) return existing
        ensureExtractor().reset()
        vadCooldownBlocks = 0
        invalidateSpeculativeVad()
        return EnsembleScorer(model).also { scorer = it }
    }

    private fun closeExtractor() {
        vadSessionCancelled.set(true)
        speculativeBlockSeq = -1L
        speculativeFuture = null
        val exec = vadExecutor
        vadExecutor = null
        if (exec != null) {
            exec.execute {
                runCatching { vadGate?.close() }
                vadGate = null
            }
            exec.shutdown()
            runCatching { exec.awaitTermination(2L, TimeUnit.SECONDS) }
        } else {
            runCatching { vadGate?.close() }
            vadGate = null
        }
        specRingCopy = null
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
class WakeEngine internal constructor(
    val store: WakeStore,
    private val assetLoader: WakeAssetLoader,
    private val onLibraryChanged: () -> Unit,
    autoUpgradeModels: Boolean,
    private val autoUpgradeDelayMs: Long,
) : Closeable {

    constructor(
        store: WakeStore,
        assetLoader: WakeAssetLoader,
        onLibraryChanged: () -> Unit = {},
    ) : this(
        store = store,
        assetLoader = assetLoader,
        onLibraryChanged = onLibraryChanged,
        autoUpgradeModels = false,
        autoUpgradeDelayMs = AUTO_UPGRADE_STARTUP_DELAY_MS,
    )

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
        autoUpgradeModels = true,
        autoUpgradeDelayMs = AUTO_UPGRADE_STARTUP_DELAY_MS,
    )

    private val recordingRef = AtomicReference<CaptureRequest?>()
    private val liveTestRef = AtomicReference<LiveTestConfig?>()
    private val liveHitCounter = AtomicInteger(0)

    private val augmentLock = ReentrantLock()
    private var augmentExtractor: SpeechFeatures? = null
    private var augmentVadGate: SileroVadGate? = null

    private val upgradeScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private val upgradeLock = Any()
    private var autoUpgradeJob: Job? = null

    private val _state = MutableStateFlow(snapshotState())
    val state: StateFlow<WakeEngineState> = _state.asStateFlow()

    private val _liveTestHit = MutableStateFlow<WakeLiveHit?>(null)
    val liveTestHit: StateFlow<WakeLiveHit?> = _liveTestHit.asStateFlow()

    init {
        if (autoUpgradeModels) {
            startAutoModelUpgradeIfNeeded()
        }
    }

    internal val isAutoUpgradeRunningForTest: Boolean
        get() = synchronized(upgradeLock) { autoUpgradeJob?.isActive == true }

    private fun trainingContentKey(profile: WakeProfile, householdSounds: List<String>): List<Any> = listOf(
        profile.number,
        profile.speakers.map { listOf(it.number, it.clips, it.augmentedClips, it.talkClips) },
        profile.similarPhrases,
        householdSounds,
    )

    private fun cancelAutoModelUpgrade() {
        synchronized(upgradeLock) {
            autoUpgradeJob?.cancel()
            autoUpgradeJob = null
        }
    }

    private fun startAutoModelUpgradeIfNeeded() {
        if (store.loadFailed) return
        val lib = store.library
        val targets = lib.profiles
            .filter { it.model != null && it.model.needsTrainerUpgrade && lib.canTrain(it) }
            .sortedByDescending { it.number == lib.activeNumber }
            .map { it.number }
        if (targets.isEmpty()) return
        synchronized(upgradeLock) {
            if (autoUpgradeJob?.isActive == true) return
            autoUpgradeJob = upgradeScope.launch {
                try {
                    if (autoUpgradeDelayMs > 0L) delay(autoUpgradeDelayMs)
                    for (modelNumber in targets) {
                        ensureActive()
                        if (isCaptureActive || store.loadFailed) break
                        val curLib = store.library
                        val profile = curLib.profileOrNull(modelNumber) ?: continue
                        val existingModel = profile.model ?: continue
                        if (!existingModel.needsTrainerUpgrade || !curLib.canTrain(profile)) continue
                        val snapshotKey = trainingContentKey(profile, curLib.householdSounds)
                        val negPack = withContext(Dispatchers.IO) { NegativePack.cachedOrLoad(assetLoader) }
                        ensureActive()
                        val candidate = WakeTrainer.trainProfileWithPack(
                            profile = profile,
                            householdSounds = curLib.householdSounds,
                            negPack = negPack,
                            newName = profile.name,
                            dispatcher = Dispatchers.Default,
                        )
                        ensureActive()
                        var applied = false
                        var appliedCutoff = 0
                        var appliedLevel = 0
                        store.update { latestLib ->
                            val latest = latestLib.profileOrNull(modelNumber) ?: return@update latestLib
                            val latestModel = latest.model ?: return@update latestLib
                            if (!latestModel.needsTrainerUpgrade) return@update latestLib
                            if (trainingContentKey(latest, latestLib.householdSounds) != snapshotKey) {
                                return@update latestLib
                            }
                            val level = latest.sensitivityLevel
                                .coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
                            val cutoff = WakeSensitivity.thresholdForLevel(
                                candidate.evaluation.recommendedThreshold,
                                level,
                            )
                            appliedCutoff = cutoff
                            appliedLevel = level
                            applied = true
                            latestLib.applyCandidate(
                                candidate = candidate.copy(name = latest.name, aliases = emptyMap()),
                                cutoff = cutoff,
                                sensitivityLevel = level,
                                select = latestLib.activeNumber == modelNumber,
                            )
                        }
                        if (applied) {
                            refreshState()
                            onLibraryChanged()
                            runCatching {
                                Log.i(
                                    "CustomWake",
                                    "Auto-upgraded model=$modelNumber to trainerVersion=${CustomWakeModel.CURRENT_TRAINER_VERSION} " +
                                        "(threshold=$appliedCutoff level=$appliedLevel)",
                                )
                            }
                        }
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (t: Throwable) {
                    runCatching { Log.w("CustomWake", "Auto model upgrade skipped: ${t.message}") }
                } finally {
                    synchronized(upgradeLock) {
                        if (autoUpgradeJob === coroutineContext[Job]) {
                            autoUpgradeJob = null
                        }
                    }
                }
            }
        }
    }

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
        cancelAutoModelUpgrade()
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
        cancelAutoModelUpgrade()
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
        cancelAutoModelUpgrade()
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
        cancelAutoModelUpgrade()
        upgradeScope.cancel()
        clearActiveSessionState()
        closeAugmentExtractorSync()
    }

    companion object {
        private const val AUTO_UPGRADE_STARTUP_DELAY_MS = 3_000L

        val REQUIRED_ASSETS: List<String> = listOf(
            "melspectrogram.onnx",
            "embedding_model.onnx",
            "negatives.bin",
            SILERO_VAD_ASSET,
        )
    }
}
