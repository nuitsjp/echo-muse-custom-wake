package jp.nuits.echomuse.customwake

import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.io.path.createTempDirectory
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class SpeechFeaturesAndTrainerTest {

    private fun loadTestAsset(name: String): ByteArray {
        val candidates = listOf(
            File("src/main/assets/wake", name),
            File("build/generated/testWakeAssets/wake", name),
            File("build/generated/wakeAssets/wake", name),
            File("custom-wake/src/main/assets/wake", name),
            File("custom-wake/build/generated/wakeAssets/wake", name),
        )
        val found = candidates.firstOrNull { it.isFile }
            ?: error("Missing wake asset $name in ${candidates.map { it.absolutePath }}")
        return found.readBytes()
    }

    private fun hostFeatures() = SpeechFeatures(::loadTestAsset)

    @Test fun chunksAndDirect16kMatchAndNyquistIsSuppressed() {
        val audio24k = ShortArray(24_000 * 2) { (9000 * sin(0.13 * it)).toInt().toShort() }
        hostFeatures().use { pipeline ->
            val reference = mutableListOf<FloatArray>()
            pipeline.feed(audio24k, audio24k.size) { v, _ -> reference.add(v) }
            assertEquals(25, reference.size)
            assertTrue(reference.all { row -> row.all { it.isFinite() } })
            pipeline.reset()
            var count = 0
            for (pos in audio24k.indices step 960) {
                val frame = audio24k.copyOfRange(pos, pos + 960)
                pipeline.feed(frame, frame.size) { v, _ ->
                    assertArrayEquals(reference[count++], v, 0.00001f)
                }
            }
            assertEquals(25, count)

            // Direct 16kHz matches feedPcm(16000)
            val audio16k = ShortArray(16_000 * 2) { (7000 * sin(0.17 * it)).toInt().toShort() }
            val bytes16k = ByteBuffer.allocate(audio16k.size * 2)
                .order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(audio16k) }
                .array()
            pipeline.reset()
            val direct = mutableListOf<FloatArray>()
            pipeline.feed16k(audio16k, audio16k.size) { v, _ -> direct.add(v) }
            assertEquals(25, direct.size)
            pipeline.reset()
            var count16 = 0
            for (pos in bytes16k.indices step 1280) {
                val chunk = bytes16k.copyOfRange(pos, pos + 1280)
                pipeline.feedPcm(chunk, 16_000) { v, _ ->
                    assertArrayEquals(direct[count16++], v, 0.00001f)
                }
            }
            assertEquals(25, count16)

            // Direct 48kHz (single-stage 48->16 kHz decimation) matches across arbitrary odd chunk boundaries
            val audio48k = ShortArray(48_000 * 2) { (8000 * sin(2 * PI * 620.0 * it / 48_000)).toInt().toShort() }
            val bytes48k = ByteBuffer.allocate(audio48k.size * 2)
                .order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(audio48k) }
                .array()
            pipeline.reset()
            val ref48 = mutableListOf<FloatArray>()
            pipeline.feed48k(audio48k, audio48k.size) { v, _ -> ref48.add(v) }
            assertEquals(25, ref48.size)
            pipeline.reset()
            var count48 = 0
            var pos48 = 0
            while (pos48 < bytes48k.size) {
                val end48 = minOf(bytes48k.size, pos48 + 774) // 387 odd samples per chunk
                pipeline.feedPcm(bytes48k.copyOfRange(pos48, end48), 48_000) { v, _ ->
                    assertArrayEquals(ref48[count48++], v, 0.00001f)
                }
                pos48 = end48
            }
            assertEquals(25, count48)
        }

        fun power(freq: Double): Double {
            val input = ShortArray(24_000) { (9000 * sin(2 * PI * it * freq / 24_000)).toInt().toShort() }
            var power = 0.0
            Downsample24k().feed(input, input.size) { frame -> power = frame.sumOf { it.toDouble() * it } }
            return power
        }
        assertTrue(power(1000.0) > power(10_000.0) * 1000)

        fun power48(freq: Double): Double {
            val input = ShortArray(48_000) { (9000 * sin(2 * PI * it * freq / 48_000)).toInt().toShort() }
            var power = 0.0
            Downsample48k().feed(input, input.size) { frame -> power = frame.sumOf { it.toDouble() * it } }
            return power
        }
        assertTrue(power48(1000.0) > power48(10_000.0) * 1000)
        assertTrue(power48(1000.0) > power48(18_000.0) * 1000)
    }

    @Test fun waveformAugmenterProducesThreeDistinctFiniteOnnxFeatureVariants() {
        val warmup = 6
        val window = 18
        val totalSamples = (warmup + window + 2) * PCM_BLOCK_16K
        val slice = ShortArray(totalSamples) { idx ->
            if (idx in (warmup * PCM_BLOCK_16K) until ((warmup + 14) * PCM_BLOCK_16K)) {
                (9500 * sin(idx * 0.11) + 4500 * sin(idx * 0.23)).toInt().toShort()
            } else {
                (40 * sin(idx * 0.03)).toInt().toShort()
            }
        }
        hostFeatures().use { feat ->
            val variants = WaveformAugmenter.extractVariants(
                slice16k = slice,
                warmupBlocks = warmup,
                windowBlocks = window,
                features = feat,
            )
            assertEquals(3, variants.size)
            val decoded = variants.map { it.unpackFloats(window * WAKE_CHANNELS) }
            assertNotEquals(variants[0], variants[1])
            assertNotEquals(variants[1], variants[2])
            assertTrue(decoded.all { arr -> arr.any { it != 0f } })
        }
    }

    @Test fun bundledNegativePackAndPureKotlinEnsembleTrainerConvergeAccurately() = runBlocking {
        val negBytes = loadTestAsset("negatives.bin")
        val pack = NegativePack.parse(negBytes)
        assertTrue("Expected >=180 trainClips, got ${pack.trainClipCount}", pack.trainClipCount >= 180)
        assertTrue("Expected >=50 valClips, got ${pack.valClipCount}", pack.valClipCount >= 50)

        // Build a synthetic 2-speaker wake-word dataset with distinct temporal phoneme trajectory
        val rng = WakeTrainer.MulberryRng(2026)
        fun makeWakeSequence(speakerOffset: Int, jitterShift: Int, scaleFactor: Float): FloatArray {
            val steps = 18
            val out = FloatArray(steps * WAKE_CHANNELS)
            for (s in 0 until steps) {
                val rel = s - 2 - jitterShift
                val base = s * WAKE_CHANNELS
                if (rel in 0..11) {
                    // 4-syllable temporal pattern across channels ("へ・い・く・ろ・す・け"-like trajectory)
                    val syllable = rel / 3
                    for (c in 0 until WAKE_CHANNELS) {
                        val active = (c % 8 == (syllable * 2) % 8) || (c % 11 == (syllable + speakerOffset) % 11)
                        val v = if (active) (4.2f + 0.6f * syllable) * scaleFactor else -0.4f
                        out[base + c] = v + rng.nextGaussian() * 0.22f
                    }
                } else {
                    for (c in 0 until WAKE_CHANNELS) out[base + c] = rng.nextGaussian() * 0.18f
                }
            }
            return out
        }

        fun makeTalkOrNoise(steps: Int, amp: Float): String {
            val arr = FloatArray(steps * WAKE_CHANNELS) { rng.nextGaussian() * amp }
            return arr.packedBase64()
        }

        var profile = WakeProfile(1, "モデル01")
            .addSpeaker("パパ")
            .addSpeaker("ママ")
        for (member in 1..2) {
            for (take in 0 until 6) {
                val primary = makeWakeSequence(member, (take % 3) - 1, if (take >= 4) 0.78f else 1.0f).packedBase64()
                val vars = listOf(
                    makeWakeSequence(member, 0, 0.72f).packedBase64(),
                    makeWakeSequence(member, 1, 0.92f).packedBase64(),
                )
                profile = profile.updateSpeaker(member) { it.appendUtterance(EnrolledUtterance(primary, vars)) }
            }
            profile = profile.updateSpeaker(member) {
                it.appendTalkClip(makeTalkOrNoise(50, 0.8f)).appendTalkClip(makeTalkOrNoise(50, 0.9f))
            }
        }
        val household = List(3) { makeTalkOrNoise(50, 0.5f) }

        val progresses = mutableListOf<Int>()
        val candidate = WakeTrainer.trainProfile(
            profile = profile,
            householdSounds = household,
            negativePackBytes = negBytes,
            newName = "へいくろすけ",
            onProgress = { progresses.add(it) },
        )

        assertEquals("へいくろすけ", candidate.name)
        assertEquals(4, candidate.model.heads.size)
        assertEquals(100, progresses.last())
        assertTrue("Expected minSpeakerHit > 0.75, got ${candidate.evaluation.minSpeakerHit}", candidate.evaluation.minSpeakerHit > 0.75f)
        assertTrue("Expected householdMax < 0.35, got ${candidate.evaluation.householdMax}", candidate.evaluation.householdMax < 0.35f)
        assertTrue("Expected talkMax < 0.35, got ${candidate.evaluation.talkMax}", (candidate.evaluation.talkMax ?: 0f) < 0.35f)
        assertTrue("Expected genericMax < 0.50, got ${candidate.evaluation.genericMax}", candidate.evaluation.genericMax < 0.50f)
        assertTrue(candidate.model.threshold in 50..95)

        // Verify full JSON round-trip and streaming EnsembleScorer detection
        val reparsed = CustomWakeModel.parse(JSONObject(candidate.model.toJson().toString()))
        val scorer = EnsembleScorer(reparsed)
        val liveUtterance = makeWakeSequence(1, 0, 0.95f)
        var maxDecision = 0f
        for (s in 0 until 18) {
            val frame = liveUtterance.copyOfRange(s * WAKE_CHANNELS, (s + 1) * WAKE_CHANNELS)
            maxDecision = maxOf(maxDecision, scorer.append(frame))
        }
        // Feed one more trailing frame so two consecutive windows cover the full phrase
        maxDecision = maxOf(maxDecision, scorer.append(FloatArray(WAKE_CHANNELS)))
        assertTrue(
            "Expected streaming ensemble decision > threshold (${reparsed.threshold / 100f}), got $maxDecision",
            maxDecision > reparsed.threshold / 100f,
        )

        // Also verify one-breath trailing speech ("へいくろすけ、天気は？") still triggers!
        scorer.resetAll()
        val trailingSpeechClip = pack.decodeTrainClip(0)
        var oneBreathDecision = 0f
        for (s in 0 until 14) {
            val frame = liveUtterance.copyOfRange(s * WAKE_CHANNELS, (s + 1) * WAKE_CHANNELS)
            oneBreathDecision = maxOf(oneBreathDecision, scorer.append(frame))
        }
        for (s in 0 until 6) {
            val frame = trailingSpeechClip.copyOfRange(s * WAKE_CHANNELS, (s + 1) * WAKE_CHANNELS)
            oneBreathDecision = maxOf(oneBreathDecision, scorer.append(frame))
        }
        assertTrue(
            "Expected one-breath trailing speech decision > threshold (${reparsed.threshold / 100f}), got $oneBreathDecision",
            oneBreathDecision > reparsed.threshold / 100f,
        )
    }

    @Test fun negativePackIntegerStatsCacheAndAffineCoefficientsMatchExactReference() {
        val negBytes = loadTestAsset("negatives.bin")
        NegativePack.clearCacheForTest()
        val legacy = NegativePack.parse(negBytes, useCache = false, fastIntegerStats = false)
        val fast = NegativePack.parse(negBytes, useCache = true, fastIntegerStats = true)
        val cached = NegativePack.parse(negBytes.copyOf(), useCache = true, fastIntegerStats = true)
        assertSame(fast, cached)

        for (c in 0 until WAKE_CHANNELS) {
            assertEquals(
                legacy.trainSum[c] / legacy.trainFrameCount,
                fast.trainSum[c] / fast.trainFrameCount,
                1e-5,
            )
            assertEquals(
                legacy.trainSumSq[c] / legacy.trainFrameCount,
                fast.trainSumSq[c] / fast.trainFrameCount,
                1e-3,
            )
        }

        val mean = FloatArray(WAKE_CHANNELS) { it * 0.05f - 1.2f }
        val scale = FloatArray(WAKE_CHANNELS) { 0.4f + (it % 7) * 0.1f }
        val lut = fast.buildNormLut(mean, scale)
        val (bias, affineScale) = fast.buildNormAffine(mean, scale)
        for (c in 0 until WAKE_CHANNELS) {
            for (q in intArrayOf(0, 1, 64, 128, 254, 255)) {
                assertEquals(lut[(c shl 8) + q], bias[c] + q * affineScale[c], 1e-5f)
            }
        }
    }

    @Test fun augmentExtractorReleasesImmediatelyOnCommitAndStandbySilenceSkippingPreservesOnset() = runBlocking {
        val dir = createTempDirectory().toFile()
        val engine = WakeEngine(WakeStore(File(dir, "wake.json")), ::loadTestAsset)
        val session = engine.createAudioSession()
        try {
            // 1. Verify augmentExtractor opens during recordUtterance and closes immediately upon commitNewProfile
            val enrollPcm = ShortArray(ENROLL_POSITIVE_STEPS * PCM_BLOCK_16K) { idx ->
                val b = idx / PCM_BLOCK_16K
                if (b in 10..18) (6500 * sin(idx * 0.14)).toInt().toShort() else 12
            }
            val enrollBytes = ByteBuffer.allocate(enrollPcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(enrollPcm) }.array()

            // 1a. Pure synthetic tone / non-speech transients are rejected by default Silero VAD enrollment guard
            var nonSpeechRejected = false
            try {
                coroutineScope {
                    val job = async { engine.recordUtterance(startedAtElapsedMs = 0L) }
                    while (!engine.isCaptureActive) delay(5)
                    session.feedPcm(enrollBytes, 16_000)
                    job.await()
                }
            } catch (_: UtteranceNotDetectedException) {
                nonSpeechRejected = true
            }
            assertTrue("Expected pure non-speech tone to be rejected by Silero VAD enrollment guard", nonSpeechRejected)

            // 1b. Verify augmentExtractor & augmentVadGate open during recordUtterance and close immediately upon commitNewProfile
            val utt = coroutineScope {
                val job = async { engine.recordUtteranceInternal(startedAtElapsedMs = 0L, requireSpeechVad = false) }
                while (!engine.isCaptureActive) delay(5)
                session.feedPcm(enrollBytes, 16_000)
                job.await()
            }
            assertTrue(engine.hasActiveAugmentExtractor)
            var draft = SpeakerDraft("パパ")
            repeat(5) { draft = draft.appendUtterance(utt) }
            engine.commitNewProfile("へいくろすけ", draft, List(3) { FloatArray(WAKE_INPUTS).packedBase64() })
            assertFalse(engine.hasActiveAugmentExtractor)

            // 2. Verify standby stationary-silence skipping cuts embedding_model.onnx runs >80% without altering speech onset scores
            val model = CustomWakeModel.parse(sampleV2ModelJson(80))
            session.selectModel(model, 80)
            val extractor = checkNotNull(session.currentExtractorForTest())

            val silence20ms = ByteArray(640) { idx -> if (idx % 2 == 0) 10 else 0 }
            session.reset()
            extractor.resetRunCounters()
            // Feed 20 seconds (1,000 x 20 ms = 250 x 80 ms blocks) of stationary quiet room floor
            repeat(1000) { session.feedPcm(silence20ms, 16_000) }
            assertEquals(250L, extractor.spectrumRunCount)
            assertTrue(
                "Expected embeddingRunCount <= 45 during 250 silent blocks, got ${extractor.embeddingRunCount}",
                extractor.embeddingRunCount <= 45L,
            )

            // Feed speech burst immediately out of active silence-skipping state and compare against no-skip reference
            val burstPcm = ShortArray(24 * PCM_BLOCK_16K) { idx ->
                val b = idx / PCM_BLOCK_16K
                if (b in 2..15) (4200 * sin(idx * 0.16) + 2100 * sin(idx * 0.29)).toInt().toShort() else 10
            }
            val burstBytes = ByteBuffer.allocate(burstPcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(burstPcm) }.array()

            var skippedPeak = 0f
            for (pos in burstBytes.indices step 640) {
                val r = session.feedPcm(burstBytes.copyOfRange(pos, pos + 640), 16_000)
                skippedPeak = maxOf(skippedPeak, r.peakScore)
            }

            extractor.silenceSkipGatePower = 0f
            session.reset()
            repeat(1000) { session.feedPcm(silence20ms, 16_000) }
            var noSkipPeak = 0f
            for (pos in burstBytes.indices step 640) {
                val r = session.feedPcm(burstBytes.copyOfRange(pos, pos + 640), 16_000)
                noSkipPeak = maxOf(noSkipPeak, r.peakScore)
            }
            assertTrue("Expected onset peak score diff < 1e-4, got ${abs(skippedPeak - noSkipPeak)}", abs(skippedPeak - noSkipPeak) < 1e-4f)
        } finally {
            session.close()
            engine.close()
            dir.deleteRecursively()
        }
    }

    @Test fun lazySileroVadBlocksHighScoreKeystrokeTransientsWithZeroIdleOverheadAcross16kAnd24k() {
        val dir = createTempDirectory().toFile()
        // Construct a worst-case over-triggering model (b2 = +6.0 -> sigmoid(6.0) = 0.9975 > 0.98 on every frame)
        val alwaysHighJson = JSONObject()
            .put("version", MODEL_VERSION_SINGLE)
            .put("extractor", WAKE_EXTRACTOR)
            .put("threshold", 98)
            .put("center", FloatArray(96).packedBase64())
            .put("scale", FloatArray(96) { 1f }.packedBase64())
            .put("pw", FloatArray(96 * 16).packedBase64())
            .put("pb", FloatArray(16).packedBase64())
            .put("w1", FloatArray(256 * 32).packedBase64())
            .put("b1", FloatArray(32).packedBase64())
            .put("w2", FloatArray(32).packedBase64())
            .put("b2", floatArrayOf(6f).packedBase64())
        val alwaysHighModel = CustomWakeModel.parse(alwaysHighJson)

        // Also construct a normal quiet-rejecting model (b2 = -6.0 -> sigmoid(-6.0) = 0.0025 < threshold)
        val neverHighJson = JSONObject(alwaysHighJson.toString()).put("b2", floatArrayOf(-6f).packedBase64())
        val neverHighModel = CustomWakeModel.parse(neverHighJson)

        val engine = WakeEngine(WakeStore(File(dir, "wake.json")), ::loadTestAsset)
        val session = engine.createAudioSession()
        try {
            engine.verifyRequiredAssets()

            // Synthesize 2.4s of realistic broadband mechanical keystroke clicks (6.5 keys/sec) at 16 kHz and 24 kHz
            val rng = WakeTrainer.MulberryRng(99)
            fun buildTypingPcm(sr: Int): ShortArray {
                val total = (sr * 24) / 10
                val out = ShortArray(total)
                var pos = sr / 8
                while (pos < total - sr / 10) {
                    val burstLen = sr / 40 // 25 ms transient click + desk thud
                    for (i in 0 until burstLen) {
                        val env = kotlin.math.exp(-i.toDouble() / (sr * 0.004))
                        val click = rng.nextUnitNoise() * 9000.0 + sin(2.0 * PI * 320.0 * i / sr) * 5500.0
                        val idx = pos + i
                        val mixed = out[idx].toInt() + (click * env).toInt()
                        out[idx] = mixed.coerceIn(-32768, 32767).toShort()
                    }
                    pos += (sr * (110 + rng.nextInt(90))) / 1000
                }
                return out
            }

            val typing16k = buildTypingPcm(16_000)
            val typing16kBytes = ByteBuffer.allocate(typing16k.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(typing16k) }.array()

            // 1. Steady-state standby when classifier score stays below threshold: VAD session is never even allocated/run
            session.selectModel(neverHighModel, 85)
            session.reset()
            for (pos in typing16kBytes.indices step 1280) {
                val res = session.feedPcm(typing16kBytes.copyOfRange(pos, minOf(typing16kBytes.size, pos + 1280)), 16_000)
                assertFalse(res.detected)
            }
            assertEquals(0L, session.currentVadGateForTest()?.evaluationCount ?: 0L)

            // 2. Worst-case 0.9975 classifier score on 16 kHz keystrokes: blocked by lazy Silero VAD gate in standby
            session.selectModel(alwaysHighModel, 98)
            session.reset()
            var maxRawDecision16k = 0f
            for (pos in typing16kBytes.indices step 1280) {
                val res = session.feedPcm(typing16kBytes.copyOfRange(pos, minOf(typing16kBytes.size, pos + 1280)), 16_000)
                maxRawDecision16k = maxOf(maxRawDecision16k, res.decisionScore)
                assertFalse("Expected 16 kHz keystrokes with >0.98 classifier score to be blocked by VAD", res.detected)
            }
            assertTrue("Expected underlying classifier score > 0.99, got $maxRawDecision16k", maxRawDecision16k > 0.99f)
            val vadRuns16k = session.currentVadGateForTest()?.evaluationCount ?: 0L
            assertTrue("Expected lazy VAD to run with cooldown (< 15 checks over 30 blocks), got $vadRuns16k", vadRuns16k in 1L..15L)

            // 3. Same guarantee on 24 kHz and 48 kHz resampled paths AND active Live Test mode
            val typing24k = buildTypingPcm(24_000)
            val typing24kBytes = ByteBuffer.allocate(typing24k.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(typing24k) }.array()
            engine.startLiveTest(alwaysHighModel, 98)
            session.reset()
            for (pos in typing24kBytes.indices step 1920) {
                val res = session.feedPcm(
                    pcmLe = typing24kBytes.copyOfRange(pos, minOf(typing24kBytes.size, pos + 1920)),
                    sampleRateHz = 24_000,
                    nowElapsedMs = (pos / 48) + 2_000L,
                )
                assertFalse("Expected 24 kHz live-test keystrokes to be blocked by VAD", res.detected)
            }
            val typing48k = buildTypingPcm(48_000)
            val typing48kBytes = ByteBuffer.allocate(typing48k.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(typing48k) }.array()
            session.reset()
            for (pos in typing48kBytes.indices step 3840) {
                val res = session.feedPcm(
                    pcmLe = typing48kBytes.copyOfRange(pos, minOf(typing48kBytes.size, pos + 3840)),
                    sampleRateHz = 48_000,
                    nowElapsedMs = (pos / 96) + 5_000L,
                )
                assertFalse("Expected 48 kHz live-test keystrokes to be blocked by VAD", res.detected)
            }
            assertEquals(null, engine.liveTestHit.value)
            engine.stopLiveTest()

            // Invalid sample rate or odd byte length is rejected explicitly even without an active model
            assertTrue(runCatching { session.feedPcm(ByteArray(16), 32_000) }.exceptionOrNull() is IllegalArgumentException)
            assertTrue(runCatching { session.feedPcm(ByteArray(15), 16_000) }.exceptionOrNull() is IllegalArgumentException)

            // 4. Clearing standby model after live test / capture closes extractor & VAD even when currentModel was already null
            session.selectModel(null, 80)
            assertEquals(null, session.currentExtractorForTest())
            assertEquals(null, session.currentVadGateForTest())

            // Re-open extractor/VAD on live test without ever setting a standby model, then release on idle
            engine.startLiveTest(alwaysHighModel, 98)
            session.feedPcm(
                pcmLe = typing24kBytes.copyOfRange(0, 1920 * 10),
                sampleRateHz = 24_000,
                nowElapsedMs = 10_000L,
            )
            assertTrue(session.currentExtractorForTest() != null)
            // While live test is active, selectModel(null) must not tear down the active session
            session.selectModel(null, 80)
            assertTrue(session.currentExtractorForTest() != null)
            engine.stopLiveTest()
            session.selectModel(null, 80)
            assertEquals(null, session.currentExtractorForTest())
            assertEquals(null, session.currentVadGateForTest())
        } finally {
            session.close()
            engine.close()
            dir.deleteRecursively()
        }
    }

    @Test fun sileroVadVerifyRingHandlesLateLoudTransientWithoutFalseRejectingPrefixOrAcceptingNoise() {
        val vad = SileroVadGate(::loadTestAsset)
        try {
            // Pure silence + late loud click at the tail of the 1.92 s ring: peak-guided pass starts near
            // the click, misses speech, falls back to [0, guidedStart), and must still reject non-speech.
            val ring = ShortArray(VAD_RING_SAMPLES)
            val clickStart = VAD_RING_SAMPLES - 2 * VAD_CHUNK_SAMPLES
            for (i in 0 until 200) {
                ring[clickStart + i] = (if (i % 2 == 0) 24000 else -24000).toShort()
            }
            val summary = vad.verifyRing(ring, writePos = 0, filledSamples = VAD_RING_SAMPLES)
            assertFalse("Expected click-only ring to be rejected as non-speech", summary.isSpeech)
            assertTrue("Expected positive cooldown after non-speech rejection", summary.cooldownBlocks > 0)
        } finally {
            vad.close()
        }
    }

    @Test fun liveTestSuppressionAfterHitDoesNotReEmitFrozenPeakScore() {
        val dir = createTempDirectory().toFile()
        val loudBlock = ShortArray(PCM_BLOCK_16K) { idx -> (12000 * sin(idx * 0.12)).toInt().toShort() }
        val loudBytes = ByteBuffer.allocate(loudBlock.size * 2).order(ByteOrder.LITTLE_ENDIAN)
            .apply { asShortBuffer().put(loudBlock) }.array()
        val quietBytes = ByteArray(PCM_BLOCK_16K * 2)

        // Extract real quiet vs loud embeddings so the classifier fires deterministically on loud audio
        // and scores ~0 on quiet audio (exposing any frozen pre-suppression peak frames).
        val quietEmb = FloatArray(WAKE_CHANNELS)
        val loudEmb = FloatArray(WAKE_CHANNELS)
        SpeechFeatures(::loadTestAsset).use { sf ->
            val zeroF = FloatArray(PCM_BLOCK_16K)
            val loudF = FloatArray(PCM_BLOCK_16K) { loudBlock[it].toFloat() }
            repeat(12) { sf.stepBlock16kInto(zeroF, quietEmb, allowSilenceSkip = false) }
            repeat(12) { sf.stepBlock16kInto(loudF, loudEmb, allowSilenceSkip = false) }
        }
        val diff = FloatArray(WAKE_CHANNELS) { c -> loudEmb[c] - quietEmb[c] }
        val norm = kotlin.math.sqrt(diff.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-4f)
        val pw = FloatArray(WAKE_CHANNELS * PROJ_DIM)
        for (c in 0 until WAKE_CHANNELS) {
            pw[c * PROJ_DIM] = diff[c] / norm
        }
        val w1 = FloatArray(PROJ_INPUTS * HIDDEN_DIM)
        for (s in 10 until WAKE_STEPS) {
            w1[(s * PROJ_DIM) * HIDDEN_DIM] = 1f
        }
        val w2 = FloatArray(HIDDEN_DIM).apply { this[0] = 2f }
        val modelJson = JSONObject()
            .put("version", MODEL_VERSION_SINGLE)
            .put("extractor", WAKE_EXTRACTOR)
            .put("threshold", 75)
            .put("center", quietEmb.packedBase64())
            .put("scale", FloatArray(WAKE_CHANNELS) { 1f }.packedBase64())
            .put("pw", pw.packedBase64())
            .put("pb", FloatArray(PROJ_DIM).packedBase64())
            .put("w1", w1.packedBase64())
            .put("b1", FloatArray(HIDDEN_DIM).packedBase64())
            .put("w2", w2.packedBase64())
            .put("b2", floatArrayOf(-4f).packedBase64())
        val model = CustomWakeModel.parse(modelJson)

        val engine = WakeEngine(WakeStore(File(dir, "wake.json")), ::loadTestAsset)
        val session = engine.createAudioSession().apply { vadEnabled = false }
        try {
            engine.startLiveTest(model, 75)
            var nowMs = 5_000L
            var hitSeen = false
            for (i in 0 until 24) {
                val res = session.feedPcm(loudBytes, 16_000, nowElapsedMs = nowMs)
                nowMs += 80L
                if (res.detected) {
                    hitSeen = true
                    break
                }
            }
            assertTrue("Expected deterministic live-test hit on loud burst", hitSeen)
            assertEquals(1, engine.liveTestHit.value?.count)

            // Simulate chime playback suppression (~400 ms = 5 blocks) right after hit.
            session.setSuppressed(true)
            repeat(5) {
                val res = session.feedPcm(quietBytes, 16_000, nowElapsedMs = nowMs)
                nowMs += 80L
                assertFalse(res.detected)
                assertEquals(0f, res.decisionScore, 1e-6f)
            }

            // Release suppression and feed quiet frames across BOTH the debounce window and after it expires:
            // advancing the sliding window in real time guarantees no frozen pre-chime peak ever re-appears.
            session.setSuppressed(false)
            repeat(20) {
                val res = session.feedPcm(quietBytes, 16_000, nowElapsedMs = nowMs)
                nowMs += 80L
                assertFalse("Expected no ghost hit after suppression release at step $it", res.detected)
                assertTrue(
                    "Expected no post-suppression ghost peak (got ${res.decisionScore} at step $it)",
                    res.decisionScore < 0.25f,
                )
            }
            assertEquals(1, engine.liveTestHit.value?.count)
        } finally {
            session.close()
            engine.close()
            dir.deleteRecursively()
        }
    }

    @Test fun adaptiveStandbySilenceSkipReducesAutoGainedNoiseFloorRunsWithoutAlteringOnsetOrNonStationaryAudio() {
        val dir = createTempDirectory().toFile()
        val engine = WakeEngine(WakeStore(File(dir, "wake.json")), ::loadTestAsset)
        val session = engine.createAudioSession().apply { vadEnabled = false }
        try {
            val model = CustomWakeModel.parse(sampleV2ModelJson(80))
            session.selectModel(model, 80)
            val extractor = checkNotNull(session.currentExtractorForTest())

            // Simulate MicPcmConditioner autoGain-boosted quiet room floor (~75 RMS, power ~5,625 >> 500f).
            val rng = WakeTrainer.MulberryRng(2027)
            val totalFloorSamples = 250 * PCM_BLOCK_16K // 20 s
            val floorPcm = ShortArray(totalFloorSamples) { (rng.nextGaussian() * 75f).toInt().coerceIn(-32768, 32767).toShort() }
            val floorBytes = ByteBuffer.allocate(floorPcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(floorPcm) }.array()

            session.reset()
            extractor.resetRunCounters()
            for (pos in floorBytes.indices step 1280) {
                session.feedPcm(floorBytes.copyOfRange(pos, pos + 1280), 16_000)
            }
            assertEquals(250L, extractor.spectrumRunCount)
            assertTrue(
                "Expected adaptive silence skip to cut auto-gained floor embedding runs >=80% (<=50/250), got ${extractor.embeddingRunCount}",
                extractor.embeddingRunCount <= 50L,
            )

            // Quiet speech onset (~220 RMS) immediately following stationary auto-gained floor must match no-skip reference.
            val burstPcm = ShortArray(24 * PCM_BLOCK_16K) { idx ->
                val b = idx / PCM_BLOCK_16K
                val noise = rng.nextGaussian() * 75f
                val voice = if (b in 2..15) (310.0 * sin(idx * 0.16) + 180.0 * sin(idx * 0.29)).toFloat() else 0f
                (noise + voice).toInt().coerceIn(-32768, 32767).toShort()
            }
            val burstBytes = ByteBuffer.allocate(burstPcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(burstPcm) }.array()

            var skippedPeak = 0f
            for (pos in burstBytes.indices step 1280) {
                val r = session.feedPcm(burstBytes.copyOfRange(pos, pos + 1280), 16_000)
                skippedPeak = maxOf(skippedPeak, r.peakScore)
            }

            extractor.silenceSkipGatePower = 0f
            session.reset()
            for (pos in floorBytes.indices step 1280) {
                session.feedPcm(floorBytes.copyOfRange(pos, pos + 1280), 16_000)
            }
            var noSkipPeak = 0f
            for (pos in burstBytes.indices step 1280) {
                val r = session.feedPcm(burstBytes.copyOfRange(pos, pos + 1280), 16_000)
                noSkipPeak = maxOf(noSkipPeak, r.peakScore)
            }
            assertTrue(
                "Expected adaptive-skip onset peak score diff < 1e-3, got ${abs(skippedPeak - noSkipPeak)} ($skippedPeak vs $noSkipPeak)",
                abs(skippedPeak - noSkipPeak) < 1e-3f,
            )

            // Non-stationary TV/speech-like varying spectrum around ~105 RMS must wake embedding continuously.
            extractor.silenceSkipGatePower = SpeechFeatures.DEFAULT_STANDBY_SILENCE_GATE_POWER
            session.reset()
            extractor.resetRunCounters()
            val nonStationary = ShortArray(40 * PCM_BLOCK_16K) { idx ->
                val b = idx / PCM_BLOCK_16K
                val freq = 180.0 + (b % 7) * 420.0
                val amp = if (b % 2 == 0) 170.0 else 95.0
                (amp * sin(2.0 * PI * freq * idx / 16_000.0)).toInt().toShort()
            }
            val nonStatBytes = ByteBuffer.allocate(nonStationary.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(nonStationary) }.array()
            for (pos in nonStatBytes.indices step 1280) {
                session.feedPcm(nonStatBytes.copyOfRange(pos, pos + 1280), 16_000)
            }
            assertTrue(
                "Expected non-stationary audio to run embedding without skipping (>=35/40), got ${extractor.embeddingRunCount}",
                extractor.embeddingRunCount >= 35L,
            )

            // Isolated single-block clicks amidst stationary room floor must keep 0 Hz standby active
            // while a subsequent multi-block burst wakes and replays exact 17-block history bit-for-bit.
            extractor.silenceSkipGatePower = SpeechFeatures.DEFAULT_STANDBY_SILENCE_GATE_POWER
            session.reset()
            extractor.resetRunCounters()
            val clickedFloor = floorPcm.copyOf()
            for (b in 25 until 240 step 12) {
                val base = b * PCM_BLOCK_16K
                for (i in 0 until 320) {
                    clickedFloor[base + i] = (if (i % 2 == 0) 900 else -900).toShort()
                }
            }
            val clickedFloorBytes = ByteBuffer.allocate(clickedFloor.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(clickedFloor) }.array()
            for (pos in clickedFloorBytes.indices step 1280) {
                session.feedPcm(clickedFloorBytes.copyOfRange(pos, pos + 1280), 16_000)
            }
            assertTrue(
                "Expected isolated single-block clicks not to wake 0 Hz standby (<=30/250 runs), got ${extractor.embeddingRunCount}",
                extractor.embeddingRunCount <= 30L,
            )
            var afterClickPeak = 0f
            for (pos in burstBytes.indices step 1280) {
                afterClickPeak = maxOf(afterClickPeak, session.feedPcm(burstBytes.copyOfRange(pos, pos + 1280), 16_000).peakScore)
            }
            extractor.silenceSkipGatePower = 0f
            session.reset()
            for (pos in clickedFloorBytes.indices step 1280) {
                session.feedPcm(clickedFloorBytes.copyOfRange(pos, pos + 1280), 16_000)
            }
            var refAfterClickPeak = 0f
            for (pos in burstBytes.indices step 1280) {
                refAfterClickPeak = maxOf(refAfterClickPeak, session.feedPcm(burstBytes.copyOfRange(pos, pos + 1280), 16_000).peakScore)
            }
            assertEquals(refAfterClickPeak, afterClickPeak, 1e-6f)

            // Startup autoGain ramp-up (20 RMS -> 110 RMS stationary room floor) must re-level and enter 0 Hz standby.
            extractor.silenceSkipGatePower = SpeechFeatures.DEFAULT_STANDBY_SILENCE_GATE_POWER
            session.reset()
            extractor.resetRunCounters()
            val rampPcm = ShortArray(200 * PCM_BLOCK_16K) { idx ->
                val b = idx / PCM_BLOCK_16K
                val targetRms = if (b < 4) 20f else 110f
                (rng.nextGaussian() * targetRms).toInt().coerceIn(-32768, 32767).toShort()
            }
            val rampBytes = ByteBuffer.allocate(rampPcm.size * 2).order(ByteOrder.LITTLE_ENDIAN)
                .apply { asShortBuffer().put(rampPcm) }.array()
            for (pos in rampBytes.indices step 1280) {
                session.feedPcm(rampBytes.copyOfRange(pos, pos + 1280), 16_000)
            }
            assertTrue(
                "Expected autoGain boot ramp-up to re-level and enter 0 Hz standby (<=55/200 runs), got ${extractor.embeddingRunCount}",
                extractor.embeddingRunCount <= 55L,
            )
        } finally {
            session.close()
            engine.close()
            dir.deleteRecursively()
        }
    }

    @Test fun wakeEngineAutoUpgradesLegacyUnversionedModelInBackgroundAndSkipsUpToDateModel() = runBlocking {
        val dir = createTempDirectory().toFile()
        val storeFile = File(dir, "family-wake.json")
        try {
            // Prepare a legacy v0.2.4-style persisted profile whose model has no trainerVersion key.
            val rng = WakeTrainer.MulberryRng(2027)
            fun makeClip(steps: Int, active: Boolean): String {
                val arr = FloatArray(steps * WAKE_CHANNELS)
                for (s in 0 until steps) {
                    val base = s * WAKE_CHANNELS
                    for (c in 0 until WAKE_CHANNELS) {
                        arr[base + c] = if (active && s in 2..13 && c % 7 == (s / 3) % 7) {
                            3.8f + rng.nextGaussian() * 0.2f
                        } else {
                            rng.nextGaussian() * 0.25f
                        }
                    }
                }
                return arr.packedBase64()
            }
            val legacyModel = CustomWakeModel.parse(sampleV2ModelJson(78))
            assertEquals(null, legacyModel.trainerVersion)
            assertTrue(legacyModel.needsTrainerUpgrade)

            var draft = SpeakerDraft("パパ")
            repeat(5) { draft = draft.appendUtterance(EnrolledUtterance(makeClip(18, active = true))) }
            val household = List(3) { makeClip(30, active = false) }
            val initialStore = WakeStore(storeFile)
            initialStore.update { lib ->
                lib.appendHouseholdSounds(household)
                    .addModel("くろちゃん")
                    .update(1) { p ->
                        p.addSpeaker(draft).copy(
                            model = legacyModel,
                            threshold = 78,
                            recommendedThreshold = 84,
                            sensitivityLevel = 4,
                        )
                    }
                    .select(1)
            }

            // First launch with autoUpgradeModels=true must retrain automatically and notify onLibraryChanged.
            var notifyCount = 0
            val engine = WakeEngine(
                store = WakeStore(storeFile),
                assetLoader = ::loadTestAsset,
                onLibraryChanged = { notifyCount++ },
                autoUpgradeModels = true,
                autoUpgradeDelayMs = 0L,
            )
            try {
                val deadline = System.currentTimeMillis() + 30_000L
                while (engine.isAutoUpgradeRunningForTest && System.currentTimeMillis() < deadline) {
                    delay(50L)
                }
                assertFalse("Auto upgrade should have finished", engine.isAutoUpgradeRunningForTest)
                val upgradedProfile = engine.store.library.profile(1)
                val upgradedModel = checkNotNull(upgradedProfile.model)
                assertEquals(CustomWakeModel.CURRENT_TRAINER_VERSION, upgradedModel.trainerVersion)
                assertFalse(upgradedModel.needsTrainerUpgrade)
                assertEquals(4, upgradedProfile.sensitivityLevel)
                assertEquals(1, engine.store.library.activeNumber)
                assertEquals(1, notifyCount)
                // Threshold updates must preserve trainerVersion.
                assertEquals(
                    CustomWakeModel.CURRENT_TRAINER_VERSION,
                    upgradedModel.withThreshold(70).trainerVersion,
                )
            } finally {
                engine.close()
            }

            // Second launch on the upgraded file must NOT start another background retrain.
            var secondNotifyCount = 0
            val secondEngine = WakeEngine(
                store = WakeStore(storeFile),
                assetLoader = ::loadTestAsset,
                onLibraryChanged = { secondNotifyCount++ },
                autoUpgradeModels = true,
                autoUpgradeDelayMs = 0L,
            )
            try {
                assertFalse(secondEngine.isAutoUpgradeRunningForTest)
                assertEquals(0, secondNotifyCount)
                assertEquals(
                    CustomWakeModel.CURRENT_TRAINER_VERSION,
                    secondEngine.store.library.profile(1).model?.trainerVersion,
                )
            } finally {
                secondEngine.close()
            }
        } finally {
            dir.deleteRecursively()
        }
    }
}
