package jp.nuits.echomuse.customwake

import kotlinx.coroutines.runBlocking
import org.json.JSONObject
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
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
                pipeline.feedPcm(chunk, 16_000, ByteArray(0)) { v, _ ->
                    assertArrayEquals(direct[count16++], v, 0.00001f)
                }
            }
            assertEquals(25, count16)
        }

        fun power(freq: Double): Double {
            val input = ShortArray(24_000) { (9000 * sin(2 * PI * it * freq / 24_000)).toInt().toShort() }
            var power = 0.0
            Downsample24k().feed(input, input.size) { frame -> power = frame.sumOf { it.toDouble() * it } }
            return power
        }
        assertTrue(power(1000.0) > power(10_000.0) * 1000)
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
}
