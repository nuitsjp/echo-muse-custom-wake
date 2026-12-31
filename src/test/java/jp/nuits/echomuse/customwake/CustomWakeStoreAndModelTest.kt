package jp.nuits.echomuse.customwake

import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.Base64
import kotlin.io.path.createTempDirectory

internal fun sampleV2ModelJson(threshold: Int = 82) = JSONObject()
    .put("version", MODEL_VERSION_SINGLE)
    .put("extractor", WAKE_EXTRACTOR)
    .put("threshold", threshold)
    .put("center", FloatArray(96).packedBase64())
    .put("scale", FloatArray(96) { 1f }.packedBase64())
    .put("pw", FloatArray(96 * 16).apply { this[95 * 16 + 15] = 1f }.packedBase64())
    .put("pb", FloatArray(16).packedBase64())
    .put("w1", FloatArray(256 * 32).apply { this[255 * 32 + 31] = 2f }.packedBase64())
    .put("b1", FloatArray(32).packedBase64())
    .put("w2", FloatArray(32).apply { this[31] = 3f }.packedBase64())
    .put("b2", floatArrayOf(-3f).packedBase64())

class CustomWakeStoreAndModelTest {

    @Test fun legacyV2AndNewV3EnsembleModelsParseAndScoreConsistently() {
        // 1. Legacy v2 single-head compatibility (preserves existing device data!)
        val v2 = CustomWakeModel.parse(sampleV2ModelJson(85))
        assertEquals(85, v2.threshold)
        assertEquals(1, v2.heads.size)
        assertEquals(MODEL_VERSION_SINGLE, v2.toJson().getInt("version"))

        val frame = FloatArray(96).apply { this[95] = 1f }
        val scorerV2 = EnsembleScorer(v2)
        // Frame 1 warm-fills all 16 ring slots (pairwise min with previous=0f -> 0f); frame 2 scores immediately!
        assertEquals(0f, scorerV2.append(frame), 0f)
        assertEquals(0.952574f, scorerV2.append(frame), 0.00001f)
        assertEquals(0.047426f, scorerV2.append(FloatArray(96)), 0.00001f)
        assertEquals(0.952574f, scorerV2.peak, 0.00001f)

        val window = FloatArray(WAKE_INPUTS).apply { this[lastIndex] = 1f }
        assertEquals(0.952574f, v2.score(window), 0.00001f)

        // 2. New v3 4-head ensemble JSON round-trip and upper-trimmed mean (drops highest outlier head)
        val headA = v2.heads.single() // ~0.952574 on window
        val headB = BottleneckHead(
            pw = FloatArray(96 * 16),
            pb = FloatArray(16),
            w1 = FloatArray(256 * 32),
            b1 = FloatArray(32),
            w2 = FloatArray(32),
            b2 = 0f, // sigmoid(0) = 0.5
        )
        val headC = BottleneckHead(
            pw = FloatArray(96 * 16),
            pb = FloatArray(16),
            w1 = FloatArray(256 * 32),
            b1 = FloatArray(32),
            w2 = FloatArray(32),
            b2 = -10f, // sigmoid(-10) ~ 0.000045
        )
        val headD = BottleneckHead(
            pw = FloatArray(96 * 16),
            pb = FloatArray(16),
            w1 = FloatArray(256 * 32),
            b1 = FloatArray(32),
            w2 = FloatArray(32),
            b2 = -10f, // sigmoid(-10) ~ 0.000045
        )
        val v3 = CustomWakeModel(
            threshold = 78,
            center = FloatArray(96),
            scale = FloatArray(96) { 1f },
            heads = listOf(headA, headB, headC, headD),
        )
        val jsonV3 = v3.toJson()
        assertEquals(MODEL_VERSION_ENSEMBLE, jsonV3.getInt("version"))
        assertEquals(4, jsonV3.getJSONArray("heads").length())

        val parsedV3 = CustomWakeModel.parse(JSONObject(jsonV3.toString()))
        assertEquals(4, parsedV3.heads.size)
        // Upper-trimmed mean drops the single highest outlier (headA ~0.9526), averaging the remaining 3
        val expectedTrimmed = (0.5f + 0.00004540f + 0.00004540f) / 3f
        assertEquals(expectedTrimmed, parsedV3.score(window), 0.0001f)

        val scorerV3 = EnsembleScorer(parsedV3)
        assertEquals(0f, scorerV3.append(frame), 0f)
        assertEquals(expectedTrimmed, scorerV3.append(frame), 0.0001f)
    }

    @Test fun unreadableDataIsProtectedUntilExplicitReset() {
        val dir = createTempDirectory().toFile()
        val file = File(dir, "wake.json")
        val empty = WakeLibrary().toJson()
        for (data in listOf(
            "{",
            "{}",
            empty.put("activeNumber", 99).toString(),
            WakeLibrary().addModel("A").toJson().put("activeNumber", 1).toString(),
            WakeLibrary().toJson().put("extractor", "invalid").toString(),
        )) {
            file.writeText(data)
            val broken = WakeStore(file)
            assertTrue(broken.loadFailed)
            assertThrows(IllegalStateException::class.java) { broken.update { WakeLibrary() } }
            assertEquals(data, file.readText())
            broken.resetUnreadable()
            assertFalse(broken.loadFailed)
            assertEquals(WakeLibrary(), WakeStore(file).library)
            assertThrows(IllegalStateException::class.java) { broken.resetUnreadable() }
        }
        file.delete()
        dir.delete()
    }

    @Test fun legacyDeviceLibraryLoadsUntouchedAndSupportsAugmentedAndTalkClips() {
        // Simulate exact JSON format currently stored on the Echo Show 5 (no augmentedClips / talkClips keys)
        val legacyJson = JSONObject()
            .put("nextModel", 2)
            .put("activeNumber", 1)
            .put("extractor", WAKE_EXTRACTOR)
            .put("householdSounds", JSONArray(listOf("hh1", "hh2", "hh3")))
            .put(
                "profiles",
                JSONArray().put(
                    JSONObject()
                        .put("modelNumber", 1)
                        .put("name", "へいくろすけ")
                        .put("nextMember", 3)
                        .put(
                            "speakers",
                            JSONArray()
                                .put(JSONObject().put("number", 1).put("alias", "パパ").put("clips", JSONArray(List(5) { "p$it" })))
                                .put(JSONObject().put("number", 2).put("alias", "ママ").put("clips", JSONArray(List(5) { "m$it" }))),
                        )
                        .put("similarPhrases", JSONArray())
                        .put("model", sampleV2ModelJson(85))
                        .put("threshold", 85),
                ),
            )
        val dir = createTempDirectory().toFile()
        val file = File(dir, "family-wake.json")
        file.writeText(legacyJson.toString())

        val store = WakeStore(file)
        assertFalse(store.loadFailed)
        val lib = store.library
        assertEquals(1, lib.activeNumber)
        assertEquals("へいくろすけ", lib.active!!.name)
        assertTrue(lib.canTrain(lib.active!!))
        assertEquals(5, lib.active!!.speaker(1).clips.size)
        assertTrue(lib.active!!.speaker(1).variantsFor(0).isEmpty())
        assertTrue(lib.active!!.speaker(1).talkClips.isEmpty())

        // Append a new utterance with 3 waveform variants to legacy speaker 1 -> index 5 gets the variants
        store.update { cur ->
            cur.update(1) { p ->
                p.updateSpeaker(1) { sp ->
                    sp.appendUtterance(EnrolledUtterance("p5", listOf("v1", "v2", "v3")))
                        .appendTalkClip("talk1")
                }
            }
        }
        val reloaded = WakeStore(file).library.profile(1).speaker(1)
        assertEquals(6, reloaded.clips.size)
        assertTrue(reloaded.variantsFor(0).isEmpty())
        assertEquals(listOf("v1", "v2", "v3"), reloaded.variantsFor(5))
        assertEquals(listOf("talk1"), reloaded.talkClips)

        // Dropping last clip removes both p5 and its paired variants
        val dropped = reloaded.dropLastClip()
        assertEquals(5, dropped.clips.size)
        assertTrue(dropped.variantsFor(5).isEmpty())

        file.delete()
        dir.delete()
    }

    @Test fun guidedEnrollmentBuildsFullAndRemainingPlansAccurately() {
        val fresh = Speaker(1)
        assertEquals(10, GuidedEnrollment.remainingGuidedClips(fresh))
        val fullPlan = GuidedEnrollment.buildPlan(fresh)
        // 5 near + move countdown + 3 far + switch countdown + 2 talk = 12 steps
        assertEquals(12, fullPlan.size)
        assertTrue(fullPlan[0] is GuidedStep.RecordNear)
        assertTrue(fullPlan[5] is GuidedStep.Countdown)
        assertTrue(fullPlan[6] is GuidedStep.RecordFar)
        assertTrue(fullPlan[9] is GuidedStep.Countdown)
        assertTrue(fullPlan[10] is GuidedStep.RecordTalk)

        // Existing 5-clip member skips near-field and starts at far-field countdown
        val fiveNear = Speaker(1, "パパ", clips = List(5) { "c$it" })
        assertEquals(5, GuidedEnrollment.remainingGuidedClips(fiveNear))
        val remPlan = GuidedEnrollment.buildPlan(fiveNear)
        assertEquals(7, remPlan.size)
        assertEquals(GuidedStep.Countdown(CountdownKind.MOVE_FAR, 5), remPlan.first())

        val done = Speaker(1, "パパ", clips = List(8) { "c$it" }, talkClips = listOf("t1", "t2"))
        assertEquals(0, GuidedEnrollment.remainingGuidedClips(done))
        assertTrue(GuidedEnrollment.buildPlan(done).isEmpty())
    }

    @Test fun farFieldSpeechDetectionAndRawPcmZeroingWorkAccurately() = runBlocking {
        fun capture(
            active: List<Int>,
            noise: List<Int> = emptyList(),
            quietSpeech: Boolean = false,
            rustle: List<Int> = emptyList(),
        ): CaptureRequest {
            val req = CaptureRequest(negative = false, totalSteps = ENROLL_POSITIVE_STEPS)
            val block = FloatArray(PCM_BLOCK_16K) { 1234f }
            repeat(ENROLL_POSITIVE_STEPS) { i ->
                req.append(
                    FloatArray(96) { i.toFloat() },
                    when (i) {
                        in active -> if (quietSpeech) 260f else 5000f
                        in rustle -> 600f
                        in noise -> 9_000_000f
                        else -> 100f
                    },
                    block,
                )
            }
            return req
        }

        val voice = listOf(9, 10, 11, 14, 15, 16)
        val out1 = capture(voice).result.await()
        val out2 = capture(voice, noise = listOf(33, 34)).result.await()
        val outQuiet = capture(voice, quietSpeech = true).result.await()
        assertEquals(out1.primaryClip, out2.primaryClip)
        assertEquals(out1.primaryClip, outQuiet.primaryClip)
        // Verify end = last + 7 = 23 -> captured slice covers blocks [5..22], preserving trailing mel delay
        val decodedSlice = out1.primaryClip.unpackClipFrames()
        assertEquals(5f, decodedSlice[0], 0f)
        assertEquals(22f, decodedSlice[(18 - 1) * WAKE_CHANNELS], 0f)
        assertNotNull(out1.slice16k)
        assertTrue(out1.slice16k!!.any { it != 0.toShort() })
        out1.zeroPcm()
        assertTrue(out1.slice16k!!.all { it == 0.toShort() })

        // Two separate utterances, pure silence/clicks, boundary-truncated speech, or clipped audio must fail
        assertTrue(capture(voice + listOf(30, 31, 32)).result.isCompleted)
        assertThrows(UtteranceNotDetectedException::class.java) {
            runBlocking { capture(voice + listOf(30, 31, 32)).result.await() }
        }
        assertThrows(UtteranceNotDetectedException::class.java) {
            runBlocking { capture(emptyList()).result.await() }
        }
        assertThrows(UtteranceNotDetectedException::class.java) {
            runBlocking { capture(listOf(41, 42, 43, 44)).result.await() }
        }
        val clippedReq = CaptureRequest(negative = false, totalSteps = ENROLL_POSITIVE_STEPS)
        val clippedBlock = FloatArray(PCM_BLOCK_16K) { 32767f }
        repeat(ENROLL_POSITIVE_STEPS) { i ->
            clippedReq.append(
                FloatArray(96) { i.toFloat() },
                if (i in voice) 5000f else 100f,
                if (i in voice) clippedBlock else FloatArray(PCM_BLOCK_16K) { 200f },
            )
        }
        assertThrows(UtteranceNotDetectedException::class.java) {
            runBlocking { clippedReq.result.await() }
        }

        // Negative 4s capture stores 50 * 96 floats without allocating PCM slice
        val neg = CaptureRequest(negative = true)
        repeat(ENROLL_NEGATIVE_STEPS) { neg.append(FloatArray(96), 0f) }
        val negOut = neg.result.await()
        assertNull(negOut.slice16k)
        assertEquals(ENROLL_NEGATIVE_STEPS * 96 * 4, Base64.getDecoder().decode(negOut.primaryClip).size)
    }

    @Test fun wakeEngineScenarioCommandsDraftEnrollmentSensitivityAndRenameWorkCleanly() {
        val dir = createTempDirectory().toFile()
        val file = File(dir, "wake.json")
        var notifications = 0
        val drafts = mutableListOf<WakeDialogDraft?>()
        val enrollments = mutableListOf<WakeEnrollmentRequest>()
        val dummyStandard = object : StandardWakeDetector {
            override fun setSuppressed(suppressed: Boolean) {}
            override fun resetWithThreshold(cutoff: Float) {}
            override fun resetWindow(cutoff: Float) {}
            override fun reset() {}
            override fun feed24k(pcm: ShortArray, size: Int) = false
            override fun feedPcm(pcm: ByteArray, sampleRateHz: Int) = false
            override fun takePeakScore() = 0f
            override fun takePeakWindowMean() = 0f
            override fun close() {}
        }
        val engine = WakeEngine(
            store = WakeStore(file),
            loadAsset = { ByteArray(0) },
            standardDetectorFactory = { dummyStandard },
            onLibraryChanged = { notifications++ },
            onDialogDraftChanged = { drafts.add(it) },
            onEnrollmentRequested = { enrollments.add(it) },
        )

        // 1. One-question-at-a-time set_draft -> start_enrollment
        val draft1 = engine.executeCommand(
            "wakeword.set_draft",
            JSONObject().put("mode", "new").put("wake_name", "へいくろすけ"),
        )
        assertTrue(draft1.getBoolean("ok"))
        assertEquals("へいくろすけ", engine.dialogDraft.value?.wakeName)
        assertEquals("", engine.dialogDraft.value?.memberName)

        engine.executeCommand(
            "wakeword.set_draft",
            JSONObject().put("member_name", "パパ"),
        )
        assertEquals("へいくろすけ", engine.dialogDraft.value?.wakeName)
        assertEquals("パパ", engine.dialogDraft.value?.memberName)

        val enrollAck = engine.executeCommand(
            "wakeword.start_enrollment",
            JSONObject().put("mode", "new"),
        )
        assertTrue(enrollAck.getBoolean("ok"))
        assertEquals(1, enrollments.size)
        assertEquals(WakeEnrollmentMode.NEW, enrollments.single().mode)
        assertEquals("へいくろすけ", enrollments.single().wakeName)
        assertEquals("パパ", enrollments.single().memberName)
        assertNotNull(engine.consumePendingEnrollment(enrollments.single().id))
        assertNull(engine.pendingEnrollment.value)

        // 2. Configured custom profile: status, select, 5-level sensitivity, rename, remove_member
        val trainedModel = CustomWakeModel.parse(sampleV2ModelJson(80))
        engine.updateLibrary {
            it.addModel("うちの呼び名")
                .update(1) { p ->
                    p.addSpeaker("パパ")
                        .addSpeaker("ママ")
                        .copy(model = trainedModel, threshold = 80, recommendedThreshold = 80, sensitivityLevel = 3)
                }
        }

        val status = engine.executeCommand("wakeword.status", JSONObject())
        assertEquals("standard", status.getString("active_mode"))
        assertEquals("Hey Muse", status.getString("active_name"))
        assertEquals(2, status.getJSONObject("custom").getJSONArray("members").length())

        val selected = engine.executeCommand("wakeword.select", JSONObject().put("mode", "custom"))
        assertEquals("custom", selected.getString("active_mode"))
        assertEquals("うちの呼び名", engine.state.value.activeCustomLabel)

        val renamed = engine.executeCommand(
            "wakeword.rename",
            JSONObject()
                .put("wake_name", "へいくろすけ")
                .put("member_name", "パパ")
                .put("new_member_name", "お父さん"),
        )
        assertEquals("へいくろすけ", renamed.getString("active_name"))
        assertEquals(
            "お父さん",
            renamed.getJSONObject("custom").getJSONArray("members").getJSONObject(0).getString("name"),
        )

        val sens = engine.executeCommand("wakeword.set_sensitivity", JSONObject().put("level", 4))
        assertEquals(4, sens.getJSONObject("custom").getInt("sensitivity_level"))
        assertEquals(WakeSensitivity.thresholdForLevel(80, 4), engine.store.library.active!!.threshold)

        val invalidSens = assertThrows(WakeCommandException::class.java) {
            engine.executeCommand("wakeword.set_sensitivity", JSONObject().put("level", 6))
        }
        assertEquals("invalid_params", invalidSens.code)

        val removed = engine.executeCommand("wakeword.remove_member", JSONObject().put("member_name", "ママ"))
        assertTrue(removed.getBoolean("needs_retrain"))
        assertEquals(1, removed.getJSONObject("custom").getJSONArray("members").length())

        val backToStd = engine.executeCommand("wakeword.select", JSONObject().put("mode", "standard"))
        assertEquals("standard", backToStd.getString("active_mode"))
        assertEquals("Hey Muse", backToStd.getString("active_name"))
        assertTrue(notifications >= 5)
        assertTrue(drafts.size >= 2)

        engine.close()
        file.delete()
        dir.delete()
    }
}
