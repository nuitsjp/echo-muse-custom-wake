package jp.nuits.echomuse.customwake

import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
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
        val v2 = CustomWakeModel.parse(sampleV2ModelJson(85))
        assertEquals(85, v2.threshold)
        assertEquals(1, v2.headCount)
        assertEquals(MODEL_VERSION_SINGLE, v2.toJson().getInt("version"))

        val frame = FloatArray(96).apply { this[95] = 1f }
        val scorerV2 = EnsembleScorer(v2)
        assertEquals(0f, scorerV2.append(frame), 0f)
        assertEquals(0.952574f, scorerV2.append(frame), 0.00001f)
        assertEquals(0.047426f, scorerV2.append(FloatArray(96)), 0.00001f)
        assertEquals(0.952574f, scorerV2.peak, 0.00001f)

        val window = FloatArray(WAKE_INPUTS).apply { this[lastIndex] = 1f }
        assertEquals(0.952574f, v2.score(window), 0.00001f)

        val headA = v2.heads.single()
        val headB = BottleneckHead(
            pw = FloatArray(96 * 16),
            pb = FloatArray(16),
            w1 = FloatArray(256 * 32),
            b1 = FloatArray(32),
            w2 = FloatArray(32),
            b2 = 0f,
        )
        val headC = BottleneckHead(
            pw = FloatArray(96 * 16),
            pb = FloatArray(16),
            w1 = FloatArray(256 * 32),
            b1 = FloatArray(32),
            w2 = FloatArray(32),
            b2 = -10f,
        )
        val headD = BottleneckHead(
            pw = FloatArray(96 * 16),
            pb = FloatArray(16),
            w1 = FloatArray(256 * 32),
            b1 = FloatArray(32),
            w2 = FloatArray(32),
            b2 = -10f,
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
        assertEquals(4, parsedV3.headCount)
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

        val dropped = reloaded.dropLastClip()
        assertEquals(5, dropped.clips.size)
        assertTrue(dropped.variantsFor(5).isEmpty())

        file.delete()
        dir.delete()
    }

    @Test fun guidedEnrollmentBuildsFullAndRemainingPlansForSpeakersAndDrafts() {
        val fresh = SpeakerDraft(alias = "パパ")
        assertEquals(10, GuidedEnrollment.remainingGuidedClips(fresh))
        val fullPlan = GuidedEnrollment.buildPlan(fresh)
        assertEquals(12, fullPlan.size)
        assertTrue(fullPlan[0] is GuidedStep.RecordNear)
        assertTrue(fullPlan[5] is GuidedStep.Countdown)
        assertTrue(fullPlan[6] is GuidedStep.RecordFar)
        assertTrue(fullPlan[9] is GuidedStep.Countdown)
        assertTrue(fullPlan[10] is GuidedStep.RecordTalk)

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
        val decodedSlice = out1.primaryClip.unpackClipFrames()
        assertEquals(5f, decodedSlice[0], 0f)
        assertEquals(22f, decodedSlice[(18 - 1) * WAKE_CHANNELS], 0f)
        assertNotNull(out1.slice16k)
        assertTrue(out1.slice16k!!.any { it != 0.toShort() })
        out1.zeroPcm()
        assertTrue(out1.slice16k!!.all { it == 0.toShort() })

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

        val neg = CaptureRequest(negative = true)
        repeat(ENROLL_NEGATIVE_STEPS) { neg.append(FloatArray(96), 0f) }
        val negOut = neg.result.await()
        assertNull(negOut.slice16k)
        assertEquals(ENROLL_NEGATIVE_STEPS * 96 * 4, Base64.getDecoder().decode(negOut.primaryClip).size)
    }

    @Test fun wakeEngineDraftCommitAssetCheckAndTypedCrudWorkCleanly() {
        val dir = createTempDirectory().toFile()
        val file = File(dir, "wake.json")
        var notifications = 0
        val assets = mapOf(
            "melspectrogram.onnx" to byteArrayOf(1),
            "embedding_model.onnx" to byteArrayOf(2),
            "negatives.bin" to byteArrayOf(3),
            "silero_vad_16k_op15.onnx" to byteArrayOf(4),
        )
        val engine = WakeEngine(
            store = WakeStore(file),
            assetLoader = { name -> assets[name] ?: throw IllegalArgumentException("missing $name") },
            onLibraryChanged = { notifications++ },
        )

        // Asset check passes when all 4 assets exist and fails fast when one is missing
        engine.verifyRequiredAssets()
        val brokenEngine = WakeEngine(
            store = WakeStore(File(dir, "other.json")),
            assetLoader = { name -> if (name == "negatives.bin") byteArrayOf(1) else error("missing") },
        )
        assertThrows(IllegalStateException::class.java) { brokenEngine.verifyRequiredAssets() }

        // Draft commit atomically writes profile + speaker + household sounds only on commit
        var draft = SpeakerDraft(alias = "パパ")
        repeat(5) { idx -> draft = draft.appendUtterance(EnrolledUtterance("clip$idx", listOf("aug$idx"))) }
        draft = draft.appendTalkClip("talk1").appendTalkClip("talk2")

        // Before commit, library is untouched
        assertTrue(engine.store.library.profiles.isEmpty())
        val created = engine.commitNewProfile(
            name = "へいくろすけ",
            draft = draft,
            newHouseholdSounds = listOf("hh1", "hh2", "hh3"),
            replaceExisting = true,
        )
        assertEquals("へいくろすけ", created.name)
        assertEquals(1, created.speakers.size)
        assertEquals(5, created.speakers.single().clips.size)
        assertEquals(3, engine.store.library.householdSounds.size)

        // Add second speaker atomically
        var draft2 = SpeakerDraft(alias = "ママ")
        repeat(5) { idx -> draft2 = draft2.appendUtterance(EnrolledUtterance("m$idx")) }
        val updated = engine.commitAddedSpeaker(created.number, draft2)
        assertEquals(2, updated.speakers.size)

        // Rename, sensitivity, select, live-test state, remove speaker
        val trainedModel = CustomWakeModel.parse(sampleV2ModelJson(80))
        engine.updateLibrary { lib ->
            lib.update(created.number) { p ->
                p.copy(model = trainedModel, threshold = 80, recommendedThreshold = 80, sensitivityLevel = 3)
            }
        }
        engine.selectProfile(created.number)
        assertEquals(created.number, engine.state.value.activeProfile?.number)

        engine.renameProfile(created.number, "ねえくろすけ")
        engine.renameSpeaker(created.number, 1, "お父さん")
        assertEquals("ねえくろすけ", engine.store.library.profile(created.number).name)
        assertEquals("お父さん", engine.store.library.profile(created.number).speaker(1).alias)

        engine.setSensitivityLevel(created.number, 4)
        assertEquals(WakeSensitivity.thresholdForLevel(80, 4), engine.store.library.profile(created.number).threshold)
        assertEquals(
            WakeSensitivity.thresholdForLevel(80, 4),
            engine.store.library.profile(created.number).model?.threshold,
        )

        // withThreshold updates profile.threshold, sensitivityLevel, and model.threshold together
        engine.updateLibrary { lib -> lib.update(created.number) { it.withThreshold(76) } }
        val tuned = engine.store.library.profile(created.number)
        assertEquals(76, tuned.threshold)
        assertEquals(76, tuned.model?.threshold)
        assertEquals(WakeSensitivity.levelForThreshold(80, 76), tuned.sensitivityLevel)

        // applyTrainedCandidate with select = false keeps current standard (null) selection
        engine.selectProfile(null)
        val candidate = TrainedCandidate(
            modelNumber = created.number,
            name = tuned.name,
            aliases = emptyMap(),
            model = trainedModel,
            evaluation = TrainingEvaluation(
                speakerHits = mapOf(1 to 0.95f),
                minSpeakerHit = 0.95f,
                householdMax = 0.1f,
                talkMax = 0.1f,
                similarMax = null,
                genericMax = 0.2f,
                recommendedThreshold = 82,
            ),
        )
        engine.applyTrainedCandidate(candidate, cutoff = 82, select = false)
        assertNull(engine.store.library.activeNumber)
        assertEquals(82, engine.store.library.profile(created.number).threshold)
        assertEquals(82, engine.store.library.profile(created.number).model?.threshold)
        engine.applyTrainedCandidate(candidate, cutoff = 81, select = true)
        assertEquals(created.number, engine.store.library.activeNumber)
        assertEquals(81, engine.store.library.profile(created.number).model?.threshold)

        engine.startLiveTest(trainedModel, 75)
        assertTrue(engine.isLiveTestActive)
        assertTrue(engine.isSessionActive)
        engine.stopLiveTest()
        assertFalse(engine.isLiveTestActive)

        engine.removeSpeaker(created.number, 2)
        assertEquals(1, engine.store.library.profile(created.number).speakers.size)
        engine.removeSpeaker(created.number, 1, removeEmptyProfile = true)
        assertTrue(engine.store.library.profiles.isEmpty())
        assertTrue(notifications >= 7)

        engine.close()
        brokenEngine.close()
        file.delete()
        File(dir, "other.json").delete()
        dir.delete()
    }
}
