package jp.nuits.echomuse.customwake

/**
 * Pure state-plan builder for hands-free guided continuous enrollment:
 * 5 close-range wake-word takes -> 5s step-back countdown -> 3 far-field wake-word takes ->
 * 3s transition countdown -> 2 everyday non-wake-word speech takes (4s each).
 */
sealed class GuidedStep {
    data class Countdown(
        val kind: CountdownKind,
        val seconds: Int,
    ) : GuidedStep()

    data class RecordNear(
        val index: Int,
        val total: Int,
    ) : GuidedStep()

    data class RecordFar(
        val index: Int,
        val total: Int,
    ) : GuidedStep()

    data class RecordTalk(
        val index: Int,
        val total: Int,
    ) : GuidedStep()
}

enum class CountdownKind {
    MOVE_FAR,
    SWITCH_TO_TALK,
}

object GuidedEnrollment {
    const val MOVE_FAR_SECONDS = 5
    const val SWITCH_TALK_SECONDS = 3
    const val MAX_AUTO_RETRIES_PER_STEP = 2

    fun remainingGuidedClips(speaker: Speaker): Int {
        val remNear = (GUIDED_NEAR_CLIPS - speaker.clips.size).coerceAtLeast(0)
        val alreadyFar = (speaker.clips.size - GUIDED_NEAR_CLIPS).coerceAtLeast(0)
        val remFar = (GUIDED_FAR_CLIPS - alreadyFar).coerceAtLeast(0)
        val remTalk = (GUIDED_TALK_CLIPS - speaker.talkClips.size).coerceAtLeast(0)
        return remNear + remFar + remTalk
    }

    fun remainingGuidedClips(draft: SpeakerDraft): Int = remainingGuidedClips(draft.asSpeaker())

    fun buildPlan(speaker: Speaker): List<GuidedStep> {
        val steps = ArrayList<GuidedStep>(12)
        val existingWake = speaker.clips.size
        val nearStart = existingWake.coerceAtMost(GUIDED_NEAR_CLIPS)
        for (i in nearStart until GUIDED_NEAR_CLIPS) {
            steps.add(GuidedStep.RecordNear(index = i + 1, total = GUIDED_NEAR_CLIPS))
        }

        val existingFar = (existingWake - GUIDED_NEAR_CLIPS).coerceAtLeast(0).coerceAtMost(GUIDED_FAR_CLIPS)
        if (existingFar < GUIDED_FAR_CLIPS) {
            steps.add(GuidedStep.Countdown(CountdownKind.MOVE_FAR, MOVE_FAR_SECONDS))
            for (i in existingFar until GUIDED_FAR_CLIPS) {
                steps.add(GuidedStep.RecordFar(index = i + 1, total = GUIDED_FAR_CLIPS))
            }
        }

        val existingTalk = speaker.talkClips.size.coerceAtMost(GUIDED_TALK_CLIPS)
        if (existingTalk < GUIDED_TALK_CLIPS) {
            steps.add(GuidedStep.Countdown(CountdownKind.SWITCH_TO_TALK, SWITCH_TALK_SECONDS))
            for (i in existingTalk until GUIDED_TALK_CLIPS) {
                steps.add(GuidedStep.RecordTalk(index = i + 1, total = GUIDED_TALK_CLIPS))
            }
        }
        return steps
    }

    fun buildPlan(draft: SpeakerDraft): List<GuidedStep> = buildPlan(draft.asSpeaker())
}
