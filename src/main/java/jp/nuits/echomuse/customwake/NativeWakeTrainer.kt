package jp.nuits.echomuse.customwake

internal fun interface NativeEpochCallback {
    fun onEpochDone()
}

internal object NativeWakeTrainer {
    const val TOTAL_WEIGHTS = WAKE_CHANNELS * PROJ_DIM + PROJ_DIM + PROJ_INPUTS * HIDDEN_DIM + HIDDEN_DIM + HIDDEN_DIM + 1

    val isAvailable: Boolean = try {
        val explicitPath = System.getProperty("custom.wake.jni.path")
        if (!explicitPath.isNullOrBlank()) {
            System.load(explicitPath)
            true
        } else {
            System.loadLibrary("custom_wake_trainer")
            true
        }
    } catch (_: UnsatisfiedLinkError) {
        false
    }

    fun unpackHead(weights: FloatArray): BottleneckHead {
        require(weights.size >= TOTAL_WEIGHTS)
        var off = 0
        val pw = weights.copyOfRange(off, off + WAKE_CHANNELS * PROJ_DIM)
        off += WAKE_CHANNELS * PROJ_DIM
        val pb = weights.copyOfRange(off, off + PROJ_DIM)
        off += PROJ_DIM
        val w1 = weights.copyOfRange(off, off + PROJ_INPUTS * HIDDEN_DIM)
        off += PROJ_INPUTS * HIDDEN_DIM
        val b1 = weights.copyOfRange(off, off + HIDDEN_DIM)
        off += HIDDEN_DIM
        val w2 = weights.copyOfRange(off, off + HIDDEN_DIM)
        off += HIDDEN_DIM
        val b2 = weights[off]
        return BottleneckHead(pw, pb, w1, b1, w2, b2)
    }

    fun packHead(head: BottleneckHead): FloatArray {
        val out = FloatArray(TOTAL_WEIGHTS)
        packHeadInto(head, out, 0)
        return out
    }

    fun packHeadInto(head: BottleneckHead, dest: FloatArray, destOffset: Int) {
        var off = destOffset
        head.pw.copyInto(dest, off); off += head.pw.size
        head.pb.copyInto(dest, off); off += head.pb.size
        head.w1.copyInto(dest, off); off += head.w1.size
        head.b1.copyInto(dest, off); off += head.b1.size
        head.w2.copyInto(dest, off); off += head.w2.size
        dest[off] = head.b2
    }

    fun packHeads(heads: List<BottleneckHead>): FloatArray {
        val out = FloatArray(heads.size * TOTAL_WEIGHTS)
        for (i in heads.indices) {
            packHeadInto(heads[i], out, i * TOTAL_WEIGHTS)
        }
        return out
    }

    @JvmStatic
    external fun nativeTrainSingleHead(
        seed: Int,
        negPackBytes: ByteArray,
        trainClipStarts: IntArray,
        trainClipSteps: IntArray,
        normLut: FloatArray,
        speakerWindows: FloatArray,
        speakerWinCounts: IntArray,
        corePos: FloatArray,
        coreCount: Int,
        alignedSpeechEnd: Int,
        bgFrame: FloatArray,
        localClips: FloatArray,
        localClipOffsets: IntArray,
        localClipSteps: IntArray,
        hhClipCount: Int,
        talkClipCount: Int,
        simClipCount: Int,
        posTarget: Int,
        stage1Epochs: Int,
        stage2Epochs: Int,
        stage3Epochs: Int,
        outWeights: FloatArray,
        cancelFlag: IntArray,
        progressCallback: NativeEpochCallback?,
    ): Int

    @JvmStatic
    external fun nativeTrainHead(
        seed: Int,
        negPackBytes: ByteArray,
        trainClipStarts: IntArray,
        trainClipSteps: IntArray,
        normBias: FloatArray,
        normScale: FloatArray,
        speakerWindows: FloatArray,
        speakerWinCounts: IntArray,
        corePos: FloatArray,
        coreCount: Int,
        alignedSpeechEnd: Int,
        bgFrame: FloatArray,
        localClips: FloatArray,
        localClipOffsets: IntArray,
        localClipSteps: IntArray,
        hhClipCount: Int,
        talkClipCount: Int,
        simClipCount: Int,
        posTarget: Int,
        stage1Epochs: Int,
        stage2Epochs: Int,
        stage3Epochs: Int,
        initWeights: FloatArray?,
        outWeights: FloatArray,
        cancelFlag: IntArray,
        progressCallback: NativeEpochCallback?,
    ): Int

    @JvmStatic
    external fun nativeScoreValPack(
        negPackBytes: ByteArray,
        valClipStarts: IntArray,
        valClipSteps: IntArray,
        normLut: FloatArray,
        weights: FloatArray,
        outScores: FloatArray,
    ): Int

    @JvmStatic
    external fun nativeScoreValPackEnsemble(
        negPackBytes: ByteArray,
        valClipStarts: IntArray,
        valClipSteps: IntArray,
        normBias: FloatArray,
        normScale: FloatArray,
        packedHeads: FloatArray,
        headCount: Int,
        outScores: FloatArray,
    ): Int
}
