package jp.nuits.echomuse.customwake

import android.annotation.SuppressLint
import android.app.AlertDialog
import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.SystemClock
import android.text.TextUtils
import android.util.TypedValue
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException
import java.util.Locale
import kotlin.math.ceil
import kotlin.math.roundToInt

interface CustomWakeHost {
    val standardWakeName: String
    fun beginTuningSession(): Boolean
    fun endTuningSession()

    /**
     * Starts a Muse-guided voice wizard for [mode].
     * Returns true if the wizard started (caller closes this view so [WakeDialogView] renders);
     * returns false when offline/unavailable so this view falls back to direct local enrollment.
     */
    fun startMuseSetup(mode: WakeDialogMode): Boolean
}

/**
 * 5.5-inch Echo Show 5 (960x480) glanceable custom wake-word UI (v6):
 * - Large minimum typography (16sp+ body, 28-42sp actions, 44-52sp ring timers) with minimal prose
 * - Smooth circular ProgressRingView + full-width bottom remaining-time bar on every prep/recording/training step
 * - Single-slot top screen + dedicated Edit/Delete & Family Management screens
 */
@SuppressLint("ViewConstructor")
class CustomWakeView(
    context: Context,
    private val scope: CoroutineScope,
    private val engine: WakeEngine,
    private val host: CustomWakeHost,
) : FrameLayout(context) {

    private val bgDark = 0xFF090F21.toInt()
    private val surface = 0xFF131E36.toInt()
    private val surface2 = 0xFF1B2B4B.toInt()
    private val surfaceCyan = 0xFF112640.toInt()
    private val surfaceAmber = 0xFF282018.toInt()
    private val surfaceMint = 0xFF112C2D.toInt()
    private val borderDim = 0xFF2A3F66.toInt()
    private val borderBtn = 0xFF324973.toInt()
    private val textPrimary = 0xFFF5F9FF.toInt()
    private val textBody = 0xFFBDD0EC.toInt()
    private val textMuted = 0xFF9FB5D6.toInt()
    private val mint = 0xFF9AF4E3.toInt()
    private val cyan = 0xFF38BDF8.toInt()
    private val cyanLight = 0xFF7DD3FC.toInt()
    private val amber = 0xFFFBBF24.toInt()
    private val amberLight = 0xFFFDE68A.toInt()
    private val dangerBg = 0xFF4A1826.toInt()
    private val dangerBorder = 0xFFB93855.toInt()
    private val dangerText = 0xFFFFE4E6.toInt()
    private val ink = 0xFF05262E.toInt()

    private val library: WakeLibrary get() = engine.store.library

    private var operation: Job? = null
    private var liveHitJob: Job? = null
    private var countdownTickerJob: Job? = null
    private var dialog: AlertDialog? = null
    private var backAction: () -> Unit = ::exit

    init {
        visibility = GONE
        isClickable = true
        setBackgroundColor(bgDark)
    }

    private fun dp(v: Float): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics).roundToInt()

    private fun str(id: Int, vararg args: Any): String = context.getString(id, *args)

    private fun toast(msg: String) = Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()

    private fun toastRes(id: Int, vararg args: Any) = toast(str(id, *args))

    private fun rounded(
        color: Int,
        radiusDp: Float = 16f,
        strokeColor: Int = 0,
        strokeDp: Float = 0f,
    ) = GradientDrawable().apply {
        cornerRadius = dp(radiusDp).toFloat()
        setColor(color)
        if (strokeDp > 0f && strokeColor != 0) setStroke(dp(strokeDp).coerceAtLeast(1), strokeColor)
    }

    private fun View.setReady(ready: Boolean) {
        isEnabled = ready
        alpha = if (ready) 1f else 0.36f
    }

    private fun makeText(
        value: String,
        sp: Float = 18f,
        color: Int = textPrimary,
        bold: Boolean = false,
        center: Boolean = false,
        maxLines: Int = 2,
    ) = TextView(context).apply {
        text = value
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        setTextColor(color)
        includeFontPadding = false
        if (bold) typeface = Typeface.DEFAULT_BOLD
        gravity = if (center) Gravity.CENTER else (Gravity.START or Gravity.CENTER_VERTICAL)
        this.maxLines = maxLines
        ellipsize = TextUtils.TruncateAt.END
    }

    private fun makeBadge(
        label: String,
        bgColor: Int,
        fgColor: Int,
        sp: Float = 15.5f,
    ) = TextView(context).apply {
        text = label
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        setTextColor(fgColor)
        typeface = Typeface.DEFAULT_BOLD
        includeFontPadding = false
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        background = rounded(bgColor, 99f)
        setPadding(dp(12f), dp(5f), dp(12f), dp(5f))
    }

    private fun makeButton(
        title: String,
        bg: Int,
        fg: Int,
        stroke: Int = 0,
        sp: Float = 20f,
        heightDp: Float = 54f,
        radiusDp: Float = 14f,
        onClick: () -> Unit,
    ) = TextView(context).apply {
        text = title
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        typeface = Typeface.DEFAULT_BOLD
        gravity = Gravity.CENTER
        includeFontPadding = false
        maxLines = 1
        ellipsize = TextUtils.TruncateAt.END
        setTextColor(fg)
        background = rounded(bg, radiusDp, stroke, if (stroke != 0) 1.5f else 0f)
        minHeight = dp(heightDp)
        setPadding(dp(16f), dp(6f), dp(16f), dp(6f))
        setOnClickListener { onClick() }
    }

    /** Full-width bottom time/progress bar paired with a crisp right-aligned time label. */
    private inner class TimeBarRow(leftAction: View? = null) {
        val root = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        private val track = FrameLayout(context).apply {
            background = rounded(0xFF1B2C4D.toInt(), 99f)
        }
        private val fill = View(context).apply {
            background = rounded(cyan, 99f)
        }
        private val label = makeText("", sp = 17f, color = cyanLight, bold = true, maxLines = 1).apply {
            gravity = Gravity.END or Gravity.CENTER_VERTICAL
            setPadding(dp(12f), 0, 0, 0)
        }

        init {
            if (leftAction != null) {
                root.addView(leftAction, LinearLayout.LayoutParams(WRAP_CONTENT, dp(38f)).apply {
                    marginEnd = dp(12f)
                })
            }
            track.addView(fill, LayoutParams(0, MATCH_PARENT))
            root.addView(track, LinearLayout.LayoutParams(0, dp(14f), 1f))
            root.addView(label, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        }

        fun update(fraction: Float, color: Int, text: String, labelColor: Int = color) {
            val clamped = fraction.coerceIn(0f, 1f)
            fill.background = rounded(color, 99f)
            label.text = text
            label.setTextColor(labelColor)
            val w = track.width
            if (w > 0) {
                val target = (w * clamped).roundToInt()
                if (fill.layoutParams.width != target) {
                    fill.layoutParams = fill.layoutParams.apply { width = target }
                }
            } else {
                track.post { update(clamped, color, text, labelColor) }
            }
        }
    }

    private fun stopTicker() {
        countdownTickerJob?.cancel()
        countdownTickerJob = null
    }

    private fun buildScaffold(
        title: String,
        backLabel: String,
        onBack: () -> Unit,
        rightPill: String? = null,
        pillColor: Int = mint,
        pillBg: Int = surface2,
        pillBorder: Int = borderBtn,
        headerExtra: View? = null,
    ): LinearLayout {
        liveHitJob?.cancel()
        liveHitJob = null
        stopTicker()
        engine.stopContinuousTest()
        backAction = onBack
        removeAllViews()

        val root = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18f), dp(14f), dp(18f), dp(14f))
        }

        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val backBtn = makeButton(
            title = "← $backLabel",
            bg = surface2,
            fg = textPrimary,
            stroke = borderBtn,
            sp = 17f,
            heightDp = 42f,
            radiusDp = 12f,
            onClick = { goBack() },
        )
        header.addView(backBtn, LinearLayout.LayoutParams(WRAP_CONTENT, dp(42f)))

        val titleView = makeText(title, sp = 24f, bold = true, maxLines = 1).apply {
            setPadding(dp(12f), 0, dp(8f), 0)
        }
        header.addView(titleView, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))

        if (!rightPill.isNullOrBlank()) {
            header.addView(
                makeBadge(rightPill, pillBg, pillColor, sp = 16f).apply {
                    background = rounded(pillBg, 99f, pillBorder, 1.5f)
                    setPadding(dp(14f), dp(6f), dp(14f), dp(6f))
                },
            )
        }
        if (headerExtra != null) {
            header.addView(headerExtra)
        }

        root.addView(
            header,
            LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10f) },
        )

        val body = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
        }
        root.addView(body, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
        addView(root, LayoutParams(MATCH_PARENT, MATCH_PARENT))
        return body
    }

    fun open(adjustActiveSensitivity: Boolean = false) {
        visibility = VISIBLE
        if (!host.beginTuningSession()) {
            visibility = GONE
            toastRes(R.string.cw_unavailable)
            return
        }
        if (engine.store.loadFailed) {
            recoveryPage()
            return
        }
        val custom = library.primaryProfile
        if (adjustActiveSensitivity && custom?.model != null) {
            testPage(custom.number)
        } else {
            homePage()
        }
    }

    fun openForEnrollment(request: WakeEnrollmentRequest) {
        visibility = VISIBLE
        if (!host.beginTuningSession()) {
            visibility = GONE
            toastRes(R.string.cw_unavailable)
            return
        }
        if (engine.store.loadFailed) {
            recoveryPage()
            return
        }
        engine.clearDialogDraft()
        startLocalEnrollment(request, initialSettleMs = 950L)
    }

    fun goBack() = backAction()

    fun exit() {
        if (visibility != VISIBLE) return
        visibility = GONE
        liveHitJob?.cancel()
        liveHitJob = null
        stopTicker()
        dialog?.dismiss()
        dialog = null
        operation?.cancel()
        operation = null
        engine.clearActiveSessionState()
        scope.launch { engine.releaseAugmentResources() }
        host.endTuningSession()
        removeAllViews()
    }

    private fun sensitivityName(level: Int): String = str(
        when (level.coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)) {
            1 -> R.string.cw_sens_1_name
            2 -> R.string.cw_sens_2_name
            3 -> R.string.cw_sens_3_name
            4 -> R.string.cw_sens_4_name
            else -> R.string.cw_sens_5_name
        },
    )

    private fun persist(write: () -> Unit, done: () -> Unit) {
        if (visibility != VISIBLE) return
        operation?.cancel()
        operation = scope.launch {
            try {
                withContext(Dispatchers.IO) { write() }
                if (visibility == VISIBLE) done()
            } catch (_: IOException) {
                toastRes(R.string.cw_save_failed)
                if (engine.store.loadFailed) recoveryPage() else homePage()
            }
        }
    }

    private fun saveLibrary(change: (WakeLibrary) -> WakeLibrary, done: () -> Unit) =
        persist({ engine.updateLibrary(change) }, done)

    private fun recoveryPage() {
        val body = buildScaffold(str(R.string.cw_title), str(R.string.cw_back), ::exit)
        body.gravity = Gravity.CENTER
        body.addView(makeText(str(R.string.cw_data_error), sp = 28f, color = mint, bold = true, center = true))
        body.addView(
            makeText(str(R.string.cw_data_help), sp = 18f, color = textBody, center = true, maxLines = 2).apply {
                setPadding(dp(16f), dp(10f), dp(16f), dp(22f))
            },
        )
        val actions = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        actions.addView(
            makeButton(str(R.string.cw_cancel), bg = mint, fg = ink) { exit() },
            LinearLayout.LayoutParams(dp(190f), dp(54f)).apply { marginEnd = dp(14f) },
        )
        actions.addView(
            makeButton(str(R.string.cw_reset), bg = dangerBg, fg = dangerText, stroke = dangerBorder) {
                confirmDialog(str(R.string.cw_reset_confirm, host.standardWakeName), str(R.string.cw_reset)) {
                    persist(engine::resetUnreadableLibrary, ::homePage)
                }
            },
            LinearLayout.LayoutParams(dp(200f), dp(54f)),
        )
        body.addView(actions)
    }

    private fun confirmDialog(message: String, positiveText: String, onConfirm: () -> Unit) {
        dialog?.dismiss()
        dialog = AlertDialog.Builder(context, android.R.style.Theme_DeviceDefault_Dialog_Alert)
            .setMessage(message)
            .setNegativeButton(R.string.cw_cancel, null)
            .setPositiveButton(positiveText) { _, _ -> onConfirm() }
            .show()
    }

    // -------------------------------------------------------------------------
    // Screen ①: Top (Empty / Ready — 5.5" full-bleed 2-column grid)
    // -------------------------------------------------------------------------
    private fun homePage() {
        operation?.cancel()
        stopTicker()
        engine.clearActiveSessionState()
        val all = library
        val custom = all.primaryProfile
        val stdName = host.standardWakeName
        val body = buildScaffold(str(R.string.cw_title), str(R.string.cw_back), ::exit)

        if (custom == null) {
            val row = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }

            val leftCard = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                background = rounded(surfaceMint, 18f, mint, 1.8f)
                setPadding(dp(20f), dp(18f), dp(20f), dp(18f))
            }
            leftCard.addView(makeBadge(str(R.string.cw_badge_active), mint, ink), LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
            leftCard.addView(
                makeText(stdName, sp = 36f, bold = true, maxLines = 1).apply { setPadding(0, dp(18f), 0, dp(10f)) },
            )
            leftCard.addView(
                makeText(str(R.string.cw_std_short_desc), sp = 19f, color = textBody, maxLines = 1),
                LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f),
            )
            leftCard.addView(makeText(str(R.string.cw_std_return_note), sp = 16.5f, color = textMuted, maxLines = 1))

            val rightCard = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                background = rounded(surfaceCyan, 18f, cyan, 1.8f)
                setPadding(dp(20f), dp(18f), dp(20f), dp(18f))
            }
            rightCard.addView(
                makeBadge(str(R.string.cw_new_badge), 0x3638BDF8, cyanLight),
                LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT),
            )
            rightCard.addView(
                makeText(str(R.string.cw_new_title), sp = 30f, bold = true, maxLines = 1).apply {
                    setPadding(0, dp(14f), 0, dp(8f))
                },
            )
            rightCard.addView(
                makeText(str(R.string.cw_new_desc), sp = 19f, color = textBody, maxLines = 1),
                LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f),
            )
            rightCard.addView(
                makeButton(
                    title = str(R.string.cw_new_cta),
                    bg = cyan,
                    fg = ink,
                    sp = 21f,
                    heightDp = 64f,
                    radiusDp = 14f,
                ) { launchMuseOrLocal(WakeDialogMode.NEW) },
                LinearLayout.LayoutParams(MATCH_PARENT, dp(64f)),
            )

            row.addView(leftCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 0.86f).apply { marginEnd = dp(14f) })
            row.addView(rightCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 1.14f))
            body.addView(row, LinearLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            return
        }

        // Ready state
        val isStdActive = all.activeNumber == null
        val customLabel = all.modelLabel(custom.number, stdName)
        val memberNames = custom.speakers.joinToString("・") { sp ->
            sp.alias.ifBlank { str(R.string.cw_member_default, sp.number) }
        }
        val sensLabel = sensitivityName(custom.sensitivityLevel)

        val cols = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }

        // Left column: Hey Muse + Custom wake word switcher
        val leftCol = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }

        val stdCard = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(
                if (isStdActive) surfaceMint else surface,
                18f,
                if (isStdActive) mint else borderDim,
                1.8f,
            )
            setPadding(dp(18f), dp(14f), dp(18f), dp(14f))
            setOnClickListener {
                if (!isStdActive) {
                    saveLibrary({ it.select(null) }) {
                        toastRes(R.string.cw_toast_switched, stdName)
                        homePage()
                    }
                }
            }
        }
        stdCard.addView(makeText(stdName, sp = 24f, bold = true, maxLines = 1), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        stdCard.addView(
            makeBadge(
                str(if (isStdActive) R.string.cw_badge_active else R.string.cw_badge_switch),
                if (isStdActive) mint else surface2,
                if (isStdActive) ink else textMuted,
            ),
        )

        val customCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(
                if (!isStdActive) surfaceMint else surface,
                18f,
                if (!isStdActive) mint else borderDim,
                1.8f,
            )
            setPadding(dp(18f), dp(14f), dp(18f), dp(14f))
            setOnClickListener {
                if (custom.model != null && isStdActive) {
                    saveLibrary({ it.select(custom.number) }) {
                        toastRes(R.string.cw_toast_switched, customLabel)
                        homePage()
                    }
                } else if (custom.model == null && all.canTrain(custom)) {
                    startTraining(custom.number)
                }
            }
        }
        val customTop = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        customTop.addView(
            makeBadge(
                str(if (!isStdActive) R.string.cw_badge_active else R.string.cw_badge_switch),
                if (!isStdActive) mint else surface2,
                if (!isStdActive) ink else textMuted,
            ),
        )
        customTop.addView(View(context), LinearLayout.LayoutParams(0, 1, 1f))
        customTop.addView(makeText(str(R.string.cw_family_count, custom.speakers.size), sp = 16.5f, color = mint, bold = true, maxLines = 1))
        customCard.addView(customTop, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        customCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))
        customCard.addView(makeText(customLabel, sp = 32f, bold = true, maxLines = 1))
        customCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 0.4f))
        customCard.addView(makeText(memberNames.ifEmpty { sensLabel }, sp = 16.5f, color = textMuted, maxLines = 1))

        leftCol.addView(stdCard, LinearLayout.LayoutParams(MATCH_PARENT, 0, 0.78f).apply { bottomMargin = dp(12f) })
        leftCol.addView(customCard, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1.22f))

        // Right column: Test & Adjust + Add family / Edit & Delete
        val rightCol = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }

        val testCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(surfaceCyan, 18f, cyan, 1.8f)
            setPadding(dp(20f), dp(16f), dp(20f), dp(16f))
            setOnClickListener {
                if (custom.model != null) {
                    testPage(custom.number)
                } else if (all.canTrain(custom)) {
                    startTraining(custom.number)
                } else {
                    launchMuseOrLocal(WakeDialogMode.ADD_MEMBER)
                }
            }
        }
        val testHead = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        testHead.addView(
            makeText(str(R.string.cw_card_test_title), sp = 27f, color = 0xFFE0F2FE.toInt(), bold = true, maxLines = 1),
            LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f),
        )
        testHead.addView(makeText("→", sp = 28f, color = cyan, bold = true, maxLines = 1))
        testCard.addView(testHead, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        testCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))

        val miniRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        for (lv in 1..5) {
            miniRow.addView(
                View(context).apply {
                    background = rounded(if (lv <= custom.sensitivityLevel) mint else 0xFF23375E.toInt(), 4f)
                },
                LinearLayout.LayoutParams(dp(22f), dp(9f)).apply { marginEnd = dp(5f) },
            )
        }
        miniRow.addView(
            makeText(sensLabel, sp = 18.5f, color = mint, bold = true, maxLines = 1).apply {
                setPadding(dp(8f), 0, 0, 0)
            },
        )
        testCard.addView(miniRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        val bottomCards = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }

        val addCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(surface, 18f, borderDim, 1.8f)
            setPadding(dp(16f), dp(14f), dp(16f), dp(14f))
            setOnClickListener { launchMuseOrLocal(WakeDialogMode.ADD_MEMBER) }
        }
        addCard.addView(makeBadge(str(R.string.cw_card_add_badge), 0x3638BDF8, cyanLight, sp = 14.5f), LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        addCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))
        addCard.addView(makeText(str(R.string.cw_card_add_title), sp = 22f, bold = true, maxLines = 1))

        val manageCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(surface, 18f, borderDim, 1.8f)
            setPadding(dp(16f), dp(14f), dp(16f), dp(14f))
            setOnClickListener { managePage(custom.number) }
        }
        manageCard.addView(makeBadge(str(R.string.cw_card_manage_badge), surface2, textMuted, sp = 14.5f), LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        manageCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))
        manageCard.addView(makeText(str(R.string.cw_card_manage_title), sp = 22f, bold = true, maxLines = 1))

        bottomCards.addView(addCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 1.0f).apply { marginEnd = dp(12f) })
        bottomCards.addView(manageCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 1.0f))

        rightCol.addView(testCard, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1.06f).apply { bottomMargin = dp(12f) })
        rightCol.addView(bottomCards, LinearLayout.LayoutParams(MATCH_PARENT, 0, 0.94f))

        cols.addView(leftCol, LinearLayout.LayoutParams(0, MATCH_PARENT, 0.88f).apply { marginEnd = dp(14f) })
        cols.addView(rightCol, LinearLayout.LayoutParams(0, MATCH_PARENT, 1.12f))
        body.addView(cols, LinearLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
    }

    // -------------------------------------------------------------------------
    // Screen ①-B: Edit & Delete (2x2 large 5.5" cards) + Family Management
    // -------------------------------------------------------------------------
    private fun managePage(modelNumber: Int) {
        val profile = library.profileOrNull(modelNumber) ?: return homePage()
        val label = library.modelLabel(profile.number, host.standardWakeName)
        val body = buildScaffold(
            title = str(R.string.cw_manage_title),
            backLabel = str(R.string.cw_back),
            onBack = ::homePage,
            rightPill = label,
        )

        fun makeActionCard(
            badge: String,
            badgeBg: Int,
            badgeFg: Int,
            title: String,
            cardBg: Int,
            cardBorder: Int,
            onClick: () -> Unit,
        ) = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(cardBg, 18f, cardBorder, 1.8f)
            setPadding(dp(18f), dp(14f), dp(18f), dp(14f))
            setOnClickListener { onClick() }
            addView(makeBadge(badge, badgeBg, badgeFg, sp = 15f), LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
            addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))
            addView(makeText(title, sp = 24f, bold = true, maxLines = 1))
        }

        val topRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        topRow.addView(
            makeActionCard(
                badge = str(R.string.cw_manage_edit_badge),
                badgeBg = 0x3638BDF8,
                badgeFg = cyanLight,
                title = str(R.string.cw_manage_edit_title),
                cardBg = surfaceCyan,
                cardBorder = cyan,
            ) { launchMuseOrLocal(WakeDialogMode.EDIT) },
            LinearLayout.LayoutParams(0, MATCH_PARENT, 1f).apply { marginEnd = dp(12f) },
        )
        topRow.addView(
            makeActionCard(
                badge = str(R.string.cw_manage_members_badge, profile.speakers.size),
                badgeBg = 0x2E9AF4E3,
                badgeFg = mint,
                title = str(R.string.cw_manage_members_title),
                cardBg = surface,
                cardBorder = borderDim,
            ) { membersPage(modelNumber) },
            LinearLayout.LayoutParams(0, MATCH_PARENT, 1f),
        )

        val bottomRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        bottomRow.addView(
            makeActionCard(
                badge = str(R.string.cw_manage_recreate_badge),
                badgeBg = 0x36FBBF24,
                badgeFg = amberLight,
                title = str(R.string.cw_manage_recreate_title),
                cardBg = surfaceAmber,
                cardBorder = amber,
            ) { launchMuseOrLocal(WakeDialogMode.NEW) },
            LinearLayout.LayoutParams(0, MATCH_PARENT, 1f).apply { marginEnd = dp(12f) },
        )
        bottomRow.addView(
            makeActionCard(
                badge = str(R.string.cw_manage_erase_badge),
                badgeBg = 0x44B93855,
                badgeFg = dangerText,
                title = str(R.string.cw_manage_erase_title),
                cardBg = dangerBg,
                cardBorder = dangerBorder,
            ) {
                confirmDialog(
                    str(R.string.cw_erase_confirm_title, host.standardWakeName),
                    str(R.string.cw_delete),
                ) {
                    saveLibrary({ WakeLibrary() }) {
                        toastRes(R.string.cw_toast_erased, host.standardWakeName)
                        homePage()
                    }
                }
            },
            LinearLayout.LayoutParams(0, MATCH_PARENT, 1f),
        )

        body.addView(topRow, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(12f) })
        body.addView(bottomRow, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
    }

    private fun membersPage(modelNumber: Int) {
        val profile = library.profileOrNull(modelNumber) ?: return homePage()
        val label = library.modelLabel(profile.number, host.standardWakeName)
        val body = buildScaffold(
            title = str(R.string.cw_members_title),
            backLabel = str(R.string.cw_back),
            onBack = { managePage(modelNumber) },
            rightPill = label,
        )

        val list = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        for (speaker in profile.speakers) {
            val spName = speaker.alias.ifBlank { str(R.string.cw_member_default, speaker.number) }
            val row = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = rounded(surface, 16f, borderDim, 1.5f)
                setPadding(dp(20f), dp(14f), dp(16f), dp(14f))
            }
            val info = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
            info.addView(makeText(spName, sp = 24f, bold = true, maxLines = 1))
            info.addView(
                makeText(str(R.string.cw_members_clips, speaker.clips.size), sp = 16f, color = textMuted, maxLines = 1)
                    .apply { setPadding(0, dp(3f), 0, 0) },
            )
            row.addView(info, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            row.addView(
                makeButton(
                    title = str(R.string.cw_delete),
                    bg = dangerBg,
                    fg = dangerText,
                    stroke = dangerBorder,
                    sp = 18f,
                    heightDp = 46f,
                    radiusDp = 12f,
                ) {
                    val isLast = profile.speakers.size <= 1
                    val msg = if (isLast) {
                        str(R.string.cw_member_remove_last_confirm, spName, host.standardWakeName)
                    } else {
                        str(R.string.cw_member_remove_confirm, spName)
                    }
                    confirmDialog(msg, str(R.string.cw_delete)) {
                        saveLibrary({ lib ->
                            val after = lib.update(modelNumber) { it.removeSpeaker(speaker.number) }
                            if (after.profile(modelNumber).speakers.isEmpty()) after.removeModel(modelNumber) else after
                        }) {
                            val updated = library.profileOrNull(modelNumber)
                            if (updated == null) {
                                homePage()
                            } else if (library.canTrain(updated)) {
                                startTraining(modelNumber)
                            } else {
                                membersPage(modelNumber)
                            }
                        }
                    }
                },
                LinearLayout.LayoutParams(dp(120f), dp(46f)),
            )
            list.addView(row, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10f) })
        }

        val scroll = ScrollView(context).apply {
            isScrollbarFadingEnabled = false
            addView(list, LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }
        body.addView(scroll, LinearLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
    }

    private fun launchMuseOrLocal(mode: WakeDialogMode) {
        if (host.startMuseSetup(mode)) {
            visibility = GONE
            liveHitJob?.cancel()
            liveHitJob = null
            stopTicker()
            operation?.cancel()
            operation = null
            removeAllViews()
            return
        }
        if (mode == WakeDialogMode.EDIT) {
            toastRes(R.string.cw_unavailable)
            return
        }
        val enrollMode = if (mode == WakeDialogMode.ADD_MEMBER) WakeEnrollmentMode.ADD_MEMBER else WakeEnrollmentMode.NEW
        val existingName = if (enrollMode == WakeEnrollmentMode.ADD_MEMBER) library.primaryProfile?.name.orEmpty() else ""
        startLocalEnrollment(
            WakeEnrollmentRequest(
                id = 0L,
                mode = enrollMode,
                wakeName = existingName,
                memberName = "",
                phrase = "",
            ),
        )
    }

    // -------------------------------------------------------------------------
    // Local Hands-Free Enrollment Router
    // -------------------------------------------------------------------------
    private fun startLocalEnrollment(request: WakeEnrollmentRequest, initialSettleMs: Long = 0L) {
        operation?.cancel()
        stopTicker()
        engine.clearActiveSessionState()

        when (request.mode) {
            WakeEnrollmentMode.SIMILAR_PHRASE -> {
                val target = library.primaryProfile
                if (target == null) {
                    homePage()
                    return
                }
                similarPhrasePage(target.number, request.phrase, initialSettleMs)
            }
            WakeEnrollmentMode.ADD_MEMBER -> {
                val target = library.primaryProfile
                if (target == null) {
                    startLocalEnrollment(request.copy(mode = WakeEnrollmentMode.NEW), initialSettleMs)
                    return
                }
                val newMemberNum = target.nextMember
                val alias = request.memberName.trim()
                saveLibrary({ lib ->
                    lib.update(target.number) { p -> p.addSpeaker(alias) }
                }) {
                    if (library.householdSounds.size < MIN_HOUSEHOLD_SOUNDS) {
                        roomNoisePage(target.number, newMemberNum, request.wakeName.ifBlank { target.name }, initialSettleMs)
                    } else {
                        voiceEnrollmentPage(target.number, newMemberNum, displayWakeName = target.name, initialSettleMs = initialSettleMs)
                    }
                }
            }
            WakeEnrollmentMode.NEW -> {
                val chosenWake = request.wakeName.trim()
                val storedName = chosenWake.ifBlank { str(R.string.cw_fallback_wake_name) }
                val alias = request.memberName.trim()
                var createdModelNum = 0
                var createdMemberNum = 0
                saveLibrary({ lib ->
                    val cleared = lib.clearCustomProfiles()
                    val modelNum = cleared.nextModel
                    createdModelNum = modelNum
                    cleared.addModel(storedName).update(modelNum) { p ->
                        createdMemberNum = p.nextMember
                        p.addSpeaker(alias)
                    }
                }) {
                    if (library.householdSounds.size < MIN_HOUSEHOLD_SOUNDS) {
                        roomNoisePage(createdModelNum, createdMemberNum, chosenWake, initialSettleMs)
                    } else {
                        voiceEnrollmentPage(createdModelNum, createdMemberNum, displayWakeName = chosenWake, initialSettleMs = initialSettleMs)
                    }
                }
            }
        }
    }

    /** Runs a smooth 60ms countdown on the ring + bottom bar (draining 1 -> 0). */
    private suspend fun runPrepCountdown(
        durationMs: Long,
        ring: ProgressRingView,
        timeBar: TimeBarRow,
        playTicks: Boolean = false,
    ) {
        val totalSec = (durationMs / 1000f).coerceAtLeast(0.5f)
        val start = SystemClock.elapsedRealtime()
        var lastCeil = Int.MAX_VALUE
        while (true) {
            val elapsed = SystemClock.elapsedRealtime() - start
            val remMs = (durationMs - elapsed).coerceAtLeast(0L)
            val remSec = remMs / 1000f
            val secInt = ceil(remSec).toInt().coerceAtLeast(1)
            val frac = (remMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f)
            ring.configure(
                progress = frac,
                ringColor = amber,
                trackColor = 0xFF2A251B.toInt(),
                primaryText = secInt.toString(),
                secondaryText = str(R.string.cw_ring_start_in),
                primarySp = 48f,
                secondarySp = 15.5f,
            )
            timeBar.update(frac, amber, str(R.string.cw_bar_start_in, secInt), amberLight)
            if (playTicks && secInt < lastCeil && lastCeil != Int.MAX_VALUE) {
                WakeCuePlayer.playTick()
            }
            lastCeil = secInt
            if (remMs <= 0L) break
            delay(65L)
        }
    }

    /** Starts an async 65ms live countdown ticker synced to an active mic capture window. */
    private fun startCaptureTicker(
        durationMs: Long,
        ring: ProgressRingView,
        timeBar: TimeBarRow,
        color: Int,
        trackColor: Int,
        labelColor: Int,
    ) {
        stopTicker()
        val start = SystemClock.elapsedRealtime()
        countdownTickerJob = scope.launch {
            while (isActive) {
                val elapsed = SystemClock.elapsedRealtime() - start
                val remMs = (durationMs - elapsed).coerceAtLeast(0L)
                val frac = (remMs.toFloat() / durationMs.toFloat()).coerceIn(0f, 1f)
                val remStr = String.format(Locale.ROOT, "%.1f", remMs / 1000f)
                ring.configure(
                    progress = frac,
                    ringColor = color,
                    trackColor = trackColor,
                    primaryText = remStr,
                    secondaryText = str(R.string.cw_ring_sec),
                    primarySp = 46f,
                    secondarySp = 16f,
                )
                timeBar.update(frac, color, str(R.string.cw_bar_remaining, remStr), labelColor)
                if (remMs <= 0L) break
                delay(65L)
            }
        }
    }

    // -------------------------------------------------------------------------
    // Screen ③: Room Noise (Prep countdown -> 3 x 4.0s live ring + timebar)
    // -------------------------------------------------------------------------
    private fun roomNoisePage(
        modelNumber: Int,
        memberNumber: Int,
        displayWakeName: String,
        initialSettleMs: Long = 0L,
    ) {
        operation?.cancel()
        val total = MIN_HOUSEHOLD_SOUNDS
        val startCount = library.householdSounds.size.coerceIn(0, total)
        if (startCount >= total) {
            voiceEnrollmentPage(modelNumber, memberNumber, displayWakeName, initialSettleMs)
            return
        }

        val pillView = makeBadge("1 / $total", surface2, mint, sp = 16f).apply {
            background = rounded(surface2, 99f, borderBtn, 1.5f)
            setPadding(dp(14f), dp(6f), dp(14f), dp(6f))
        }
        val body = buildScaffold(
            title = str(R.string.cw_room_title),
            backLabel = str(R.string.cw_stop),
            onBack = {
                operation?.cancel()
                stopTicker()
                engine.clearActiveSessionState()
                homePage()
            },
            headerExtra = pillView,
        )

        val card = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(surfaceCyan, 18f, cyan, 1.8f)
            setPadding(dp(26f), dp(16f), dp(26f), dp(16f))
        }
        val ring = ProgressRingView(context)
        val rightCol = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        val mainPrompt = makeText(str(R.string.cw_room_prep_prompt), sp = 34f, bold = true, maxLines = 2)
        val segRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        val segs = List(total) {
            View(context).apply { background = rounded(0xFF1F3156.toInt(), 99f) }
        }
        segs.forEachIndexed { idx, v ->
            segRow.addView(
                v,
                LinearLayout.LayoutParams(0, dp(11f), 1f).apply {
                    if (idx < total - 1) marginEnd = dp(10f)
                },
            )
        }
        rightCol.addView(mainPrompt, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(18f) })
        rightCol.addView(segRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        card.addView(ring, LinearLayout.LayoutParams(dp(190f), dp(190f)).apply { marginEnd = dp(28f) })
        card.addView(rightCol, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))

        val timeBar = TimeBarRow()
        body.addView(card, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(10f) })
        body.addView(timeBar.root, LinearLayout.LayoutParams(MATCH_PARENT, dp(34f)))

        fun updateSegments(stepOneBased: Int, color: Int) {
            pillView.text = "$stepOneBased / $total"
            segs.forEachIndexed { idx, v ->
                val c = when {
                    idx + 1 < stepOneBased -> mint
                    idx + 1 == stepOneBased -> color
                    else -> 0xFF1F3156.toInt()
                }
                v.background = rounded(c, 99f)
            }
        }

        operation = scope.launch {
            var collected = startCount
            // Visible amber prep countdown so the user knows exactly when recording begins
            card.background = rounded(surfaceAmber, 18f, amber, 1.8f)
            mainPrompt.setTextColor(amberLight)
            mainPrompt.text = str(R.string.cw_room_prep_prompt)
            updateSegments(collected + 1, amber)
            runPrepCountdown(maxOf(1_500L, initialSettleMs), ring, timeBar)

            while (collected < total) {
                val step = collected + 1
                card.background = rounded(surfaceCyan, 18f, cyan, 1.8f)
                mainPrompt.setTextColor(textPrimary)
                mainPrompt.text = str(R.string.cw_room_prompt)
                updateSegments(step, cyan)

                val clip = try {
                    engine.recordNegativeClip {
                        post { startCaptureTicker(4_000L, ring, timeBar, cyan, 0xFF1C2D4F.toInt(), cyanLight) }
                    }
                } catch (e: CancellationException) {
                    stopTicker()
                    if (e !is TimeoutCancellationException) throw e
                    null
                } catch (_: Exception) {
                    stopTicker()
                    null
                }
                stopTicker()
                if (clip == null) {
                    card.background = rounded(surfaceAmber, 18f, amber, 1.8f)
                    mainPrompt.setTextColor(amberLight)
                    mainPrompt.text = str(R.string.cw_room_retry_prompt)
                    WakeCuePlayer.playRetry()
                    runPrepCountdown(1_500L, ring, timeBar)
                    continue
                }
                withContext(Dispatchers.IO) {
                    engine.updateLibrary { it.copy(householdSounds = it.householdSounds + clip) }
                }
                collected++
            }
            WakeCuePlayer.playCapturedOk()
            delay(250L)
            voiceEnrollmentPage(modelNumber, memberNumber, displayWakeName)
        }
    }

    // -------------------------------------------------------------------------
    // Screen ④: Voice Enrollment (Prep Countdown + Live Remaining Ring & Bar)
    // -------------------------------------------------------------------------
    private fun voiceEnrollmentPage(
        modelNumber: Int,
        memberNumber: Int,
        displayWakeName: String,
        initialSettleMs: Long = 0L,
    ) {
        operation?.cancel()
        val profile = library.profileOrNull(modelNumber) ?: return homePage()
        val speaker = profile.speakers.firstOrNull { it.number == memberNumber } ?: return homePage()
        val memberLabel = speaker.alias.trim()
        val title = if (memberLabel.isNotBlank()) {
            str(R.string.cw_voice_title_named, memberLabel)
        } else {
            str(R.string.cw_voice_title_generic)
        }
        val statusPill = makeBadge(displayWakeName.ifBlank { str(R.string.cw_pill_recording) }, surface2, mint, sp = 16f).apply {
            background = rounded(surface2, 99f, borderBtn, 1.5f)
            setPadding(dp(14f), dp(6f), dp(14f), dp(6f))
        }
        val body = buildScaffold(
            title = title,
            backLabel = str(R.string.cw_stop),
            onBack = {
                operation?.cancel()
                stopTicker()
                engine.clearActiveSessionState()
                homePage()
            },
            headerExtra = statusPill,
        )

        // 3 big step pills
        val stepStrip = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        fun makeSeg(label: String): Pair<LinearLayout, TextView> {
            val seg = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = rounded(surface, 12f, borderDim, 1.5f)
                setPadding(dp(14f), dp(6f), dp(14f), dp(6f))
            }
            val nameV = makeText(label, sp = 16.5f, color = textMuted, bold = true, maxLines = 1)
            val valV = makeText("", sp = 16.5f, color = textMuted, bold = true, maxLines = 1)
            seg.addView(nameV, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            seg.addView(valV)
            return seg to valV
        }
        val (segNear, segNearVal) = makeSeg(str(R.string.cw_step_near))
        val (segFar, segFarVal) = makeSeg(str(R.string.cw_step_far))
        val (segTalk, segTalkVal) = makeSeg(str(R.string.cw_step_talk))
        stepStrip.addView(segNear, LinearLayout.LayoutParams(0, dp(38f), 1f).apply { marginEnd = dp(8f) })
        stepStrip.addView(segFar, LinearLayout.LayoutParams(0, dp(38f), 1f).apply { marginEnd = dp(8f) })
        stepStrip.addView(segTalk, LinearLayout.LayoutParams(0, dp(38f), 1f))
        body.addView(stepStrip, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10f) })

        val mainSlot = FrameLayout(context)
        body.addView(mainSlot, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(10f) })

        val undoBtn = makeButton(
            title = str(R.string.cw_voice_undo),
            bg = surface2,
            fg = textPrimary,
            stroke = borderBtn,
            sp = 15.5f,
            heightDp = 38f,
            radiusDp = 10f,
        ) {}
        val timeBar = TimeBarRow(leftAction = undoBtn)
        body.addView(timeBar.root, LinearLayout.LayoutParams(MATCH_PARENT, dp(38f)))

        // Recording card inside mainSlot
        val recCard = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(surfaceCyan, 18f, cyan, 1.8f)
            setPadding(dp(24f), dp(14f), dp(24f), dp(14f))
        }
        val ring = ProgressRingView(context)
        val rightCol = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        val topTag = makeText("", sp = 18.5f, color = cyanLight, bold = true, maxLines = 1)
        val mainPhrase = makeText("", sp = 38f, color = textPrimary, bold = true, maxLines = 2).apply {
            setPadding(0, dp(6f), 0, 0)
        }
        val subChip = makeText("", sp = 21f, color = textPrimary, bold = true, maxLines = 1).apply {
            background = rounded(0x289AF4E3, 12f, 0x889AF4E3.toInt(), 1.5f)
            setPadding(dp(14f), dp(8f), dp(14f), dp(8f))
            visibility = GONE
        }
        val resumeBtn = makeButton(str(R.string.cw_voice_resume), bg = mint, fg = ink, sp = 18f, heightDp = 46f) {}.apply {
            visibility = GONE
        }
        rightCol.addView(topTag)
        rightCol.addView(mainPhrase)
        rightCol.addView(subChip, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { topMargin = dp(10f) })
        rightCol.addView(resumeBtn, LinearLayout.LayoutParams(dp(180f), dp(46f)).apply { topMargin = dp(10f) })

        recCard.addView(ring, LinearLayout.LayoutParams(dp(174f), dp(174f)).apply { marginEnd = dp(26f) })
        recCard.addView(rightCol, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        mainSlot.addView(recCard, LayoutParams(MATCH_PARENT, MATCH_PARENT))

        fun styleSeg(seg: LinearLayout, valView: TextView, state: String, rightText: String) {
            valView.text = rightText
            val labelView = seg.getChildAt(0) as TextView
            when (state) {
                "cyan" -> {
                    seg.background = rounded(0x3638BDF8, 12f, cyan, 1.8f)
                    labelView.setTextColor(textPrimary); valView.setTextColor(textPrimary)
                }
                "amber" -> {
                    seg.background = rounded(0x36FBBF24, 12f, amber, 1.8f)
                    labelView.setTextColor(amberLight); valView.setTextColor(amberLight)
                }
                "mint" -> {
                    seg.background = rounded(0x309AF4E3, 12f, mint, 1.8f)
                    labelView.setTextColor(mint); valView.setTextColor(mint)
                }
                "done" -> {
                    seg.background = rounded(0x229AF4E3, 12f, 0x809AF4E3.toInt(), 1.5f)
                    labelView.setTextColor(mint); valView.setTextColor(mint)
                }
                else -> {
                    seg.background = rounded(surface, 12f, borderDim, 1.5f)
                    labelView.setTextColor(textMuted); valView.setTextColor(textMuted)
                }
            }
        }

        fun showDoneCard() {
            stopTicker()
            styleSeg(segNear, segNearVal, "done", "✓")
            styleSeg(segFar, segFarVal, "done", "✓")
            styleSeg(segTalk, segTalkVal, "done", "✓")
            timeBar.root.visibility = GONE
            mainSlot.removeAllViews()

            val doneCard = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER
                background = rounded(surfaceMint, 18f, mint, 1.8f)
                setPadding(dp(22f), dp(18f), dp(22f), dp(18f))
            }
            val doneBadge = if (memberLabel.isNotBlank()) {
                str(R.string.cw_voice_done_named, memberLabel)
            } else {
                str(R.string.cw_voice_done_generic)
            }
            doneCard.addView(makeBadge(doneBadge, mint, ink, sp = 17f))
            doneCard.addView(
                makeText(str(R.string.cw_voice_done_question), sp = 28f, bold = true, center = true).apply {
                    setPadding(0, dp(16f), 0, dp(18f))
                },
            )
            val btnRow = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER
            }
            btnRow.addView(
                makeButton(
                    str(R.string.cw_voice_add_another),
                    bg = surface2,
                    fg = textPrimary,
                    stroke = borderBtn,
                    sp = 19f,
                    heightDp = 56f,
                ) { launchMuseOrLocal(WakeDialogMode.ADD_MEMBER) },
                LinearLayout.LayoutParams(WRAP_CONTENT, dp(56f)).apply { marginEnd = dp(14f) },
            )
            btnRow.addView(
                makeButton(
                    str(R.string.cw_voice_finish_train),
                    bg = mint,
                    fg = ink,
                    sp = 20f,
                    heightDp = 56f,
                ) { startTraining(modelNumber) },
                LinearLayout.LayoutParams(WRAP_CONTENT, dp(56f)),
            )
            doneCard.addView(btnRow)
            mainSlot.addView(doneCard, LayoutParams(MATCH_PARENT, MATCH_PARENT))
        }

        fun runLoop(settleMs: Long = 0L) {
            operation?.cancel()
            stopTicker()
            resumeBtn.visibility = GONE
            val currentSpeaker = library.profileOrNull(modelNumber)?.speakers?.firstOrNull { it.number == memberNumber }
                ?: return homePage()
            val steps = GuidedEnrollment.buildPlan(currentSpeaker)
            if (steps.isEmpty()) {
                showDoneCard()
                return
            }

            undoBtn.setReady(currentSpeaker.clips.isNotEmpty() || currentSpeaker.talkClips.isNotEmpty())
            undoBtn.setOnClickListener {
                operation?.cancel()
                stopTicker()
                engine.clearActiveSessionState()
                saveLibrary({ lib ->
                    lib.update(modelNumber) { p ->
                        p.updateSpeaker(memberNumber) { sp ->
                            if (sp.talkClips.isNotEmpty()) sp.dropLastTalkClip() else sp.dropLastClip()
                        }
                    }
                }) {
                    runLoop()
                }
            }

            operation = scope.launch {
                if (settleMs > 0L) {
                    recCard.background = rounded(surfaceAmber, 18f, amber, 1.8f)
                    topTag.setTextColor(amberLight)
                    topTag.text = str(R.string.cw_prep_badge)
                    mainPhrase.setTextColor(amberLight)
                    mainPhrase.text = str(R.string.cw_prep_start_title)
                    subChip.visibility = GONE
                    runPrepCountdown(maxOf(1_500L, settleMs), ring, timeBar)
                }

                for (step in steps) {
                    resumeBtn.visibility = GONE
                    when (step) {
                        is GuidedStep.Countdown -> {
                            subChip.visibility = GONE
                            val isFar = step.kind == CountdownKind.MOVE_FAR
                            if (isFar) {
                                styleSeg(segNear, segNearVal, "done", "✓")
                                styleSeg(segFar, segFarVal, "amber", str(R.string.cw_step_times, GUIDED_FAR_CLIPS))
                                styleSeg(segTalk, segTalkVal, "idle", str(R.string.cw_step_times, GUIDED_TALK_CLIPS))
                            } else {
                                styleSeg(segNear, segNearVal, "done", "✓")
                                styleSeg(segFar, segFarVal, "done", "✓")
                                styleSeg(segTalk, segTalkVal, "mint", str(R.string.cw_step_times, GUIDED_TALK_CLIPS))
                            }
                            recCard.background = rounded(surfaceAmber, 18f, amber, 1.8f)
                            topTag.setTextColor(amberLight)
                            topTag.text = str(if (isFar) R.string.cw_prep_move_far_sub else R.string.cw_prep_talk_sub)
                            mainPhrase.setTextColor(amberLight)
                            mainPhrase.text = str(if (isFar) R.string.cw_prep_move_far_title else R.string.cw_prep_talk_title)
                            statusPill.text = displayWakeName.ifBlank { str(R.string.cw_prep_badge) }
                            WakeCuePlayer.playStepBack()
                            runPrepCountdown(step.seconds * 1_000L, ring, timeBar, playTicks = true)
                        }
                        is GuidedStep.RecordNear, is GuidedStep.RecordFar -> {
                            val isNear = step is GuidedStep.RecordNear
                            val cur = if (step is GuidedStep.RecordNear) step.index else (step as GuidedStep.RecordFar).index
                            val tot = if (step is GuidedStep.RecordNear) step.total else (step as GuidedStep.RecordFar).total
                            subChip.visibility = GONE
                            val accent = if (isNear) cyan else amber
                            val accentLight = if (isNear) cyanLight else amberLight
                            val track = if (isNear) 0xFF1C2D4F.toInt() else 0xFF2A251B.toInt()
                            if (isNear) {
                                styleSeg(segNear, segNearVal, "cyan", "$cur / $tot")
                                styleSeg(segFar, segFarVal, "idle", str(R.string.cw_step_times, GUIDED_FAR_CLIPS))
                                styleSeg(segTalk, segTalkVal, "idle", str(R.string.cw_step_times, GUIDED_TALK_CLIPS))
                                recCard.background = rounded(surfaceCyan, 18f, cyan, 1.8f)
                                topTag.text = str(R.string.cw_near_sub)
                            } else {
                                styleSeg(segNear, segNearVal, "done", "✓")
                                styleSeg(segFar, segFarVal, "amber", "$cur / $tot")
                                styleSeg(segTalk, segTalkVal, "idle", str(R.string.cw_step_times, GUIDED_TALK_CLIPS))
                                recCard.background = rounded(surfaceAmber, 18f, amber, 1.8f)
                                topTag.text = str(R.string.cw_far_sub)
                            }
                            topTag.setTextColor(accentLight)
                            mainPhrase.setTextColor(textPrimary)
                            mainPhrase.text = if (displayWakeName.isNotBlank()) {
                                str(R.string.cw_say_named, displayWakeName)
                            } else {
                                str(R.string.cw_say_generic)
                            }
                            statusPill.text = str(R.string.cw_pill_recording)
                            statusPill.setTextColor(accentLight)
                            statusPill.background = rounded(if (isNear) 0x3638BDF8 else 0x36FBBF24, 99f, accent, 1.5f)

                            var captured: EnrolledUtterance? = null
                            var attempt = 0
                            while (captured == null && attempt <= GuidedEnrollment.MAX_AUTO_RETRIES_PER_STEP) {
                                // Show crisp 1-second amber prep before starting capture if retrying
                                if (attempt > 0) {
                                    topTag.setTextColor(amberLight)
                                    topTag.text = str(R.string.cw_voice_retry)
                                    WakeCuePlayer.playRetry()
                                    runPrepCountdown(1_000L, ring, timeBar)
                                    topTag.setTextColor(accentLight)
                                    topTag.text = str(if (isNear) R.string.cw_near_sub else R.string.cw_far_sub)
                                }
                                ring.configure(1f, accent, "3.6", str(R.string.cw_ring_sec), track, 46f, 16f)
                                timeBar.update(1f, accent, str(R.string.cw_bar_remaining, "3.6"), accentLight)
                                WakeCuePlayer.playStartRecordAndSettle()
                                try {
                                    captured = engine.recordUtterance {
                                        post { startCaptureTicker(3_600L, ring, timeBar, accent, track, accentLight) }
                                    }
                                } catch (e: CancellationException) {
                                    stopTicker()
                                    if (e !is TimeoutCancellationException) throw e
                                    attempt++
                                } catch (_: Exception) {
                                    stopTicker()
                                    attempt++
                                }
                                stopTicker()
                            }
                            if (captured == null) {
                                recCard.background = rounded(surfaceAmber, 18f, amber, 1.8f)
                                topTag.setTextColor(amberLight)
                                topTag.text = str(R.string.cw_voice_paused)
                                WakeCuePlayer.playRetry()
                                resumeBtn.visibility = VISIBLE
                                resumeBtn.setOnClickListener { runLoop() }
                                return@launch
                            }
                            withContext(Dispatchers.IO) {
                                engine.updateLibrary { lib ->
                                    lib.update(modelNumber) { p ->
                                        p.updateSpeaker(memberNumber) { it.appendUtterance(captured) }
                                    }
                                }
                            }
                            undoBtn.setReady(true)
                            WakeCuePlayer.playCapturedOk()
                            delay(260L)
                        }
                        is GuidedStep.RecordTalk -> {
                            styleSeg(segNear, segNearVal, "done", "✓")
                            styleSeg(segFar, segFarVal, "done", "✓")
                            styleSeg(segTalk, segTalkVal, "mint", "${step.index} / ${step.total}")
                            recCard.background = rounded(surfaceMint, 18f, mint, 1.8f)
                            topTag.setTextColor(mint)
                            topTag.text = ""
                            mainPhrase.setTextColor(mint)
                            mainPhrase.text = str(R.string.cw_talk_title)
                            subChip.visibility = VISIBLE
                            subChip.text = str(if (step.index % 2 == 1) R.string.cw_talk_example_1 else R.string.cw_talk_example_2)
                            statusPill.text = str(R.string.cw_pill_talk_4s)
                            statusPill.setTextColor(mint)
                            statusPill.background = rounded(0x309AF4E3, 99f, mint, 1.5f)

                            ring.configure(1f, mint, "4.0", str(R.string.cw_ring_sec), 0xFF193136.toInt(), 46f, 16f)
                            timeBar.update(1f, mint, str(R.string.cw_bar_remaining, "4.0"), mint)
                            WakeCuePlayer.playStartRecordAndSettle()
                            val talkClip = try {
                                engine.recordNegativeClip {
                                    post { startCaptureTicker(4_000L, ring, timeBar, mint, 0xFF193136.toInt(), mint) }
                                }
                            } catch (e: CancellationException) {
                                stopTicker()
                                if (e !is TimeoutCancellationException) throw e
                                null
                            } catch (_: Exception) {
                                stopTicker()
                                null
                            }
                            stopTicker()
                            if (talkClip == null) {
                                topTag.setTextColor(amberLight)
                                topTag.text = str(R.string.cw_voice_paused)
                                resumeBtn.visibility = VISIBLE
                                resumeBtn.setOnClickListener { runLoop() }
                                return@launch
                            }
                            withContext(Dispatchers.IO) {
                                engine.updateLibrary { lib ->
                                    lib.update(modelNumber) { p ->
                                        p.updateSpeaker(memberNumber) { it.appendTalkClip(talkClip) }
                                    }
                                }
                            }
                            undoBtn.setReady(true)
                            WakeCuePlayer.playCapturedOk()
                            delay(260L)
                        }
                    }
                }
                WakeCuePlayer.playComplete()
                delay(300L)
                showDoneCard()
            }
        }

        runLoop(settleMs = initialSettleMs)
    }

    // -------------------------------------------------------------------------
    // Screen ④-C: Similar Phrase (Prep countdown -> 4.0s live ring -> retrain)
    // -------------------------------------------------------------------------
    private fun similarPhrasePage(modelNumber: Int, phrase: String, initialSettleMs: Long = 0L) {
        operation?.cancel()
        val body = buildScaffold(
            title = str(R.string.cw_similar_title),
            backLabel = str(R.string.cw_stop),
            onBack = {
                operation?.cancel()
                stopTicker()
                engine.clearActiveSessionState()
                homePage()
            },
            rightPill = "4秒",
            pillColor = amberLight,
            pillBg = 0x36FBBF24,
            pillBorder = amber,
        )

        val card = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(surfaceAmber, 18f, amber, 1.8f)
            setPadding(dp(26f), dp(16f), dp(26f), dp(16f))
        }
        val ring = ProgressRingView(context)
        val col = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        val prompt = if (phrase.isNotBlank()) str(R.string.cw_similar_prompt_named, phrase) else str(R.string.cw_similar_prompt_generic)
        col.addView(makeText(prompt, sp = 34f, color = amberLight, bold = true, maxLines = 2))
        col.addView(
            makeText(str(R.string.cw_similar_sub), sp = 20f, color = textBody, maxLines = 1).apply {
                setPadding(0, dp(10f), 0, 0)
            },
        )
        card.addView(ring, LinearLayout.LayoutParams(dp(190f), dp(190f)).apply { marginEnd = dp(28f) })
        card.addView(col, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))

        val timeBar = TimeBarRow()
        body.addView(card, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(10f) })
        body.addView(timeBar.root, LinearLayout.LayoutParams(MATCH_PARENT, dp(34f)))

        operation = scope.launch {
            runPrepCountdown(maxOf(1_500L, initialSettleMs), ring, timeBar)
            WakeCuePlayer.playStartRecordAndSettle()
            val clip = try {
                engine.recordNegativeClip {
                    post { startCaptureTicker(4_000L, ring, timeBar, amber, 0xFF2A251B.toInt(), amberLight) }
                }
            } catch (e: CancellationException) {
                stopTicker()
                if (e !is TimeoutCancellationException) throw e
                null
            } catch (_: Exception) {
                stopTicker()
                null
            }
            stopTicker()
            if (clip == null) {
                toastRes(R.string.cw_record_failed)
                homePage()
                return@launch
            }
            withContext(Dispatchers.IO) {
                engine.updateLibrary { lib ->
                    lib.update(modelNumber) { p ->
                        p.copy(similarPhrases = (p.similarPhrases + clip).takeLast(MAX_NEGATIVE_CLIPS))
                    }
                }
            }
            WakeCuePlayer.playCapturedOk()
            delay(250L)
            startTraining(modelNumber)
        }
    }

    // -------------------------------------------------------------------------
    // Screen ⑤: Preparing / On-Device Training (~30s progress ring + bar)
    // -------------------------------------------------------------------------
    private fun startTraining(modelNumber: Int) {
        operation?.cancel()
        val profile = library.profileOrNull(modelNumber) ?: return homePage()
        val wakeLabel = profile.name.takeIf { it.isNotBlank() && it != str(R.string.cw_fallback_wake_name) }
        val title = if (wakeLabel != null) str(R.string.cw_train_title_named, wakeLabel) else str(R.string.cw_train_title_generic)
        val body = buildScaffold(
            title = title,
            backLabel = str(R.string.cw_cancel),
            onBack = {
                operation?.cancel()
                homePage()
            },
        )

        val card = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(surface, 18f, borderDim, 1.8f)
            setPadding(dp(26f), dp(16f), dp(26f), dp(16f))
        }
        val ring = ProgressRingView(context)
        ring.configure(0.05f, mint, "0%", str(R.string.cw_train_rem, 30), 0xFF1C2D4F.toInt(), 44f, 15.5f)

        val col = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }
        col.addView(makeBadge(str(R.string.cw_train_badge), 0x3638BDF8, cyanLight, sp = 15.5f), LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        val phaseView = makeText(str(R.string.cw_train_phase_1), sp = 30f, bold = true, maxLines = 2).apply {
            setPadding(0, dp(12f), 0, dp(8f))
        }
        col.addView(phaseView)
        col.addView(makeText(str(R.string.cw_train_footer), sp = 18.5f, color = textBody, maxLines = 1))

        card.addView(ring, LinearLayout.LayoutParams(dp(190f), dp(190f)).apply { marginEnd = dp(28f) })
        card.addView(col, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))

        val timeBar = TimeBarRow()
        timeBar.update(0.05f, mint, str(R.string.cw_train_bar_rem, 30), mint)
        body.addView(card, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(10f) })
        body.addView(timeBar.root, LinearLayout.LayoutParams(MATCH_PARENT, dp(34f)))

        operation = scope.launch {
            try {
                val candidate = engine.trainOnDevice(modelNumber = modelNumber) { pct ->
                    post {
                        val rem = ((100 - pct) * 0.30f).roundToInt().coerceAtLeast(1)
                        ring.configure(pct / 100f, mint, "$pct%", str(R.string.cw_train_rem, rem), 0xFF1C2D4F.toInt(), 44f, 15.5f)
                        timeBar.update(pct / 100f, mint, str(R.string.cw_train_bar_rem, rem), mint)
                        phaseView.text = str(
                            when {
                                pct < 45 -> R.string.cw_train_phase_1
                                pct < 82 -> R.string.cw_train_phase_2
                                else -> R.string.cw_train_phase_3
                            },
                        )
                    }
                }
                val level = profile.sensitivityLevel.coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
                val cutoff = WakeSensitivity.thresholdForLevel(candidate.evaluation.recommendedThreshold, level)
                withContext(Dispatchers.IO) {
                    engine.updateLibrary { it.applyCandidate(candidate, cutoff, level) }
                }
                WakeCuePlayer.playComplete()
                testPage(modelNumber)
            } catch (e: CancellationException) {
                throw e
            } catch (_: Throwable) {
                toastRes(R.string.cw_training_failed)
                homePage()
            }
        }
    }

    // -------------------------------------------------------------------------
    // Screen ⑥: Live Continuous Test & 5-Level Responsiveness (5.5" v6)
    // -------------------------------------------------------------------------
    private fun testPage(modelNumber: Int) {
        operation?.cancel()
        val initialProfile = library.profileOrNull(modelNumber) ?: return homePage()
        if (initialProfile.model == null) return homePage()
        val wakeDisplay = library.modelLabel(initialProfile.number, host.standardWakeName)
        val hasNamedWake = initialProfile.name.isNotBlank() && initialProfile.name != str(R.string.cw_fallback_wake_name)

        val body = buildScaffold(
            title = str(R.string.cw_test_title),
            backLabel = str(R.string.cw_back),
            onBack = {
                engine.stopContinuousTest()
                homePage()
            },
            rightPill = wakeDisplay,
        )

        var currentLevel = initialProfile.sensitivityLevel.coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
        engine.trialModel = initialProfile.model
        engine.startContinuousTest(initialProfile.threshold)

        val row = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }

        val leftCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            background = rounded(surface, 18f, borderDim, 1.8f)
            setPadding(dp(18f), dp(16f), dp(18f), dp(16f))
        }
        val ring = ProgressRingView(context)
        val promptView = makeText(
            if (hasNamedWake) str(R.string.cw_test_prompt_named, initialProfile.name) else str(R.string.cw_test_prompt_generic),
            sp = 21f,
            bold = true,
            center = true,
            maxLines = 1,
        )
        leftCard.addView(ring, LinearLayout.LayoutParams(dp(178f), dp(178f)))
        leftCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))
        leftCard.addView(promptView, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        val rightCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(surface, 18f, borderDim, 1.8f)
            setPadding(dp(18f), dp(16f), dp(18f), dp(16f))
        }
        val sensTop = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        sensTop.addView(makeText(str(R.string.cw_sens_heading), sp = 21f, bold = true), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        val sensNameView = makeText("", sp = 22f, color = mint, bold = true, maxLines = 1)
        sensTop.addView(sensNameView)
        rightCard.addView(sensTop, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        val barsRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        val barViews = List(5) { idx ->
            View(context).apply { background = rounded(surface2, 7f) }.also { v ->
                barsRow.addView(
                    v,
                    LinearLayout.LayoutParams(0, dp(24f), 1f).apply {
                        if (idx < 4) marginEnd = dp(8f)
                    },
                )
            }
        }
        rightCard.addView(barsRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply {
            topMargin = dp(10f)
            bottomMargin = dp(6f)
        })

        val scaleLabels = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        scaleLabels.addView(makeText(str(R.string.cw_sens_left), sp = 15.5f, color = textMuted), LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        scaleLabels.addView(makeText(str(R.string.cw_sens_right), sp = 15.5f, color = textMuted))
        rightCard.addView(scaleLabels, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))

        val stepBtnRow = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }
        val minusBtn = makeButton("−", bg = surface2, fg = textPrimary, stroke = borderBtn, sp = 28f, heightDp = 52f) {}
        val plusBtn = makeButton("＋", bg = surface2, fg = textPrimary, stroke = borderBtn, sp = 28f, heightDp = 52f) {}
        stepBtnRow.addView(minusBtn, LinearLayout.LayoutParams(0, dp(52f), 1f).apply { marginEnd = dp(10f) })
        stepBtnRow.addView(plusBtn, LinearLayout.LayoutParams(0, dp(52f), 1f))
        rightCard.addView(stepBtnRow, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(12f) })

        rightCard.addView(View(context), LinearLayout.LayoutParams(1, 0, 1f))

        val doneBtn = makeButton(str(R.string.cw_test_done_cta), bg = mint, fg = ink, sp = 21f, heightDp = 58f) {
            saveLibrary({ lib ->
                lib.update(modelNumber) { it.withSensitivityLevel(currentLevel) }.select(modelNumber)
            }) {
                toastRes(R.string.cw_toast_activated, wakeDisplay)
                exit()
            }
        }
        rightCard.addView(doneBtn, LinearLayout.LayoutParams(MATCH_PARENT, dp(58f)))

        row.addView(leftCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 0.96f).apply { marginEnd = dp(14f) })
        row.addView(rightCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 1.04f))
        body.addView(row, LinearLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))

        fun renderHitState(hit: WakeLiveHit?) {
            val isHit = hit != null && hit.count > 0
            leftCard.background = rounded(if (isHit) surfaceMint else surface, 18f, if (isHit) mint else borderDim, 1.8f)
            ring.configure(
                progress = if (isHit) 1f else 0.25f,
                ringColor = if (isHit) mint else cyan,
                primaryText = str(if (isHit) R.string.cw_test_orb_hit else R.string.cw_test_orb_idle),
                secondaryText = if (isHit) str(R.string.cw_test_hits, hit!!.count) else str(R.string.cw_test_no_call),
                primarySp = 32f,
                secondarySp = 15.5f,
            )
            promptView.setTextColor(if (isHit) mint else textPrimary)
            promptView.text = when {
                isHit -> str(R.string.cw_test_prompt_hit)
                hasNamedWake -> str(R.string.cw_test_prompt_named, initialProfile.name)
                else -> str(R.string.cw_test_prompt_generic)
            }
        }

        fun applyLevel(newLevel: Int) {
            currentLevel = newLevel.coerceIn(WakeSensitivity.MIN_LEVEL, WakeSensitivity.MAX_LEVEL)
            sensNameView.text = sensitivityName(currentLevel)
            barViews.forEachIndexed { idx, v ->
                v.background = rounded(if (idx + 1 <= currentLevel) mint else surface2, 7f)
            }
            minusBtn.setReady(currentLevel > WakeSensitivity.MIN_LEVEL)
            plusBtn.setReady(currentLevel < WakeSensitivity.MAX_LEVEL)

            val prof = library.profileOrNull(modelNumber) ?: return
            val cutoff = WakeSensitivity.thresholdForLevel(prof.recommendedThreshold, currentLevel)
            engine.startContinuousTest(cutoff)
            renderHitState(null)
            scope.launch(Dispatchers.IO) {
                runCatching { engine.updateLibrary { lib -> lib.update(modelNumber) { it.withSensitivityLevel(currentLevel) } } }
            }
        }

        barViews.forEachIndexed { idx, v -> v.setOnClickListener { applyLevel(idx + 1) } }
        minusBtn.setOnClickListener { if (currentLevel > WakeSensitivity.MIN_LEVEL) applyLevel(currentLevel - 1) }
        plusBtn.setOnClickListener { if (currentLevel < WakeSensitivity.MAX_LEVEL) applyLevel(currentLevel + 1) }

        applyLevel(currentLevel)
        var lastCount = 0
        liveHitJob = scope.launch {
            engine.liveTestHit.collectLatest { hit ->
                renderHitState(hit)
                if (hit != null && hit.count > lastCount) {
                    lastCount = hit.count
                    WakeCuePlayer.playCapturedOk()
                }
            }
        }
    }
}
