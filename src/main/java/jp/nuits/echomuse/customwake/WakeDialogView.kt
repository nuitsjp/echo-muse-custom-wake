package jp.nuits.echomuse.customwake

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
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
import kotlin.math.roundToInt

enum class WakeDialogPhase {
    CALLING,
    SPEAKING,
    LISTENING,
    THINKING,
}

/**
 * Screen ② (Muse 対話ウィザード): 5.5-inch Echo Show 5 optimized layout matching v6.
 * Large 24sp Muse speech, 2 clean confirmation slot cards, and a full-width bottom status/countdown bar.
 */
@SuppressLint("ViewConstructor")
class WakeDialogView(
    context: Context,
    private val onCancel: () -> Unit,
) : FrameLayout(context) {

    private val bgDark = 0xFF090F21.toInt()
    private val surface2 = 0xFF192848.toInt()
    private val surfaceCyan = 0xFF112640.toInt()
    private val surfaceMint = 0xFF132F30.toInt()
    private val borderDim = 0xFF2A3F66.toInt()
    private val textPrimary = 0xFFF5F9FF.toInt()
    private val textMuted = 0xFF9FB5D6.toInt()
    private val mint = 0xFF9AF4E3.toInt()
    private val cyan = 0xFF38BDF8.toInt()
    private val amber = 0xFFFBBF24.toInt()

    private val titleView: TextView
    private val statusPill: TextView
    private val speechScroll: ScrollView
    private val speechView: TextView
    private val slot1Box: LinearLayout
    private val slot1Status: TextView
    private val slot1Value: TextView
    private val slot2Box: LinearLayout
    private val slot2Label: TextView
    private val slot2Status: TextView
    private val slot2Value: TextView
    private val barFill: View
    private val barLabel: TextView

    private var lastSpeech = ""

    private fun dp(v: Float): Int =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics).roundToInt()

    private fun str(id: Int, vararg args: Any): String = context.getString(id, *args)

    private fun rounded(color: Int, radiusDp: Float = 16f, strokeColor: Int = 0, strokeDp: Float = 0f) =
        GradientDrawable().apply {
            cornerRadius = dp(radiusDp).toFloat()
            setColor(color)
            if (strokeDp > 0f && strokeColor != 0) setStroke(dp(strokeDp).coerceAtLeast(1), strokeColor)
        }

    private fun makeText(
        value: String,
        sp: Float = 16f,
        color: Int = textPrimary,
        bold: Boolean = false,
        maxLines: Int = 2,
    ) = TextView(context).apply {
        text = value
        setTextSize(TypedValue.COMPLEX_UNIT_SP, sp)
        setTextColor(color)
        includeFontPadding = false
        if (bold) typeface = Typeface.DEFAULT_BOLD
        this.maxLines = maxLines
        ellipsize = TextUtils.TruncateAt.END
    }

    init {
        visibility = GONE
        isClickable = true
        background = rounded(bgDark, 0f, cyan, 3f)

        val root = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18f), dp(14f), dp(18f), dp(14f))
        }

        // Header (44dp compact)
        val header = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val cancelBtn = TextView(context).apply {
            text = "← ${str(R.string.cw_stop)}"
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f)
            setTextColor(textPrimary)
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
            includeFontPadding = false
            background = rounded(0xFF1B2B4B.toInt(), 12f, 0xFF324973.toInt(), 1.5f)
            setPadding(dp(16f), dp(6f), dp(16f), dp(6f))
            setOnClickListener { onCancel() }
        }
        titleView = makeText(str(R.string.cw_dialog_title_new), sp = 24f, bold = true, maxLines = 1).apply {
            setPadding(dp(12f), 0, dp(8f), 0)
        }
        statusPill = TextView(context).apply {
            text = str(R.string.cw_dialog_pill_calling)
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f)
            typeface = Typeface.DEFAULT_BOLD
            includeFontPadding = false
            setPadding(dp(14f), dp(6f), dp(14f), dp(6f))
        }
        header.addView(cancelBtn, LinearLayout.LayoutParams(WRAP_CONTENT, dp(42f)))
        header.addView(titleView, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
        header.addView(statusPill)
        root.addView(header, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { bottomMargin = dp(10f) })

        // Main two columns (1.18f left speech, 0.82f right confirmation slots)
        val body = LinearLayout(context).apply { orientation = LinearLayout.HORIZONTAL }

        val leftCard = LinearLayout(context).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(surfaceCyan, 18f, cyan, 1.8f)
            setPadding(dp(20f), dp(16f), dp(20f), dp(16f))
        }
        speechView = TextView(context).apply {
            setTextSize(TypedValue.COMPLEX_UNIT_SP, 24f)
            setTextColor(textPrimary)
            typeface = Typeface.DEFAULT_BOLD
            setLineSpacing(0f, 1.35f)
            gravity = Gravity.CENTER_VERTICAL
        }
        speechScroll = ScrollView(context).apply {
            isFillViewport = true
            isScrollbarFadingEnabled = true
            addView(speechView, LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }
        leftCard.addView(speechScroll, LinearLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))

        val rightCol = LinearLayout(context).apply { orientation = LinearLayout.VERTICAL }

        fun buildSlot(labelText: String): Triple<LinearLayout, TextView, Pair<TextView, TextView>> {
            val box = LinearLayout(context).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_VERTICAL
                background = rounded(surface2, 16f, borderDim, 1.8f)
                setPadding(dp(16f), dp(12f), dp(16f), dp(12f))
            }
            val top = LinearLayout(context).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val lbl = makeText(labelText, sp = 16f, color = textMuted, bold = true, maxLines = 1)
            val st = makeText("", sp = 16f, color = textMuted, bold = true, maxLines = 1)
            top.addView(lbl, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            top.addView(st)
            val valView = makeText("", sp = 29f, color = textMuted, bold = true, maxLines = 1).apply {
                setPadding(0, dp(6f), 0, 0)
            }
            box.addView(top, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            box.addView(valView, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            return Triple(box, lbl, st to valView)
        }

        val (b1, _, sv1) = buildSlot(str(R.string.cw_dialog_slot_wake))
        slot1Box = b1; slot1Status = sv1.first; slot1Value = sv1.second

        val (b2, l2, sv2) = buildSlot(str(R.string.cw_dialog_slot_first_member))
        slot2Box = b2; slot2Label = l2; slot2Status = sv2.first; slot2Value = sv2.second

        rightCol.addView(slot1Box, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(10f) })
        rightCol.addView(slot2Box, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))

        body.addView(leftCard, LinearLayout.LayoutParams(0, MATCH_PARENT, 1.18f).apply { marginEnd = dp(14f) })
        body.addView(rightCol, LinearLayout.LayoutParams(0, MATCH_PARENT, 0.82f))
        root.addView(body, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f).apply { bottomMargin = dp(10f) })

        // Bottom full-width progress / listening bar
        val barRow = LinearLayout(context).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val track = FrameLayout(context).apply {
            background = rounded(0xFF1B2C4D.toInt(), 99f)
        }
        barFill = View(context).apply {
            background = rounded(cyan, 99f)
        }
        track.addView(barFill, LayoutParams(0, MATCH_PARENT))
        barLabel = makeText(str(R.string.cw_dialog_bar_calling), sp = 17f, color = 0xFF7DD3FC.toInt(), bold = true, maxLines = 1).apply {
            gravity = Gravity.END or Gravity.CENTER_VERTICAL
            setPadding(dp(12f), 0, 0, 0)
        }
        barRow.addView(track, LinearLayout.LayoutParams(0, dp(13f), 1f))
        barRow.addView(barLabel, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        root.addView(barRow, LinearLayout.LayoutParams(MATCH_PARENT, dp(30f)))

        addView(root, LayoutParams(MATCH_PARENT, MATCH_PARENT))
    }

    private fun setBarFraction(fraction: Float, color: Int) {
        barFill.background = rounded(color, 99f)
        val parent = barFill.parent as? View ?: return
        val w = parent.width
        val clamped = fraction.coerceIn(0f, 1f)
        if (w > 0) {
            val lp = barFill.layoutParams
            val target = (w * clamped).roundToInt()
            if (lp.width != target) {
                lp.width = target
                barFill.layoutParams = lp
            }
        } else {
            parent.post { setBarFraction(clamped, color) }
        }
    }

    fun render(
        draft: WakeDialogDraft,
        transcriptText: String,
        phase: WakeDialogPhase,
        hangupSeconds: Int = 0,
    ) {
        titleView.text = str(
            when (draft.mode) {
                WakeDialogMode.NEW -> R.string.cw_dialog_title_new
                WakeDialogMode.ADD_MEMBER -> R.string.cw_dialog_title_add
                WakeDialogMode.EDIT -> R.string.cw_dialog_title_edit
                WakeDialogMode.TROUBLESHOOT -> R.string.cw_dialog_title_trouble
            },
        )

        val (pillRes, pillBg, pillBorder, pillFg) = when (phase) {
            WakeDialogPhase.CALLING -> Quad(R.string.cw_dialog_pill_calling, 0x38FBBF24, amber, 0xFFFDE68A.toInt())
            WakeDialogPhase.SPEAKING -> Quad(R.string.cw_dialog_pill_speaking, 0x389AF4E3, mint, mint)
            WakeDialogPhase.LISTENING -> Quad(R.string.cw_dialog_pill_listening, 0x3838BDF8, cyan, 0xFFBAE6FD.toInt())
            WakeDialogPhase.THINKING -> Quad(R.string.cw_dialog_pill_thinking, 0x38FBBF24, amber, 0xFFFDE68A.toInt())
        }
        statusPill.text = str(pillRes)
        statusPill.setTextColor(pillFg)
        statusPill.background = rounded(pillBg, 99f, pillBorder, 1.5f)

        val displaySpeech = transcriptText.trim().ifBlank { str(R.string.cw_dialog_calling_muse) }
        if (displaySpeech != lastSpeech) {
            lastSpeech = displaySpeech
            speechView.text = displaySpeech
            speechScroll.post { speechScroll.fullScroll(View.FOCUS_DOWN) }
        }

        // Slot 1: Wake word
        val hasWake = draft.wakeName.isNotBlank()
        slot1Box.background = rounded(if (hasWake) surfaceMint else surface2, 16f, if (hasWake) mint else borderDim, 1.8f)
        slot1Status.text = str(if (hasWake) R.string.cw_dialog_status_confirmed else R.string.cw_dialog_status_asking)
        slot1Status.setTextColor(if (hasWake) mint else textMuted)
        slot1Value.text = if (hasWake) draft.wakeName else str(R.string.cw_dialog_pending_value)
        slot1Value.setTextColor(if (hasWake) mint else 0xFF6B82A8.toInt())

        // Slot 2: Member / Edit / Troubleshoot
        slot2Label.text = str(
            when (draft.mode) {
                WakeDialogMode.NEW -> R.string.cw_dialog_slot_first_member
                WakeDialogMode.ADD_MEMBER -> R.string.cw_dialog_slot_add_member
                WakeDialogMode.EDIT -> R.string.cw_dialog_slot_edit
                WakeDialogMode.TROUBLESHOOT -> R.string.cw_dialog_slot_trouble
            },
        )
        val slot2Text = if (draft.mode == WakeDialogMode.TROUBLESHOOT || draft.mode == WakeDialogMode.EDIT) {
            draft.detail.ifBlank { draft.memberName }
        } else {
            draft.memberName
        }
        val hasSlot2 = slot2Text.isNotBlank()
        slot2Box.background = rounded(if (hasSlot2) surfaceMint else surface2, 16f, if (hasSlot2) mint else borderDim, 1.8f)
        slot2Status.text = str(
            when {
                hasSlot2 -> R.string.cw_dialog_status_confirmed
                !hasWake && draft.mode == WakeDialogMode.NEW -> R.string.cw_dialog_status_next
                else -> R.string.cw_dialog_status_asking
            },
        )
        slot2Status.setTextColor(if (hasSlot2) mint else textMuted)
        slot2Value.text = if (hasSlot2) slot2Text else str(R.string.cw_dialog_pending_value)
        slot2Value.setTextColor(if (hasSlot2) mint else 0xFF6B82A8.toInt())

        // Bottom bar
        when {
            phase == WakeDialogPhase.CALLING || phase == WakeDialogPhase.THINKING -> {
                setBarFraction(0.35f, amber)
                barLabel.text = str(R.string.cw_dialog_bar_calling)
                barLabel.setTextColor(amber)
            }
            phase == WakeDialogPhase.SPEAKING -> {
                setBarFraction(1.0f, mint)
                barLabel.text = str(R.string.cw_dialog_bar_speaking)
                barLabel.setTextColor(mint)
            }
            hangupSeconds > 0 -> {
                setBarFraction((hangupSeconds / 5f).coerceIn(0.08f, 1f), amber)
                barLabel.text = str(R.string.cw_dialog_bar_countdown, hangupSeconds)
                barLabel.setTextColor(amber)
            }
            else -> {
                setBarFraction(0.85f, cyan)
                barLabel.text = str(R.string.cw_dialog_bar_listening)
                barLabel.setTextColor(0xFF7DD3FC.toInt())
            }
        }
    }

    private data class Quad(val res: Int, val bg: Int, val border: Int, val fg: Int)
}
