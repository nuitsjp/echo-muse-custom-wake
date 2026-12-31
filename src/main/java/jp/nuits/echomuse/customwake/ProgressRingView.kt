package jp.nuits.echomuse.customwake

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.util.TypedValue
import android.view.View
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Smooth Canvas-drawn circular progress ring for 5.5-inch Echo Show 5 glanceability.
 * Displays an anti-aliased rounded-cap sweep arc plus centered primary & secondary labels
 * that auto-scale cleanly within the inner ring diameter without clipping.
 */
class ProgressRingView(context: Context) : View(context) {

    private var progress: Float = 0f // 0f..1f
    private var ringColor: Int = 0xFF38BDF8.toInt()
    private var trackColor: Int = 0xFF1C2D4F.toInt()
    private var fillColor: Int = 0xC00C152A.toInt()
    private var primaryText: String = ""
    private var secondaryText: String = ""
    private var primarySp: Float = 44f
    private var secondarySp: Float = 16f
    private var strokeDp: Float = 14f

    private val rect = RectF()
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.FILL }
    private val trackPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val arcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val primaryPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.DEFAULT_BOLD
    }
    private val secondaryPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textAlign = Paint.Align.CENTER
        typeface = Typeface.DEFAULT_BOLD
        color = 0xFFBDD0EC.toInt()
    }

    private fun dp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics)

    private fun sp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, v, resources.displayMetrics)

    fun configure(
        progress: Float,
        ringColor: Int,
        primaryText: String,
        secondaryText: String = "",
        trackColor: Int = 0xFF1C2D4F.toInt(),
        primarySp: Float = 44f,
        secondarySp: Float = 15.5f,
        strokeDp: Float = 13f,
    ) {
        this.progress = progress.coerceIn(0f, 1f)
        this.ringColor = ringColor
        this.trackColor = trackColor
        this.primaryText = primaryText
        this.secondaryText = secondaryText
        this.primarySp = primarySp
        this.secondarySp = secondarySp
        this.strokeDp = strokeDp
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val size = min(width, height).toFloat()
        if (size <= 0f) return
        val cx = width / 2f
        val cy = height / 2f
        val stroke = dp(strokeDp)
        val radius = (size - stroke) / 2f - 2f
        if (radius <= 0f) return

        bgPaint.color = fillColor
        canvas.drawCircle(cx, cy, radius, bgPaint)

        trackPaint.color = trackColor
        trackPaint.strokeWidth = stroke
        canvas.drawCircle(cx, cy, radius, trackPaint)

        if (progress > 0f) {
            arcPaint.color = ringColor
            arcPaint.strokeWidth = stroke
            rect.set(cx - radius, cy - radius, cx + radius, cy + radius)
            canvas.drawArc(rect, -90f, 360f * progress, false, arcPaint)
        }

        val innerMaxWidth = (radius - stroke * 0.65f) * 1.72f
        primaryPaint.color = ringColor
        primaryPaint.textSize = sp(primarySp)
        if (primaryText.isNotEmpty()) {
            val w = primaryPaint.measureText(primaryText)
            if (w > innerMaxWidth && w > 0f) {
                primaryPaint.textSize = primaryPaint.textSize * (innerMaxWidth / w)
            }
        }
        secondaryPaint.textSize = sp(secondarySp)
        if (secondaryText.isNotEmpty()) {
            val w2 = secondaryPaint.measureText(secondaryText)
            if (w2 > innerMaxWidth && w2 > 0f) {
                secondaryPaint.textSize = secondaryPaint.textSize * (innerMaxWidth / w2)
            }
        }

        val pFm = primaryPaint.fontMetrics
        val pHeight = pFm.descent - pFm.ascent
        if (secondaryText.isEmpty()) {
            val baseline = cy - (pFm.ascent + pFm.descent) / 2f
            canvas.drawText(primaryText, cx, baseline, primaryPaint)
        } else {
            val sFm = secondaryPaint.fontMetrics
            val sHeight = sFm.descent - sFm.ascent
            val gap = dp(3f)
            val totalH = pHeight + gap + sHeight
            val topY = cy - totalH / 2f
            val pBaseline = topY - pFm.ascent
            val sBaseline = topY + pHeight + gap - sFm.ascent
            canvas.drawText(primaryText, cx, pBaseline, primaryPaint)
            canvas.drawText(secondaryText, cx, sBaseline, secondaryPaint)
        }
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val def = dp(180f).roundToInt()
        val w = resolveSize(def, widthMeasureSpec)
        val h = resolveSize(def, heightMeasureSpec)
        val s = min(w, h)
        setMeasuredDimension(s, s)
    }
}
