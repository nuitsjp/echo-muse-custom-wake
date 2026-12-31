package jp.nuits.echomuse.customwake

import android.content.Context
import android.graphics.Canvas
import android.graphics.DashPathEffect
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.Shader
import android.util.TypedValue
import android.view.View

/** Draws a completed 3-second wake-word score curve against the tested threshold line. */
class WakeScoreChartView(context: Context) : View(context) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private val dashes = DashPathEffect(floatArrayOf(dp(9f), dp(6f)), 0f)
    private val curve = Path()
    private var fill: LinearGradient? = null
    private var scores = emptyList<Float>()
    private var threshold = 0f

    private fun dp(v: Float): Float =
        TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_DIP, v, resources.displayMetrics)

    fun show(means: List<Float>, cutoff: Int) {
        if (means == scores && threshold == cutoff / 100f) return
        scores = means
        threshold = cutoff / 100f
        invalidate()
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        fill = LinearGradient(0f, 0f, 0f, h.toFloat(), 0x7058E4D3, 0x0558E4D3, Shader.TileMode.CLAMP)
    }

    override fun onDraw(canvas: Canvas) {
        val pad = dp(4f)
        val top = dp(6f)
        val bottom = (height - pad).coerceAtLeast(top + 1f)
        val right = (width - pad).coerceAtLeast(pad + 1f)
        val peak = scores.maxOrNull() ?: 0f
        val scale = (bottom - top) / maxOf(0.30f, threshold + 0.04f, peak)
        fun y(value: Float) = bottom - scale * value
        fun x(index: Int) = pad + index * (right - pad) / (scores.size - 1).coerceAtLeast(1)

        paint.style = Paint.Style.STROKE
        paint.color = 0x32FFFFFF
        paint.strokeWidth = dp(1.5f)
        for (i in 0..3) {
            val grid = top + (bottom - top) * i / 3f
            canvas.drawLine(pad, grid, right, grid, paint)
        }
        if (scores.isNotEmpty()) {
            curve.rewind()
            curve.moveTo(x(0), y(scores.first()))
            for (i in 1..scores.lastIndex) curve.lineTo(x(i), y(scores[i]))
            paint.color = 0xFF9AF4E3.toInt()
            paint.strokeWidth = dp(3f)
            canvas.drawPath(curve, paint)
            paint.style = Paint.Style.FILL
            canvas.drawCircle(x(scores.indexOf(peak)), y(peak), dp(4f), paint)
            curve.lineTo(x(scores.lastIndex), bottom)
            curve.lineTo(x(0), bottom)
            paint.shader = fill
            canvas.drawPath(curve, paint)
            paint.shader = null
        }
        paint.style = Paint.Style.STROKE
        paint.color = 0xFFFFCF87.toInt()
        paint.strokeWidth = dp(2.4f)
        paint.pathEffect = dashes
        canvas.drawLine(pad, y(threshold), right, y(threshold), paint)
        paint.pathEffect = null
    }
}
