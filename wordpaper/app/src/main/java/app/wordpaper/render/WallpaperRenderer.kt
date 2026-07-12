package app.wordpaper.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import app.wordpaper.data.WallpaperStyle
import app.wordpaper.data.Word
import kotlin.math.max

/**
 * Draws a word + definition wallpaper as a bitmap.
 *
 * The same code renders the in-app preview and the actual wallpaper, so what
 * you see is exactly what gets set. All measurements are proportional to the
 * bitmap width ("unit" = 1% of width); corner radius uses dp via [render]'s
 * density argument.
 */
object WallpaperRenderer {

    fun parseColor(hex: String): Int = try {
        Color.parseColor(hex.trim())
    } catch (e: Exception) {
        Color.DKGRAY
    }

    fun applyOpacity(color: Int, opacityPercent: Int): Int {
        val alpha = (255 * opacityPercent.coerceIn(0, 100)) / 100
        return (color and 0x00FFFFFF) or (alpha shl 24)
    }

    fun render(style: WallpaperStyle, word: Word, width: Int, height: Int, density: Float): Bitmap {
        val bitmap = Bitmap.createBitmap(max(1, width), max(1, height), Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        val w = bitmap.width.toFloat()
        val h = bitmap.height.toFloat()
        val unit = w / 100f

        // Background: solid color or vertical gradient.
        val bgTop = parseColor(style.bgTop)
        val bgBottom = parseColor(style.bgBottom)
        if (bgTop == bgBottom) {
            canvas.drawColor(bgTop)
        } else {
            val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG)
            bgPaint.shader = LinearGradient(0f, 0f, 0f, h, bgTop, bgBottom, Shader.TileMode.CLAMP)
            canvas.drawRect(0f, 0f, w, h, bgPaint)
        }

        val textColor = parseColor(style.textColor)
        val accent = parseColor(style.accentColor)
        val baseFont = when (style.font) {
            WallpaperStyle.FONT_SERIF -> Typeface.SERIF
            WallpaperStyle.FONT_MONO -> Typeface.MONOSPACE
            else -> Typeface.SANS_SERIF
        }

        val margin = 7f * unit
        val pad = 6.2f * unit
        val boxWidth = w - 2f * margin
        val contentWidth = max(1f, boxWidth - 2f * pad).toInt()

        val wordPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
        wordPaint.color = accent
        wordPaint.typeface = Typeface.create(baseFont, Typeface.BOLD)
        wordPaint.textSize = 10.5f * unit * (style.wordScale.coerceIn(40, 200) / 100f)

        val metaPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
        metaPaint.color = applyOpacity(textColor, 78)
        metaPaint.typeface = Typeface.create(baseFont, Typeface.ITALIC)
        metaPaint.textSize = 3.6f * unit

        val defPaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
        defPaint.color = textColor
        defPaint.typeface = baseFont
        defPaint.textSize = 4.7f * unit

        val examplePaint = TextPaint(Paint.ANTI_ALIAS_FLAG)
        examplePaint.color = applyOpacity(textColor, 72)
        examplePaint.typeface = Typeface.create(baseFont, Typeface.ITALIC)
        examplePaint.textSize = 3.9f * unit

        val wordLayout = makeLayout(word.word, wordPaint, contentWidth)
        val metaText = buildString {
            append(word.pos)
            if (style.showPhonetic && word.phonetic.isNotBlank()) {
                append("  ·  ")
                append(word.phonetic)
            }
        }
        val metaLayout = if (metaText.isNotBlank()) makeLayout(metaText, metaPaint, contentWidth) else null
        val defLayout = makeLayout(word.definition, defPaint, contentWidth)
        val exampleLayout = if (style.showExample && word.example.isNotBlank()) {
            makeLayout("“" + word.example + "”", examplePaint, contentWidth)
        } else {
            null
        }

        val gapSmall = 1.6f * unit
        val ruleGap = 3.2f * unit
        val ruleHeight = 0.45f * unit
        val exampleGap = 2.4f * unit

        var innerHeight = wordLayout.height.toFloat()
        if (metaLayout != null) innerHeight += gapSmall + metaLayout.height
        innerHeight += ruleGap + ruleHeight + ruleGap + defLayout.height
        if (exampleLayout != null) innerHeight += exampleGap + exampleLayout.height

        val boxHeight = innerHeight + 2f * pad
        val topLimit = 4f * unit
        val boxTop = when (style.position) {
            WallpaperStyle.POS_TOP -> h * 0.13f
            WallpaperStyle.POS_BOTTOM -> h - boxHeight - h * 0.10f
            else -> (h - boxHeight) / 2f
        }.coerceIn(topLimit, max(topLimit, h - boxHeight - topLimit))

        val boxRect = RectF(margin, boxTop, margin + boxWidth, boxTop + boxHeight)
        val radius = style.cornerRadius.coerceIn(0, 64) * density

        when (style.boxMode) {
            WallpaperStyle.BOX_NONE -> Unit
            WallpaperStyle.BOX_OUTLINE -> {
                if (style.boxOpacity > 0) {
                    val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
                    fillPaint.color = applyOpacity(parseColor(style.boxColor), style.boxOpacity)
                    canvas.drawRoundRect(boxRect, radius, radius, fillPaint)
                }
                val strokePaint = Paint(Paint.ANTI_ALIAS_FLAG)
                strokePaint.color = accent
                strokePaint.style = Paint.Style.STROKE
                strokePaint.strokeWidth = max(2f, 0.45f * unit)
                canvas.drawRoundRect(boxRect, radius, radius, strokePaint)
            }
            else -> {
                val fillPaint = Paint(Paint.ANTI_ALIAS_FLAG)
                fillPaint.color = applyOpacity(parseColor(style.boxColor), style.boxOpacity)
                fillPaint.setShadowLayer(2.4f * unit, 0f, 1.1f * unit, applyOpacity(Color.BLACK, 28))
                canvas.drawRoundRect(boxRect, radius, radius, fillPaint)
            }
        }

        var y = boxTop + pad
        val x = margin + pad
        y = drawLayout(canvas, wordLayout, x, y)
        if (metaLayout != null) {
            y += gapSmall
            y = drawLayout(canvas, metaLayout, x, y)
        }
        y += ruleGap
        val rulePaint = Paint(Paint.ANTI_ALIAS_FLAG)
        rulePaint.color = accent
        canvas.drawRoundRect(RectF(x, y, x + 13f * unit, y + ruleHeight), ruleHeight, ruleHeight, rulePaint)
        y += ruleHeight + ruleGap
        y = drawLayout(canvas, defLayout, x, y)
        if (exampleLayout != null) {
            y += exampleGap
            drawLayout(canvas, exampleLayout, x, y)
        }

        return bitmap
    }

    private fun makeLayout(text: CharSequence, paint: TextPaint, width: Int): StaticLayout =
        StaticLayout.Builder.obtain(text, 0, text.length, paint, width)
            .setAlignment(Layout.Alignment.ALIGN_NORMAL)
            .setLineSpacing(0f, 1.12f)
            .setIncludePad(false)
            .build()

    private fun drawLayout(canvas: Canvas, layout: StaticLayout, x: Float, y: Float): Float {
        canvas.save()
        canvas.translate(x, y)
        layout.draw(canvas)
        canvas.restore()
        return y + layout.height
    }
}
