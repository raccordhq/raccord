package app.wordpaper.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.text.Layout
import android.text.StaticLayout
import android.text.TextPaint
import app.wordpaper.data.WallpaperStyle
import app.wordpaper.data.Word
import java.util.Random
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

        // Decorative scene between background and the definition box.
        when (style.scene) {
            WallpaperStyle.SCENE_SAKURA -> drawSakura(canvas, w, h, unit)
            WallpaperStyle.SCENE_STARS -> drawStars(canvas, w, h, unit)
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

    /** Cherry branch with blossoms in the top area plus drifting petals. Deterministic. */
    private fun drawSakura(canvas: Canvas, w: Float, h: Float, unit: Float) {
        val rnd = Random(7L)
        val branchPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        branchPaint.color = 0xFF5D4037.toInt()
        branchPaint.style = Paint.Style.STROKE
        branchPaint.strokeCap = Paint.Cap.ROUND

        fun stroke(path: Path, width: Float) {
            branchPaint.strokeWidth = width
            canvas.drawPath(path, branchPaint)
        }

        val main = Path()
        main.moveTo(w * 1.05f, h * 0.045f)
        main.quadTo(w * 0.72f, h * 0.075f, w * 0.46f, h * 0.115f)
        main.quadTo(w * 0.36f, h * 0.13f, w * 0.27f, h * 0.175f)
        stroke(main, 2.0f * unit)

        val sub1 = Path()
        sub1.moveTo(w * 0.62f, h * 0.092f)
        sub1.quadTo(w * 0.55f, h * 0.13f, w * 0.50f, h * 0.185f)
        stroke(sub1, 1.1f * unit)

        val sub2 = Path()
        sub2.moveTo(w * 0.80f, h * 0.068f)
        sub2.quadTo(w * 0.76f, h * 0.10f, w * 0.70f, h * 0.135f)
        stroke(sub2, 0.9f * unit)

        val petalPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        val centerPaint = Paint(Paint.ANTI_ALIAS_FLAG)
        centerPaint.color = 0xFFE8608A.toInt()

        fun blossom(cx: Float, cy: Float, size: Float, baseRotation: Float) {
            for (i in 0 until 5) {
                petalPaint.color = if (i % 2 == 0) 0xFFFFC9DC.toInt() else 0xFFF7AECB.toInt()
                canvas.save()
                canvas.rotate(baseRotation + 72f * i, cx, cy)
                canvas.drawOval(
                    RectF(cx - size * 0.30f, cy - size, cx + size * 0.30f, cy - size * 0.12f),
                    petalPaint,
                )
                canvas.restore()
            }
            canvas.drawCircle(cx, cy, size * 0.20f, centerPaint)
        }

        val clusters = listOf(
            0.27f to 0.175f, 0.33f to 0.152f, 0.50f to 0.185f, 0.47f to 0.142f,
            0.70f to 0.135f, 0.64f to 0.103f, 0.86f to 0.072f, 0.55f to 0.163f,
            0.40f to 0.122f, 0.75f to 0.112f, 0.30f to 0.132f, 0.93f to 0.055f,
        )
        for ((fx, fy) in clusters) {
            val size = (1.7f + rnd.nextFloat() * 1.1f) * unit
            blossom(w * fx, h * fy, size, rnd.nextFloat() * 72f)
        }

        // Drifting petals over the rest of the screen.
        for (i in 0 until 26) {
            val x = rnd.nextFloat() * w
            val y = h * (0.22f + rnd.nextFloat() * 0.72f)
            val s = (0.55f + rnd.nextFloat() * 0.55f) * unit
            petalPaint.color = applyOpacity(0xFFF7AECB.toInt(), 35 + rnd.nextInt(45))
            canvas.save()
            canvas.rotate(rnd.nextFloat() * 360f, x, y)
            canvas.drawOval(RectF(x - s * 0.62f, y - s * 0.34f, x + s * 0.62f, y + s * 0.34f), petalPaint)
            canvas.restore()
        }
    }

    /** Star field with a few bright glinting stars and faint streaks. Deterministic. */
    private fun drawStars(canvas: Canvas, w: Float, h: Float, unit: Float) {
        val rnd = Random(11L)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        for (i in 0 until 150) {
            val x = rnd.nextFloat() * w
            val y = rnd.nextFloat() * h
            val radius = (0.10f + rnd.nextFloat() * 0.32f) * unit
            val alpha = 30 + rnd.nextInt(70)
            val base = if (rnd.nextFloat() < 0.22f) 0xFFAECBFF.toInt() else 0xFFFFFFFF.toInt()
            paint.color = applyOpacity(base, alpha)
            canvas.drawCircle(x, y, radius, paint)
        }

        // A handful of bright stars with cross glints.
        val glint = Paint(Paint.ANTI_ALIAS_FLAG)
        glint.strokeWidth = 0.14f * unit
        for (i in 0 until 8) {
            val x = rnd.nextFloat() * w
            val y = rnd.nextFloat() * h * 0.8f
            paint.color = 0xFFFFFFFF.toInt()
            canvas.drawCircle(x, y, 0.45f * unit, paint)
            glint.color = applyOpacity(0xFFFFFFFF.toInt(), 55)
            val len = 2.0f * unit
            canvas.drawLine(x - len, y, x + len, y, glint)
            canvas.drawLine(x, y - len, x, y + len, glint)
        }

        // Two faint shooting-star streaks.
        val streak = Paint(Paint.ANTI_ALIAS_FLAG)
        streak.strokeWidth = 0.22f * unit
        streak.strokeCap = Paint.Cap.ROUND
        streak.color = applyOpacity(0xFFFFFFFF.toInt(), 24)
        canvas.drawLine(w * 0.18f, h * 0.10f, w * 0.30f, h * 0.16f, streak)
        canvas.drawLine(w * 0.70f, h * 0.30f, w * 0.80f, h * 0.36f, streak)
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
