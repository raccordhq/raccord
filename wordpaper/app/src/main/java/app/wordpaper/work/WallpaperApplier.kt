package app.wordpaper.work

import android.app.WallpaperManager
import android.content.Context
import android.graphics.Point
import android.os.Build
import android.view.WindowManager
import app.wordpaper.data.Prefs
import app.wordpaper.data.StyleStore
import app.wordpaper.data.Word
import app.wordpaper.data.WordBook
import app.wordpaper.render.WallpaperRenderer
import java.time.LocalDate

/** Renders today's word with the selected style and sets it as wallpaper. */
object WallpaperApplier {

    fun todaysWord(context: Context): Word {
        val book = WordBook.get(context)
        val today = LocalDate.now().toEpochDay()
        val overrideDay = Prefs.overrideEpochDay(context)
        val overrideIndex = Prefs.overrideIndex(context)
        if (overrideDay == today && overrideIndex in book.words.indices) {
            return book.words[overrideIndex]
        }
        return book.wordForDay(LocalDate.now())
    }

    fun displaySize(context: Context): Point {
        val wm = context.getSystemService(Context.WINDOW_SERVICE) as WindowManager
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = wm.maximumWindowMetrics.bounds
            Point(bounds.width(), bounds.height())
        } else {
            @Suppress("DEPRECATION")
            Point().also { wm.defaultDisplay.getRealSize(it) }
        }
    }

    fun apply(context: Context): Word {
        val word = todaysWord(context)
        val style = StyleStore.selected(context)
        val size = displaySize(context)
        val density = context.resources.displayMetrics.density
        val bitmap = WallpaperRenderer.render(style, word, size.x, size.y, density)
        val manager = WallpaperManager.getInstance(context)
        val flags = when (Prefs.target(context)) {
            "home" -> WallpaperManager.FLAG_SYSTEM
            "lock" -> WallpaperManager.FLAG_LOCK
            else -> WallpaperManager.FLAG_SYSTEM or WallpaperManager.FLAG_LOCK
        }
        try {
            manager.setBitmap(bitmap, null, true, flags)
        } finally {
            bitmap.recycle()
        }
        Prefs.setLastAppliedEpochDay(context, LocalDate.now().toEpochDay())
        return word
    }
}
