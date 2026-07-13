package app.wordpaper.data

import android.content.Context
import android.content.SharedPreferences

/** Thin wrapper around the app's SharedPreferences. */
object Prefs {
    private const val FILE = "wordpaper_prefs"

    private fun sp(context: Context): SharedPreferences =
        context.getSharedPreferences(FILE, Context.MODE_PRIVATE)

    fun selectedStyleId(context: Context): String =
        sp(context).getString("selected_style", "") ?: ""

    fun setSelectedStyleId(context: Context, id: String) {
        sp(context).edit().putString("selected_style", id).apply()
    }

    fun customStylesJson(context: Context): String =
        sp(context).getString("custom_styles", "[]") ?: "[]"

    fun setCustomStylesJson(context: Context, json: String) {
        sp(context).edit().putString("custom_styles", json).apply()
    }

    /** Wallpaper target: "home", "lock", or "both". */
    fun target(context: Context): String =
        sp(context).getString("target", "both") ?: "both"

    fun setTarget(context: Context, value: String) {
        sp(context).edit().putString("target", value).apply()
    }

    fun dailyEnabled(context: Context): Boolean =
        sp(context).getBoolean("daily_enabled", false)

    fun setDailyEnabled(context: Context, value: Boolean) {
        sp(context).edit().putBoolean("daily_enabled", value).apply()
    }

    fun dailyChoiceMade(context: Context): Boolean =
        sp(context).getBoolean("daily_choice_made", false)

    fun setDailyChoiceMade(context: Context, value: Boolean) {
        sp(context).edit().putBoolean("daily_choice_made", value).apply()
    }

    fun lastAppliedEpochDay(context: Context): Long =
        sp(context).getLong("last_applied_day", 0L)

    fun setLastAppliedEpochDay(context: Context, value: Long) {
        sp(context).edit().putLong("last_applied_day", value).apply()
    }

    /** Premium styles unlocked via rewarded ads (store flavor only). */
    fun unlockedStyles(context: Context): Set<String> =
        sp(context).getStringSet("unlocked_styles", emptySet()) ?: emptySet()

    fun unlockStyle(context: Context, id: String) {
        val set = unlockedStyles(context).toMutableSet()
        set.add(id)
        sp(context).edit().putStringSet("unlocked_styles", set).apply()
    }

    /** One-time style-editor purchase (store flavor only). */
    fun editorUnlocked(context: Context): Boolean =
        sp(context).getBoolean("editor_unlocked", false)

    fun setEditorUnlocked(context: Context, value: Boolean) {
        sp(context).edit().putBoolean("editor_unlocked", value).apply()
    }

    /** "Shuffle" override: pins a specific word index for one specific day. */
    fun overrideEpochDay(context: Context): Long =
        sp(context).getLong("override_day", -1L)

    fun overrideIndex(context: Context): Int =
        sp(context).getInt("override_index", -1)

    fun setOverride(context: Context, epochDay: Long, index: Int) {
        sp(context).edit()
            .putLong("override_day", epochDay)
            .putInt("override_index", index)
            .apply()
    }
}
