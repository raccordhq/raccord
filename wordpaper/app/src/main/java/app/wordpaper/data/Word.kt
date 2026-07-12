package app.wordpaper.data

import android.content.Context
import org.json.JSONArray
import java.time.LocalDate

/** One dictionary entry shown on the wallpaper. */
data class Word(
    val word: String,
    val pos: String,
    val phonetic: String,
    val definition: String,
    val example: String,
)

/**
 * Deterministic word-of-the-day schedule.
 *
 * Consecutive days step through the list with a coprime multiplier so the
 * sequence feels shuffled while still visiting every word exactly once per
 * cycle (as long as the list size is not a multiple of [MULTIPLIER]).
 */
object WordSchedule {
    const val MULTIPLIER = 61L

    fun indexForDay(epochDay: Long, count: Int): Int {
        require(count > 0) { "word list is empty" }
        val day = ((epochDay % count) + count) % count
        return ((day * MULTIPLIER) % count).toInt()
    }
}

class WordBook(val words: List<Word>) {

    fun wordForDay(date: LocalDate): Word =
        words[WordSchedule.indexForDay(date.toEpochDay(), words.size)]

    companion object {
        @Volatile
        private var cached: WordBook? = null

        fun get(context: Context): WordBook =
            cached ?: synchronized(this) {
                cached ?: WordBook(parse(readAsset(context))).also { cached = it }
            }

        private fun readAsset(context: Context): String =
            context.assets.open("words.json").bufferedReader().use { it.readText() }

        fun parse(json: String): List<Word> {
            val arr = JSONArray(json)
            val out = ArrayList<Word>(arr.length())
            for (i in 0 until arr.length()) {
                val o = arr.getJSONObject(i)
                out.add(
                    Word(
                        word = o.getString("w"),
                        pos = o.getString("p"),
                        phonetic = o.optString("ph", ""),
                        definition = o.getString("d"),
                        example = o.optString("e", ""),
                    )
                )
            }
            return out
        }
    }
}
