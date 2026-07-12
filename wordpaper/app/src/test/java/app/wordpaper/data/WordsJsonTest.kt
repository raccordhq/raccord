package app.wordpaper.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Validates the bundled dataset so a bad edit can never ship. */
class WordsJsonTest {

    private fun load(): List<Word> {
        val file = File("src/main/assets/words.json")
        assertTrue("words.json should exist at ${file.absolutePath}", file.exists())
        return WordBook.parse(file.readText())
    }

    @Test
    fun datasetIsValid() {
        val words = load()
        assertTrue("at least 120 words, got ${words.size}", words.size >= 120)
        assertTrue(
            "count ${words.size} must not be a multiple of the schedule multiplier",
            words.size % WordSchedule.MULTIPLIER.toInt() != 0,
        )
        val unique = words.map { it.word.lowercase() }.toSet()
        assertEquals("duplicate words present", words.size, unique.size)
        for (w in words) {
            assertTrue("blank word", w.word.isNotBlank())
            assertTrue("blank pos for ${w.word}", w.pos.isNotBlank())
            assertTrue("blank definition for ${w.word}", w.definition.isNotBlank())
            assertTrue("definition too long for ${w.word}", w.definition.length <= 220)
            assertTrue("example too long for ${w.word}", w.example.length <= 180)
        }
    }

    @Test
    fun everyDayGetsAWordAndAYearIsVaried() {
        val words = load()
        val seen = (0 until 366)
            .map { WordSchedule.indexForDay(20_000L + it, words.size) }
            .toSet()
        assertTrue(
            "366 consecutive days should reach many distinct words, got ${seen.size}",
            seen.size >= minOf(words.size, 300),
        )
    }
}
