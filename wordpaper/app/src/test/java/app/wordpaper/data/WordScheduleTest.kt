package app.wordpaper.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class WordScheduleTest {

    @Test
    fun deterministic() {
        assertEquals(
            WordSchedule.indexForDay(20_000L, 180),
            WordSchedule.indexForDay(20_000L, 180),
        )
    }

    @Test
    fun coversEveryWordOverOneCycle() {
        for (count in intArrayOf(7, 53, 150, 180, 181, 200)) {
            val seen = (0 until count)
                .map { WordSchedule.indexForDay(1000L + it, count) }
                .toSet()
            assertEquals("count=$count", count, seen.size)
        }
    }

    @Test
    fun inRangeForAnyDay() {
        for (day in longArrayOf(-40_000L, -1L, 0L, 1L, 40_000L)) {
            val index = WordSchedule.indexForDay(day, 200)
            assertTrue("day=$day produced $index", index in 0 until 200)
        }
    }

    @Test
    fun consecutiveDaysDiffer() {
        val a = WordSchedule.indexForDay(20_000L, 200)
        val b = WordSchedule.indexForDay(20_001L, 200)
        assertTrue(a != b)
    }
}
