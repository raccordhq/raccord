package app.wordpaper.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class StyleCodecTest {

    @Test
    fun roundTripsBuiltInsAndCustoms() {
        val custom = StyleStore.builtIns().first().copy(
            id = "custom_test",
            name = "Mine",
            builtIn = false,
            boxOpacity = 33,
            cornerRadius = 7,
            position = WallpaperStyle.POS_TOP,
            font = WallpaperStyle.FONT_MONO,
            showPhonetic = false,
            showExample = false,
        )
        val list = StyleStore.builtIns() + custom
        val decoded = StyleCodec.listFromJson(StyleCodec.listToJson(list))
        assertEquals(list, decoded)
    }

    @Test
    fun toleratesGarbageInput() {
        assertEquals(emptyList<WallpaperStyle>(), StyleCodec.listFromJson("not json"))
        assertEquals(emptyList<WallpaperStyle>(), StyleCodec.listFromJson(""))
    }

    @Test
    fun builtInsAreWellFormed() {
        val builtIns = StyleStore.builtIns()
        assertTrue("need at least 2 starter styles", builtIns.size >= 2)
        assertEquals("built-in ids must be unique", builtIns.size, builtIns.map { it.id }.toSet().size)
        for (style in builtIns) {
            assertTrue(style.builtIn)
            assertTrue(style.boxOpacity in 0..100)
            assertTrue(style.wordScale % 5 == 0)
            for (hex in listOf(style.bgTop, style.bgBottom, style.boxColor, style.textColor, style.accentColor)) {
                assertTrue("bad hex $hex in ${style.id}", Regex("^#[0-9A-Fa-f]{6}$").matches(hex))
            }
        }
    }
}
