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
            scene = WallpaperStyle.SCENE_STARS,
            tier = WallpaperStyle.TIER_FREE,
        )
        val list = StyleStore.builtIns() + custom
        val decoded = StyleCodec.listFromJson(StyleCodec.listToJson(list))
        assertEquals(list, decoded)
    }

    @Test
    fun oldJsonWithoutSceneAndTierStillParses() {
        val legacy = """[{"id":"custom_old","name":"Old","builtIn":false,
            "bgTop":"#101418","bgBottom":"#101418","boxMode":"card",
            "boxColor":"#FFFFFF","boxOpacity":90,"textColor":"#22262B",
            "accentColor":"#54A0FF","cornerRadius":24,"position":"center",
            "font":"sans","wordScale":100,"showPhonetic":true,"showExample":true}]"""
        val decoded = StyleCodec.listFromJson(legacy)
        assertEquals(1, decoded.size)
        assertEquals(WallpaperStyle.SCENE_NONE, decoded[0].scene)
        assertEquals(WallpaperStyle.TIER_FREE, decoded[0].tier)
    }

    @Test
    fun toleratesGarbageInput() {
        assertEquals(emptyList<WallpaperStyle>(), StyleCodec.listFromJson("not json"))
        assertEquals(emptyList<WallpaperStyle>(), StyleCodec.listFromJson(""))
    }

    @Test
    fun builtInsAreWellFormed() {
        val builtIns = StyleStore.builtIns()
        val free = builtIns.filter { it.tier == WallpaperStyle.TIER_FREE }
        val reward = builtIns.filter { it.tier == WallpaperStyle.TIER_REWARD }
        assertTrue("need at least 5 free starter styles", free.size >= 5)
        assertTrue("need at least 2 premium styles", reward.size >= 2)
        assertEquals("built-in ids must be unique", builtIns.size, builtIns.map { it.id }.toSet().size)
        for (style in builtIns) {
            assertTrue(style.builtIn)
            assertTrue("unknown scene ${style.scene}", style.scene in WallpaperStyle.SCENES)
            assertTrue("unknown tier ${style.tier}", style.tier in WallpaperStyle.TIERS)
            assertTrue(style.boxOpacity in 0..100)
            assertTrue(style.wordScale % 5 == 0)
            for (hex in listOf(style.bgTop, style.bgBottom, style.boxColor, style.textColor, style.accentColor)) {
                assertTrue("bad hex $hex in ${style.id}", Regex("^#[0-9A-Fa-f]{6}$").matches(hex))
            }
        }
    }
}
