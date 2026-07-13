package app.wordpaper.data

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/**
 * Everything that controls how the definition box looks on the wallpaper.
 * Colors are "#RRGGBB" strings; sizes are device-independent knobs.
 *
 * [scene] draws decorative artwork (procedural, deterministic) between the
 * background gradient and the definition box. [tier] marks how a built-in
 * style is obtained in monetized builds: free, or unlocked via rewarded ad.
 */
data class WallpaperStyle(
    val id: String,
    val name: String,
    val builtIn: Boolean,
    val bgTop: String,
    val bgBottom: String,
    val boxMode: String,
    val boxColor: String,
    val boxOpacity: Int,
    val textColor: String,
    val accentColor: String,
    val cornerRadius: Int,
    val position: String,
    val font: String,
    val wordScale: Int,
    val showPhonetic: Boolean,
    val showExample: Boolean,
    val scene: String = SCENE_NONE,
    val tier: String = TIER_FREE,
) {
    companion object {
        const val BOX_CARD = "card"
        const val BOX_OUTLINE = "outline"
        const val BOX_NONE = "none"
        const val POS_TOP = "top"
        const val POS_CENTER = "center"
        const val POS_BOTTOM = "bottom"
        const val FONT_SANS = "sans"
        const val FONT_SERIF = "serif"
        const val FONT_MONO = "mono"
        const val SCENE_NONE = "none"
        const val SCENE_SAKURA = "sakura"
        const val SCENE_STARS = "stars"
        const val TIER_FREE = "free"
        const val TIER_REWARD = "reward"

        val SCENES = listOf(SCENE_NONE, SCENE_SAKURA, SCENE_STARS)
        val TIERS = listOf(TIER_FREE, TIER_REWARD)
    }
}

/** JSON (de)serialization, kept free of Android types so it is unit-testable. */
object StyleCodec {

    fun toJson(style: WallpaperStyle): JSONObject = JSONObject()
        .put("id", style.id)
        .put("name", style.name)
        .put("builtIn", style.builtIn)
        .put("bgTop", style.bgTop)
        .put("bgBottom", style.bgBottom)
        .put("boxMode", style.boxMode)
        .put("boxColor", style.boxColor)
        .put("boxOpacity", style.boxOpacity)
        .put("textColor", style.textColor)
        .put("accentColor", style.accentColor)
        .put("cornerRadius", style.cornerRadius)
        .put("position", style.position)
        .put("font", style.font)
        .put("wordScale", style.wordScale)
        .put("showPhonetic", style.showPhonetic)
        .put("showExample", style.showExample)
        .put("scene", style.scene)
        .put("tier", style.tier)

    fun fromJson(o: JSONObject): WallpaperStyle = WallpaperStyle(
        id = o.getString("id"),
        name = o.optString("name", "Style"),
        builtIn = o.optBoolean("builtIn", false),
        bgTop = o.optString("bgTop", "#101418"),
        bgBottom = o.optString("bgBottom", "#101418"),
        boxMode = o.optString("boxMode", WallpaperStyle.BOX_CARD),
        boxColor = o.optString("boxColor", "#FFFFFF"),
        boxOpacity = o.optInt("boxOpacity", 90),
        textColor = o.optString("textColor", "#22262B"),
        accentColor = o.optString("accentColor", "#54A0FF"),
        cornerRadius = o.optInt("cornerRadius", 24),
        position = o.optString("position", WallpaperStyle.POS_CENTER),
        font = o.optString("font", WallpaperStyle.FONT_SANS),
        wordScale = o.optInt("wordScale", 100),
        showPhonetic = o.optBoolean("showPhonetic", true),
        showExample = o.optBoolean("showExample", true),
        scene = o.optString("scene", WallpaperStyle.SCENE_NONE),
        tier = o.optString("tier", WallpaperStyle.TIER_FREE),
    )

    fun listToJson(styles: List<WallpaperStyle>): String {
        val arr = JSONArray()
        for (s in styles) arr.put(toJson(s))
        return arr.toString()
    }

    fun listFromJson(text: String): List<WallpaperStyle> = try {
        val arr = JSONArray(text)
        (0 until arr.length()).map { fromJson(arr.getJSONObject(it)) }
    } catch (e: Exception) {
        emptyList()
    }
}

/** Built-in starter styles plus user-created styles persisted in prefs. */
object StyleStore {

    fun builtIns(): List<WallpaperStyle> = listOf(
        // ---- Free tier -------------------------------------------------
        WallpaperStyle(
            id = "builtin_paper", name = "Ink & Paper", builtIn = true,
            bgTop = "#F5EFE2", bgBottom = "#EDE2CC",
            boxMode = WallpaperStyle.BOX_CARD, boxColor = "#FFFDF7", boxOpacity = 96,
            textColor = "#22262B", accentColor = "#8C4A2F",
            cornerRadius = 20, position = WallpaperStyle.POS_CENTER,
            font = WallpaperStyle.FONT_SERIF,
            wordScale = 100, showPhonetic = true, showExample = true,
        ),
        WallpaperStyle(
            id = "builtin_midnight", name = "Midnight Glass", builtIn = true,
            bgTop = "#0E1726", bgBottom = "#1D3A5F",
            boxMode = WallpaperStyle.BOX_CARD, boxColor = "#FFFFFF", boxOpacity = 12,
            textColor = "#EAF2FF", accentColor = "#8FD3FF",
            cornerRadius = 28, position = WallpaperStyle.POS_BOTTOM,
            font = WallpaperStyle.FONT_SANS,
            wordScale = 100, showPhonetic = true, showExample = true,
        ),
        WallpaperStyle(
            id = "builtin_terminal", name = "Terminal", builtIn = true,
            bgTop = "#0A0F0B", bgBottom = "#0A0F0B",
            boxMode = WallpaperStyle.BOX_OUTLINE, boxColor = "#0A0F0B", boxOpacity = 0,
            textColor = "#CFF8DC", accentColor = "#54F28B",
            cornerRadius = 8, position = WallpaperStyle.POS_TOP,
            font = WallpaperStyle.FONT_MONO,
            wordScale = 90, showPhonetic = false, showExample = false,
        ),
        WallpaperStyle(
            id = "builtin_sunrise", name = "Sunrise", builtIn = true,
            bgTop = "#FFB36B", bgBottom = "#FF6B95",
            boxMode = WallpaperStyle.BOX_CARD, boxColor = "#FFF7EE", boxOpacity = 90,
            textColor = "#3A2030", accentColor = "#C2334D",
            cornerRadius = 32, position = WallpaperStyle.POS_CENTER,
            font = WallpaperStyle.FONT_SANS,
            wordScale = 110, showPhonetic = true, showExample = true,
        ),
        WallpaperStyle(
            id = "builtin_blueprint", name = "Blueprint", builtIn = true,
            bgTop = "#14274E", bgBottom = "#14274E",
            boxMode = WallpaperStyle.BOX_OUTLINE, boxColor = "#14274E", boxOpacity = 0,
            textColor = "#DCE8FF", accentColor = "#6FA8FF",
            cornerRadius = 4, position = WallpaperStyle.POS_CENTER,
            font = WallpaperStyle.FONT_MONO,
            wordScale = 95, showPhonetic = true, showExample = true,
        ),
        // ---- Premium scene styles (rewarded unlock in store builds) ----
        WallpaperStyle(
            id = "builtin_sakura", name = "Sakura", builtIn = true,
            bgTop = "#FFF5F1", bgBottom = "#FFDCE8",
            boxMode = WallpaperStyle.BOX_CARD, boxColor = "#FFFFFF", boxOpacity = 88,
            textColor = "#4A2C3A", accentColor = "#D6336C",
            cornerRadius = 26, position = WallpaperStyle.POS_BOTTOM,
            font = WallpaperStyle.FONT_SERIF,
            wordScale = 100, showPhonetic = true, showExample = true,
            scene = WallpaperStyle.SCENE_SAKURA, tier = WallpaperStyle.TIER_REWARD,
        ),
        WallpaperStyle(
            id = "builtin_starlight", name = "Starlight", builtIn = true,
            bgTop = "#0B1026", bgBottom = "#1B2A52",
            boxMode = WallpaperStyle.BOX_CARD, boxColor = "#FFFFFF", boxOpacity = 10,
            textColor = "#E9EEFF", accentColor = "#FFD86B",
            cornerRadius = 28, position = WallpaperStyle.POS_CENTER,
            font = WallpaperStyle.FONT_SANS,
            wordScale = 100, showPhonetic = true, showExample = true,
            scene = WallpaperStyle.SCENE_STARS, tier = WallpaperStyle.TIER_REWARD,
        ),
    )

    fun customs(context: Context): List<WallpaperStyle> =
        StyleCodec.listFromJson(Prefs.customStylesJson(context)).filter { !it.builtIn }

    fun all(context: Context): List<WallpaperStyle> = builtIns() + customs(context)

    fun byId(context: Context, id: String): WallpaperStyle? =
        all(context).firstOrNull { it.id == id }

    fun selected(context: Context): WallpaperStyle =
        byId(context, Prefs.selectedStyleId(context)) ?: builtIns().first()

    fun upsertCustom(context: Context, style: WallpaperStyle) {
        val list = customs(context).toMutableList()
        val i = list.indexOfFirst { it.id == style.id }
        if (i >= 0) list[i] = style else list.add(style)
        Prefs.setCustomStylesJson(context, StyleCodec.listToJson(list))
    }

    fun deleteCustom(context: Context, id: String) {
        val list = customs(context).filter { it.id != id }
        Prefs.setCustomStylesJson(context, StyleCodec.listToJson(list))
    }
}
