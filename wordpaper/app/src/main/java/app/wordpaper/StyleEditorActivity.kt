package app.wordpaper

import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.view.View
import android.widget.EditText
import android.widget.GridLayout
import android.widget.ImageView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.widget.doAfterTextChanged
import app.wordpaper.data.Prefs
import app.wordpaper.data.StyleStore
import app.wordpaper.data.WallpaperStyle
import app.wordpaper.data.Word
import app.wordpaper.render.WallpaperRenderer
import app.wordpaper.work.WallpaperApplier
import com.google.android.material.appbar.MaterialToolbar
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.slider.Slider
import com.google.android.material.textfield.TextInputEditText
import java.util.UUID
import java.util.concurrent.Executors

class StyleEditorActivity : AppCompatActivity() {

    companion object {
        const val EXTRA_STYLE_ID = "style_id"
        const val EXTRA_BASE_ID = "base_id"

        private val HEX_RE = Regex("^#[0-9a-fA-F]{6}$")

        private val PALETTE = listOf(
            "#FFFFFF", "#F5EFE2", "#FFE8D6", "#FFD166", "#FFB36B", "#FF8FA3",
            "#FF6B95", "#C2334D", "#8C4A2F", "#B08968", "#8FD3FF", "#54A0FF",
            "#3D5A80", "#1D3A5F", "#16283F", "#0E1726", "#101418", "#0A0F0B",
            "#1B4332", "#2D6A4F", "#54F28B", "#CFF8DC", "#9B5DE5", "#22262B",
            "#6C757D", "#EAF2FF", "#3A2030", "#000000",
        )

        private fun newId(): String =
            "custom_" + UUID.randomUUID().toString().substring(0, 8)
    }

    private val executor = Executors.newSingleThreadExecutor()
    private var renderSeq = 0
    private var suppress = false

    private lateinit var working: WallpaperStyle
    private var editingExistingId: String? = null
    private lateinit var preview: ImageView
    private lateinit var previewWord: Word

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_style_editor)

        preview = findViewById(R.id.editorPreview)
        previewWord = WallpaperApplier.todaysWord(this)

        val styleId = intent.getStringExtra(EXTRA_STYLE_ID)
        val baseId = intent.getStringExtra(EXTRA_BASE_ID)
        val base = (styleId ?: baseId)?.let { StyleStore.byId(this, it) }

        editingExistingId = if (styleId != null && base != null && !base.builtIn) styleId else null
        working = when {
            base == null -> defaultNewStyle()
            editingExistingId != null -> base
            else -> base.copy(
                id = newId(),
                name = getString(R.string.duplicate_suffix, base.name),
                builtIn = false,
                tier = WallpaperStyle.TIER_FREE,
            )
        }

        val toolbar = findViewById<MaterialToolbar>(R.id.editorToolbar)
        toolbar.title = getString(
            if (editingExistingId != null) R.string.editor_title_edit else R.string.editor_title_new
        )
        toolbar.setNavigationOnClickListener { finish() }

        bindControls()
        renderPreview()
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdown()
    }

    private fun defaultNewStyle(): WallpaperStyle = WallpaperStyle(
        id = newId(),
        name = getString(R.string.new_style_default_name),
        builtIn = false,
        bgTop = "#101418",
        bgBottom = "#1D3A5F",
        boxMode = WallpaperStyle.BOX_CARD,
        boxColor = "#FFFFFF",
        boxOpacity = 14,
        textColor = "#EAF2FF",
        accentColor = "#8FD3FF",
        cornerRadius = 24,
        position = WallpaperStyle.POS_CENTER,
        font = WallpaperStyle.FONT_SANS,
        wordScale = 100,
        showPhonetic = true,
        showExample = true,
    )

    private fun bindControls() {
        suppress = true

        val nameInput = findViewById<TextInputEditText>(R.id.nameInput)
        nameInput.setText(working.name)
        nameInput.doAfterTextChanged { text ->
            if (!suppress) working = working.copy(name = text?.toString().orEmpty())
        }

        val boxModeGroup = findViewById<MaterialButtonToggleGroup>(R.id.boxModeGroup)
        boxModeGroup.check(
            when (working.boxMode) {
                WallpaperStyle.BOX_OUTLINE -> R.id.btnBoxOutline
                WallpaperStyle.BOX_NONE -> R.id.btnBoxNone
                else -> R.id.btnBoxCard
            }
        )
        boxModeGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked || suppress) return@addOnButtonCheckedListener
            working = working.copy(
                boxMode = when (checkedId) {
                    R.id.btnBoxOutline -> WallpaperStyle.BOX_OUTLINE
                    R.id.btnBoxNone -> WallpaperStyle.BOX_NONE
                    else -> WallpaperStyle.BOX_CARD
                }
            )
            renderPreview()
        }

        val radiusSlider = findViewById<Slider>(R.id.radiusSlider)
        radiusSlider.value = working.cornerRadius.coerceIn(0, 48).toFloat()
        radiusSlider.addOnChangeListener { _, value, fromUser ->
            if (!fromUser) return@addOnChangeListener
            working = working.copy(cornerRadius = value.toInt())
            renderPreview()
        }

        val opacitySlider = findViewById<Slider>(R.id.opacitySlider)
        opacitySlider.value = working.boxOpacity.coerceIn(0, 100).toFloat()
        opacitySlider.addOnChangeListener { _, value, fromUser ->
            if (!fromUser) return@addOnChangeListener
            working = working.copy(boxOpacity = value.toInt())
            renderPreview()
        }

        val positionGroup = findViewById<MaterialButtonToggleGroup>(R.id.positionGroup)
        positionGroup.check(
            when (working.position) {
                WallpaperStyle.POS_TOP -> R.id.btnPosTop
                WallpaperStyle.POS_BOTTOM -> R.id.btnPosBottom
                else -> R.id.btnPosCenter
            }
        )
        positionGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked || suppress) return@addOnButtonCheckedListener
            working = working.copy(
                position = when (checkedId) {
                    R.id.btnPosTop -> WallpaperStyle.POS_TOP
                    R.id.btnPosBottom -> WallpaperStyle.POS_BOTTOM
                    else -> WallpaperStyle.POS_CENTER
                }
            )
            renderPreview()
        }

        val sceneGroup = findViewById<MaterialButtonToggleGroup>(R.id.sceneGroup)
        sceneGroup.check(
            when (working.scene) {
                WallpaperStyle.SCENE_SAKURA -> R.id.btnSceneSakura
                WallpaperStyle.SCENE_STARS -> R.id.btnSceneStars
                else -> R.id.btnSceneNone
            }
        )
        sceneGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked || suppress) return@addOnButtonCheckedListener
            working = working.copy(
                scene = when (checkedId) {
                    R.id.btnSceneSakura -> WallpaperStyle.SCENE_SAKURA
                    R.id.btnSceneStars -> WallpaperStyle.SCENE_STARS
                    else -> WallpaperStyle.SCENE_NONE
                }
            )
            renderPreview()
        }

        val fontGroup = findViewById<MaterialButtonToggleGroup>(R.id.fontGroup)
        fontGroup.check(
            when (working.font) {
                WallpaperStyle.FONT_SERIF -> R.id.btnFontSerif
                WallpaperStyle.FONT_MONO -> R.id.btnFontMono
                else -> R.id.btnFontSans
            }
        )
        fontGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked || suppress) return@addOnButtonCheckedListener
            working = working.copy(
                font = when (checkedId) {
                    R.id.btnFontSerif -> WallpaperStyle.FONT_SERIF
                    R.id.btnFontMono -> WallpaperStyle.FONT_MONO
                    else -> WallpaperStyle.FONT_SANS
                }
            )
            renderPreview()
        }

        val wordScaleSlider = findViewById<Slider>(R.id.wordScaleSlider)
        val step = 5
        val snapped = (working.wordScale.coerceIn(60, 150) / step) * step
        wordScaleSlider.value = snapped.toFloat()
        wordScaleSlider.addOnChangeListener { _, value, fromUser ->
            if (!fromUser) return@addOnChangeListener
            working = working.copy(wordScale = value.toInt())
            renderPreview()
        }

        val phoneticSwitch = findViewById<MaterialSwitch>(R.id.phoneticSwitch)
        phoneticSwitch.isChecked = working.showPhonetic
        phoneticSwitch.setOnCheckedChangeListener { _, checked ->
            if (suppress) return@setOnCheckedChangeListener
            working = working.copy(showPhonetic = checked)
            renderPreview()
        }

        val exampleSwitch = findViewById<MaterialSwitch>(R.id.exampleSwitch)
        exampleSwitch.isChecked = working.showExample
        exampleSwitch.setOnCheckedChangeListener { _, checked ->
            if (suppress) return@setOnCheckedChangeListener
            working = working.copy(showExample = checked)
            renderPreview()
        }

        bindHex(R.id.hexBgTop, R.id.dotBgTop, working.bgTop) { working = working.copy(bgTop = it) }
        bindHex(R.id.hexBgBottom, R.id.dotBgBottom, working.bgBottom) { working = working.copy(bgBottom = it) }
        bindHex(R.id.hexBox, R.id.dotBox, working.boxColor) { working = working.copy(boxColor = it) }
        bindHex(R.id.hexText, R.id.dotText, working.textColor) { working = working.copy(textColor = it) }
        bindHex(R.id.hexAccent, R.id.dotAccent, working.accentColor) { working = working.copy(accentColor = it) }

        findViewById<MaterialButton>(R.id.btnSave).setOnClickListener { save() }

        suppress = false
    }

    private fun bindHex(editId: Int, dotId: Int, initial: String, set: (String) -> Unit) {
        val edit = findViewById<EditText>(editId)
        val dot = findViewById<View>(dotId)

        fun updateDot(hex: String) {
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(WallpaperRenderer.parseColor(hex))
            drawable.setStroke(
                (1.5f * resources.displayMetrics.density).toInt(),
                0x33000000,
            )
            dot.background = drawable
        }

        edit.setText(initial)
        updateDot(initial)

        edit.doAfterTextChanged { text ->
            if (suppress) return@doAfterTextChanged
            val raw = text?.toString()?.trim().orEmpty()
            val normalized = if (raw.startsWith("#")) raw else "#$raw"
            if (HEX_RE.matches(normalized)) {
                val hex = normalized.uppercase()
                set(hex)
                updateDot(hex)
                renderPreview()
            }
        }

        dot.setOnClickListener {
            showPalette { hex -> edit.setText(hex) }
        }
    }

    private fun showPalette(onPick: (String) -> Unit) {
        val density = resources.displayMetrics.density
        val grid = GridLayout(this)
        grid.columnCount = 6
        val pad = (16f * density).toInt()
        grid.setPadding(pad, pad, pad, pad)

        val dialog = MaterialAlertDialogBuilder(this)
            .setTitle(R.string.pick_color_title)
            .setView(grid)
            .setNegativeButton(R.string.cancel, null)
            .create()

        for (hex in PALETTE) {
            val cell = View(this)
            val size = (42f * density).toInt()
            val margin = (5f * density).toInt()
            val lp = GridLayout.LayoutParams()
            lp.width = size
            lp.height = size
            lp.setMargins(margin, margin, margin, margin)
            cell.layoutParams = lp
            val drawable = GradientDrawable()
            drawable.shape = GradientDrawable.OVAL
            drawable.setColor(WallpaperRenderer.parseColor(hex))
            drawable.setStroke((1.5f * density).toInt(), 0x33000000)
            cell.background = drawable
            cell.setOnClickListener {
                onPick(hex)
                dialog.dismiss()
            }
            grid.addView(cell)
        }

        dialog.show()
    }

    private fun renderPreview() {
        val style = working
        val size = WallpaperApplier.displaySize(this)
        val density = resources.displayMetrics.density
        val word = previewWord
        val seq = ++renderSeq
        executor.execute {
            val bitmap = WallpaperRenderer.render(
                style, word, size.x / 2, size.y / 2, density / 2f,
            )
            runOnUiThread {
                if (!isDestroyed && seq == renderSeq) preview.setImageBitmap(bitmap)
            }
        }
    }

    private fun save() {
        val name = working.name.trim().ifEmpty { getString(R.string.new_style_default_name) }
        val toSave = working.copy(name = name, builtIn = false, tier = WallpaperStyle.TIER_FREE)
        StyleStore.upsertCustom(this, toSave)
        Prefs.setSelectedStyleId(this, toSave.id)
        Toast.makeText(this, R.string.style_saved_toast, Toast.LENGTH_SHORT).show()
        finish()
    }
}
