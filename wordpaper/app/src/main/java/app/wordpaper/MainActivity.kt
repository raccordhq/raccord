package app.wordpaper

import android.app.WallpaperManager
import android.content.Intent
import android.os.Bundle
import android.widget.ImageView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import app.wordpaper.data.Prefs
import app.wordpaper.data.StyleStore
import app.wordpaper.data.WallpaperStyle
import app.wordpaper.data.WordBook
import app.wordpaper.render.WallpaperRenderer
import app.wordpaper.ui.StyleAdapter
import app.wordpaper.work.DailyWallpaperWorker
import app.wordpaper.work.WallpaperApplier
import com.google.android.material.button.MaterialButton
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import java.time.LocalDate
import java.util.concurrent.Executors
import kotlin.random.Random

class MainActivity : AppCompatActivity() {

    private val executor = Executors.newSingleThreadExecutor()
    private var renderSeq = 0

    private lateinit var preview: ImageView
    private lateinit var todayLabel: TextView
    private lateinit var adapter: StyleAdapter
    private lateinit var btnEdit: MaterialButton
    private lateinit var btnDelete: MaterialButton
    private lateinit var dailySwitch: MaterialSwitch

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        preview = findViewById(R.id.preview)
        todayLabel = findViewById(R.id.todayLabel)
        btnEdit = findViewById(R.id.styleEdit)
        btnDelete = findViewById(R.id.styleDelete)
        dailySwitch = findViewById(R.id.dailySwitch)

        val list = findViewById<RecyclerView>(R.id.styleList)
        list.layoutManager = LinearLayoutManager(this, LinearLayoutManager.HORIZONTAL, false)
        adapter = StyleAdapter { style -> onStyleSelected(style) }
        list.adapter = adapter

        findViewById<MaterialButton>(R.id.styleNew).setOnClickListener {
            startActivity(Intent(this, StyleEditorActivity::class.java))
        }
        btnEdit.setOnClickListener {
            val style = StyleStore.selected(this)
            if (!style.builtIn) {
                startActivity(
                    Intent(this, StyleEditorActivity::class.java)
                        .putExtra(StyleEditorActivity.EXTRA_STYLE_ID, style.id)
                )
            }
        }
        findViewById<MaterialButton>(R.id.styleDuplicate).setOnClickListener {
            val style = StyleStore.selected(this)
            startActivity(
                Intent(this, StyleEditorActivity::class.java)
                    .putExtra(StyleEditorActivity.EXTRA_BASE_ID, style.id)
            )
        }
        btnDelete.setOnClickListener { confirmDelete() }

        findViewById<MaterialButton>(R.id.btnApply).setOnClickListener { applyWallpaper() }
        findViewById<MaterialButton>(R.id.btnShuffle).setOnClickListener { shuffleToday() }

        val targetGroup = findViewById<MaterialButtonToggleGroup>(R.id.targetGroup)
        targetGroup.check(
            when (Prefs.target(this)) {
                "home" -> R.id.targetHome
                "lock" -> R.id.targetLock
                else -> R.id.targetBoth
            }
        )
        targetGroup.addOnButtonCheckedListener { _, checkedId, isChecked ->
            if (!isChecked) return@addOnButtonCheckedListener
            Prefs.setTarget(
                this,
                when (checkedId) {
                    R.id.targetHome -> "home"
                    R.id.targetLock -> "lock"
                    else -> "both"
                },
            )
        }

        dailySwitch.isChecked = Prefs.dailyEnabled(this)
        dailySwitch.setOnCheckedChangeListener { _, checked ->
            Prefs.setDailyEnabled(this, checked)
            Prefs.setDailyChoiceMade(this, true)
            DailyWallpaperWorker.setEnabled(this, checked)
        }
    }

    override fun onResume() {
        super.onResume()
        refresh()
        // If a day rolled over while the app was closed, catch the wallpaper up.
        val lastApplied = Prefs.lastAppliedEpochDay(this)
        if (Prefs.dailyEnabled(this) && lastApplied != 0L &&
            lastApplied != LocalDate.now().toEpochDay()
        ) {
            DailyWallpaperWorker.applyNowAsync(this)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        executor.shutdown()
    }

    private fun refresh() {
        val selected = StyleStore.selected(this)
        adapter.submit(StyleStore.all(this), selected.id)
        btnEdit.isEnabled = !selected.builtIn
        btnDelete.isEnabled = !selected.builtIn
        val word = WallpaperApplier.todaysWord(this)
        todayLabel.text = getString(R.string.today_word_label, word.word, word.pos)
        renderPreview()
    }

    private fun onStyleSelected(style: WallpaperStyle) {
        Prefs.setSelectedStyleId(this, style.id)
        refresh()
    }

    private fun renderPreview() {
        val style = StyleStore.selected(this)
        val word = WallpaperApplier.todaysWord(this)
        val size = WallpaperApplier.displaySize(this)
        val density = resources.displayMetrics.density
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

    private fun applyWallpaper() {
        val manager = WallpaperManager.getInstance(this)
        if (!manager.isSetWallpaperAllowed) {
            Toast.makeText(this, R.string.error_wallpaper, Toast.LENGTH_LONG).show()
            return
        }
        executor.execute {
            try {
                WallpaperApplier.apply(this)
                runOnUiThread {
                    Toast.makeText(this, R.string.applied_toast, Toast.LENGTH_SHORT).show()
                    // First manual set: turn on the daily refresh unless the user
                    // has already made an explicit choice. The switch reflects it.
                    if (!Prefs.dailyChoiceMade(this)) {
                        Prefs.setDailyChoiceMade(this, true)
                        Prefs.setDailyEnabled(this, true)
                        DailyWallpaperWorker.setEnabled(this, true)
                        dailySwitch.isChecked = true
                    }
                }
            } catch (t: Throwable) {
                runOnUiThread {
                    Toast.makeText(this, R.string.error_wallpaper, Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun shuffleToday() {
        val book = WordBook.get(this)
        if (book.words.isEmpty()) return
        val today = LocalDate.now().toEpochDay()
        val current = book.words.indexOf(WallpaperApplier.todaysWord(this))
        var index = Random.nextInt(book.words.size)
        if (book.words.size > 1) {
            while (index == current) index = Random.nextInt(book.words.size)
        }
        Prefs.setOverride(this, today, index)
        refresh()
    }

    private fun confirmDelete() {
        val style = StyleStore.selected(this)
        if (style.builtIn) return
        MaterialAlertDialogBuilder(this)
            .setTitle(R.string.delete_confirm_title)
            .setMessage(getString(R.string.delete_confirm_msg, style.name))
            .setPositiveButton(R.string.delete) { _, _ ->
                StyleStore.deleteCustom(this, style.id)
                Prefs.setSelectedStyleId(this, StyleStore.all(this).first().id)
                refresh()
            }
            .setNegativeButton(R.string.cancel, null)
            .show()
    }
}
