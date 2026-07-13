package app.wordpaper.ui

import android.graphics.Color
import android.graphics.drawable.GradientDrawable
import android.view.Gravity
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView
import app.wordpaper.R
import app.wordpaper.data.WallpaperStyle
import app.wordpaper.render.WallpaperRenderer
import com.google.android.material.card.MaterialCardView

/** Horizontal chips showing a tiny mock of each style; tap to select. */
class StyleAdapter(private val onClick: (WallpaperStyle) -> Unit) :
    RecyclerView.Adapter<StyleAdapter.Holder>() {

    private var items: List<WallpaperStyle> = emptyList()
    private var selectedId: String = ""
    private var lockedIds: Set<String> = emptySet()

    fun submit(styles: List<WallpaperStyle>, selected: String, locked: Set<String>) {
        items = styles
        selectedId = selected
        lockedIds = locked
        notifyDataSetChanged()
    }

    class Holder(view: View) : RecyclerView.ViewHolder(view) {
        val card: MaterialCardView = view as MaterialCardView
        val swatch: FrameLayout = view.findViewById(R.id.swatch)
        val box: View = view.findViewById(R.id.swatchBox)
        val name: TextView = view.findViewById(R.id.styleName)
        val lockBadge: TextView = view.findViewById(R.id.lockBadge)
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): Holder {
        val view = LayoutInflater.from(parent.context).inflate(R.layout.item_style, parent, false)
        return Holder(view)
    }

    override fun getItemCount(): Int = items.size

    override fun onBindViewHolder(holder: Holder, position: Int) {
        val style = items[position]
        val density = holder.itemView.resources.displayMetrics.density

        val background = GradientDrawable(
            GradientDrawable.Orientation.TOP_BOTTOM,
            intArrayOf(
                WallpaperRenderer.parseColor(style.bgTop),
                WallpaperRenderer.parseColor(style.bgBottom),
            ),
        )
        background.cornerRadius = 10f * density
        holder.swatch.background = background

        val boxDrawable = GradientDrawable()
        boxDrawable.cornerRadius = (style.cornerRadius / 3f) * density
        when (style.boxMode) {
            WallpaperStyle.BOX_OUTLINE -> {
                boxDrawable.setColor(
                    WallpaperRenderer.applyOpacity(
                        WallpaperRenderer.parseColor(style.boxColor), style.boxOpacity,
                    )
                )
                boxDrawable.setStroke(
                    (1.5f * density).toInt(),
                    WallpaperRenderer.parseColor(style.accentColor),
                )
            }
            WallpaperStyle.BOX_NONE -> boxDrawable.setColor(Color.TRANSPARENT)
            else -> boxDrawable.setColor(
                WallpaperRenderer.applyOpacity(
                    WallpaperRenderer.parseColor(style.boxColor), style.boxOpacity,
                )
            )
        }
        holder.box.background = boxDrawable

        val lp = holder.box.layoutParams as FrameLayout.LayoutParams
        lp.gravity = Gravity.CENTER_HORIZONTAL or when (style.position) {
            WallpaperStyle.POS_TOP -> Gravity.TOP
            WallpaperStyle.POS_BOTTOM -> Gravity.BOTTOM
            else -> Gravity.CENTER_VERTICAL
        }
        val marginPx = (8f * density).toInt()
        lp.setMargins(0, marginPx, 0, marginPx)
        holder.box.layoutParams = lp

        holder.name.text = style.name
        holder.lockBadge.visibility = if (style.id in lockedIds) View.VISIBLE else View.GONE
        val selected = style.id == selectedId
        holder.card.strokeWidth = if (selected) (2.5f * density).toInt() else 0
        holder.card.strokeColor = WallpaperRenderer.parseColor(style.accentColor)
        holder.itemView.setOnClickListener { onClick(style) }
    }
}
