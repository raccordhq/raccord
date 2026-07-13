package app.wordpaper.monetize

import android.app.Activity
import android.content.Context
import android.widget.Toast
import app.wordpaper.BuildConfig
import app.wordpaper.R
import app.wordpaper.data.Prefs
import app.wordpaper.data.WallpaperStyle

/**
 * Reward-ad gate for premium styles. Replace [StubRewardedAdGate] with an
 * AdMob rewarded-ad implementation before store submission.
 */
interface RewardedAdGate {
    fun show(activity: Activity, onReward: () -> Unit)
}

/**
 * One-time purchase gate for the style editor. Replace [StubPurchaseGate]
 * with a Play Billing implementation before store submission.
 */
interface PurchaseGate {
    fun purchaseEditor(activity: Activity, onPurchased: () -> Unit)
}

/** Placeholder: grants the reward immediately and says so. */
class StubRewardedAdGate : RewardedAdGate {
    override fun show(activity: Activity, onReward: () -> Unit) {
        Toast.makeText(activity, R.string.ad_stub_toast, Toast.LENGTH_SHORT).show()
        onReward()
    }
}

/** Placeholder: completes the purchase immediately and says so. */
class StubPurchaseGate : PurchaseGate {
    override fun purchaseEditor(activity: Activity, onPurchased: () -> Unit) {
        Toast.makeText(activity, R.string.purchase_stub_toast, Toast.LENGTH_SHORT).show()
        onPurchased()
    }
}

/**
 * Entitlement logic. In the `foss` flavor everything is unlocked; in the
 * `store` flavor premium styles need a rewarded ad and the editor needs a
 * one-time purchase.
 */
object Monetize {

    val rewardedGate: RewardedAdGate = StubRewardedAdGate()
    val purchaseGate: PurchaseGate = StubPurchaseGate()

    fun monetized(): Boolean = BuildConfig.MONETIZED

    fun styleLocked(context: Context, style: WallpaperStyle): Boolean =
        monetized() &&
            style.builtIn &&
            style.tier == WallpaperStyle.TIER_REWARD &&
            style.id !in Prefs.unlockedStyles(context)

    fun editorLocked(context: Context): Boolean =
        monetized() && !Prefs.editorUnlocked(context)
}
