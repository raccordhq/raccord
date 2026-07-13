# WordPaper

**A new word and its definition as your Android wallpaper, every day.**

WordPaper renders a word-of-the-day card straight onto your home and/or lock
screen wallpaper. Pick one of the starter looks or design your own definition
box — colors, card/outline/frameless, corner radius, opacity, position,
typography — with a live preview that is pixel-identical to what gets set.

- **341 curated words** with part of speech, pronunciation, a crisp definition,
  and an example sentence. Bundled offline — the app needs **no internet
  permission** and collects nothing.
- **Daily rotation at midnight** via WorkManager (survives reboots). Opening
  the app also catches the wallpaper up if a day rolled over.
- **Deterministic schedule**: the same date shows the same word for everyone
  (a coprime-multiplier walk over the list, so consecutive days feel shuffled
  and nothing repeats for ~11 months). Not feeling today's word? *Shuffle* it.
- **5 free starter styles**: Ink & Paper (serif on cream), Midnight Glass
  (frosted card on a deep gradient), Terminal (green mono outline), Sunrise
  (warm gradient card), Blueprint (mono on drafting blue) — plus premium
  *scene* styles (Sakura's blossom branch, Starlight's star field) drawn
  procedurally behind the word card.
- **Style editor**: duplicate a starter or start fresh; every style is yours to
  tweak and save. Styles are plain JSON in app preferences.
- Home screen, lock screen, or both.

## Install on your phone

Android 8.0+ (API 26). iOS is not supported — iOS does not let apps change
the wallpaper.

1. On your phone, open the latest release and download the `WordPaper-*.apk`
   asset.
2. Open the downloaded file. Allow your browser/file manager to install
   unknown apps when prompted (Play Protect may warn about an unknown
   developer — choose *Install anyway*).
3. Open WordPaper, pick a style, tap **Set as wallpaper**. The daily refresh
   arms itself after the first set (and can be toggled anytime).

> Tip: [Obtainium](https://github.com/ImranR98/Obtainium) can auto-update the
> app from this repository's releases.

## Monetization scaffolding

The app builds in two flavors:

- **`foss`** — everything unlocked. This is the APK attached to releases.
- **`store`** — the Play-Store-shaped build: 5 free styles, premium *scene*
  styles (Sakura, Starlight) unlock via rewarded ad, and the style editor is
  a one-time US $1.99 purchase. Ad and billing calls are placeholder stubs
  behind small interfaces (`monetize/Monetize.kt`) — wire AdMob rewarded ads
  and Play Billing there (plus your AdMob app ID in the manifest) before any
  store submission.

## Build from source

```sh
./gradlew assembleFossRelease      # everything-free build (needs JDK 17+, Android SDK 34)
./gradlew assembleStoreRelease     # monetized build with stub ad/purchase gates
./gradlew testFossReleaseUnitTest  # JVM unit tests, no device needed
```

The release build is signed with the debug keystore for easy sideloading —
builds from different machines will have different signatures, so uninstall
first when switching sources (or set up your own keystore before any store
distribution).

## How it works

| Piece | Where | What it does |
|---|---|---|
| `data/Word.kt` | `WordBook`, `WordSchedule` | Loads `assets/words.json`; maps epoch-day → word index deterministically |
| `data/Styles.kt` | `WallpaperStyle`, `StyleCodec`, `StyleStore` | Style model, JSON round-trip, built-ins + saved customs |
| `render/WallpaperRenderer.kt` | | Draws background gradient + definition box + text onto a bitmap; same code for preview and wallpaper |
| `work/` | `WallpaperApplier`, `DailyWallpaperWorker` | Sets the bitmap via `WallpaperManager`; 24 h periodic work scheduled just past midnight |
| `MainActivity` | | Preview, style picker, target (home/lock/both), daily toggle, shuffle |
| `StyleEditorActivity` | | Live-preview editor with palette dialog + hex fields |

Word data lives in [`app/src/main/assets/words.json`](app/src/main/assets/words.json)
(`w`/`p`/`ph`/`d`/`e` = word / part of speech / phonetic / definition /
example). PRs adding good words are welcome — a unit test guards format,
duplicates, and schedule coverage.

## License

[MIT](LICENSE)
