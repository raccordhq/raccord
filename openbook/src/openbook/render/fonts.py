"""Pick a font that can actually draw the translated text.

A PDF renderer that guesses a font from the language name produces boxes the
first time someone asks for Japanese. This module works the other way round: it
looks at the characters in the finished translation, works out which script they
belong to, then checks candidate fonts' real glyph coverage before choosing one.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_FONT_EXTENSIONS = (".ttf", ".otf", ".ttc", ".otc")

SEARCH_DIRS: tuple[str, ...] = (
    "/usr/share/fonts",
    "/usr/local/share/fonts",
    "~/.fonts",
    "~/.local/share/fonts",
    "/Library/Fonts",
    "/System/Library/Fonts",
    "C:/Windows/Fonts",
)
"""Directories searched for fonts, in addition to ``OPENBOOK_FONT_DIR``."""

# Unicode blocks that matter for choosing a body font. Order matters only for
# readability; lookup is by range.
_SCRIPT_RANGES: tuple[tuple[int, int, str], ...] = (
    (0x0041, 0x024F, "Latin"),
    (0x0370, 0x03FF, "Greek"),
    (0x1F00, 0x1FFF, "Greek"),
    (0x0400, 0x052F, "Cyrillic"),
    (0x0530, 0x058F, "Armenian"),
    (0x0590, 0x05FF, "Hebrew"),
    (0x0600, 0x06FF, "Arabic"),
    (0x0750, 0x077F, "Arabic"),
    (0x08A0, 0x08FF, "Arabic"),
    (0xFB50, 0xFDFF, "Arabic"),
    (0xFE70, 0xFEFF, "Arabic"),
    (0x0700, 0x074F, "Syriac"),
    (0x0780, 0x07BF, "Thaana"),
    (0x0900, 0x097F, "Devanagari"),
    (0x0980, 0x09FF, "Bengali"),
    (0x0A00, 0x0A7F, "Gurmukhi"),
    (0x0A80, 0x0AFF, "Gujarati"),
    (0x0B00, 0x0B7F, "Oriya"),
    (0x0B80, 0x0BFF, "Tamil"),
    (0x0C00, 0x0C7F, "Telugu"),
    (0x0C80, 0x0CFF, "Kannada"),
    (0x0D00, 0x0D7F, "Malayalam"),
    (0x0D80, 0x0DFF, "Sinhala"),
    (0x0E00, 0x0E7F, "Thai"),
    (0x0E80, 0x0EFF, "Lao"),
    (0x0F00, 0x0FFF, "Tibetan"),
    (0x1000, 0x109F, "Myanmar"),
    (0x10A0, 0x10FF, "Georgian"),
    (0x1200, 0x137F, "Ethiopic"),
    (0x1780, 0x17FF, "Khmer"),
    (0x3040, 0x309F, "Japanese"),
    (0x30A0, 0x30FF, "Japanese"),
    (0x31F0, 0x31FF, "Japanese"),
    (0xAC00, 0xD7AF, "Hangul"),
    (0x1100, 0x11FF, "Hangul"),
    (0x3130, 0x318F, "Hangul"),
    (0x3400, 0x4DBF, "Han"),
    (0x4E00, 0x9FFF, "Han"),
    (0xF900, 0xFAFF, "Han"),
)

# Preferred families per script. Matched loosely against the file name; used
# only to break ties between fonts that all cover the text.
_PREFERENCES: dict[str, tuple[str, ...]] = {
    "Latin": ("notoserif", "dejavuserif", "liberationserif", "freeserif", "charter", "dejavusans"),
    "Greek": ("notoserif", "dejavuserif", "freeserif", "liberationserif", "dejavusans"),
    "Cyrillic": ("notoserif", "dejavuserif", "freeserif", "liberationserif", "dejavusans"),
    "Arabic": ("notonaskharabic", "notosansarabic", "amiri", "scheherazade", "freeserif"),
    "Hebrew": ("notoserifhebrew", "notosanshebrew", "davidlibre", "freeserif", "dejavusans"),
    "Devanagari": ("notoserifdevanagari", "notosansdevanagari", "lohitdevanagari", "samyak"),
    "Bengali": ("notoserifbengali", "notosansbengali", "lohitbengali", "mukti"),
    "Gurmukhi": ("notosansgurmukhi", "lohitgurmukhi"),
    "Gujarati": ("notosansgujarati", "lohitgujarati"),
    "Oriya": ("notosansoriya", "lohitoriya"),
    "Tamil": ("notoseriftamil", "notosanstamil", "lohittamil"),
    "Telugu": ("notoseriftelugu", "notosanstelugu", "lohittelugu"),
    "Kannada": ("notoserifkannada", "notosanskannada", "lohitkannada"),
    "Malayalam": ("notoserifmalayalam", "notosansmalayalam", "lohitmalayalam"),
    "Sinhala": ("notosanssinhala", "lklug"),
    "Thai": ("notoserifthai", "notosansthai", "loma", "garuda", "tlwgtypo", "norasi"),
    "Lao": ("notosanslao", "phetsarath"),
    "Khmer": ("notosanskhmer", "khmeros"),
    "Myanmar": ("notosansmyanmar", "padauk"),
    "Georgian": ("notoserifgeorgian", "notosansgeorgian", "dejavusans"),
    "Armenian": ("notoserifarmenian", "notosansarmenian", "dejavusans"),
    "Ethiopic": ("notosansethiopic", "abyssinica"),
    "Tibetan": ("notoseriftibetan", "notosanstibetan"),
    "Han": ("notoserifcjk", "notosanscjk", "wqyzenhei", "wqymicrohei", "uming", "ipam", "unifont"),
    "Japanese": (
        "notoserifcjkjp",
        "notosanscjkjp",
        "ipag",
        "ipam",
        "japanesegothic",
        "wqyzenhei",
        "unifontjp",
        "unifont",
    ),
    "Hangul": ("notoserifcjkkr", "notosanscjkkr", "nanum", "undotum", "wqyzenhei", "unifont"),
}

_LAST_RESORT = ("unifont", "dejavusans", "freeserif", "liberationsans")
_RTL_SCRIPTS = frozenset({"Arabic", "Hebrew", "Syriac", "Thaana"})
_CJK_SCRIPTS = frozenset({"Han", "Japanese", "Hangul"})

_BOLD_HINTS = ("bold", "-b.", "bd")
_ITALIC_HINTS = ("italic", "oblique")


@dataclass(frozen=True, slots=True)
class FontFile:
    """One font file on disk.

    Attributes:
        path: Absolute path to the font.
        index: Face index inside a TrueType collection; 0 for plain fonts.
        key: Normalised family key used for matching.
        bold: Whether the face is a bold weight.
        italic: Whether the face is italic or oblique.
    """

    path: Path
    index: int
    key: str
    bold: bool
    italic: bool


@dataclass(frozen=True, slots=True)
class FontChoice:
    """The font set chosen for a document.

    Attributes:
        family: Name the faces are registered under in ReportLab.
        regular: The regular face.
        bold: Bold face, or the regular face when none exists.
        italic: Italic face, or the regular face when none exists.
        bold_italic: Bold-italic face, falling back like the others.
        script: Dominant script detected in the text.
        coverage: Fraction of sampled characters the regular face can draw.
        rtl: Whether the script is written right to left.
        cjk_wrap: Whether lines should break between characters rather than
            at spaces.
        missing: Sample of characters the font cannot draw.
    """

    family: str
    regular: FontFile
    bold: FontFile
    italic: FontFile
    bold_italic: FontFile
    script: str
    coverage: float
    rtl: bool
    cjk_wrap: bool
    missing: tuple[str, ...] = ()


def detect_script(text: str) -> str:
    """Identify the dominant writing system of ``text``.

    Args:
        text: Any text; usually a sample of the translated book.

    Returns:
        A script name such as ``Latin``, ``Han`` or ``Arabic``. Defaults to
        ``Latin`` when the text carries no strongly-scripted characters.
    """
    counts: Counter[str] = Counter()
    for char in text:
        if char.isspace() or not char.isprintable():
            continue
        code = ord(char)
        if code < 0x0041:  # digits and punctuation carry no script signal
            continue
        for start, end, script in _SCRIPT_RANGES:
            if start <= code <= end:
                counts[script] += 1
                break
    if not counts:
        return "Latin"
    # Latin punctuation and loanwords appear inside every script, so a non-Latin
    # script wins as soon as it is meaningfully present.
    non_latin = [(name, n) for name, n in counts.items() if name != "Latin"]
    if non_latin:
        best, best_count = max(non_latin, key=lambda item: item[1])
        if best_count >= max(3, 0.15 * sum(counts.values())):
            return best
    return counts.most_common(1)[0][0]


def is_rtl_script(script: str) -> bool:
    """Whether ``script`` is written right to left.

    Args:
        script: A script name from :func:`detect_script`.

    Returns:
        ``True`` for Arabic, Hebrew, Syriac and Thaana.
    """
    return script in _RTL_SCRIPTS


def sample_characters(texts: list[str], limit: int = 3000) -> str:
    """Collect the distinct characters a font will have to draw.

    Args:
        texts: Strings from the document.
        limit: Maximum number of distinct characters to keep.

    Returns:
        A string of unique characters, ASCII first.
    """
    seen: dict[str, None] = {}
    for text in texts:
        for char in text:
            if char.isspace():
                continue
            if char not in seen:
                seen[char] = None
                if len(seen) >= limit:
                    return "".join(seen)
    return "".join(seen)


def _normalise_key(name: str) -> str:
    """Reduce a file name to a comparable family key."""
    stem = name.lower()
    for suffix in _FONT_EXTENSIONS:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    for token in ("regular", "book", "roman", "bold", "italic", "oblique", "medium", "light"):
        stem = stem.replace(token, "")
    return "".join(ch for ch in stem if ch.isalnum())


def font_directories(extra: str | None = None) -> list[Path]:
    """Return the directories to search for fonts, most specific first.

    Args:
        extra: An additional directory, typically from ``--font-dir``.

    Returns:
        Existing directories, in search order.
    """
    candidates: list[str] = []
    if extra:
        candidates.append(extra)
    env = os.environ.get("OPENBOOK_FONT_DIR")
    if env:
        candidates.extend(env.split(os.pathsep))
    candidates.extend(SEARCH_DIRS)
    out: list[Path] = []
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.is_dir() and path not in out:
            out.append(path)
    return out


def discover_fonts(extra_dir: str | None = None) -> list[FontFile]:
    """Enumerate every usable font face on the system.

    Args:
        extra_dir: An additional directory to search first.

    Returns:
        One :class:`FontFile` per face, collections expanded.
    """
    found: list[FontFile] = []
    seen: set[tuple[str, int]] = set()
    for directory in font_directories(extra_dir):
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in _FONT_EXTENSIONS:
                continue
            lowered = path.name.lower()
            key = _normalise_key(path.name)
            bold = any(hint in lowered for hint in _BOLD_HINTS)
            italic = any(hint in lowered for hint in _ITALIC_HINTS)
            try:
                mtime = path.stat().st_mtime
            except OSError:  # pragma: no cover - font vanished mid-scan
                continue
            for index in _face_indices(path):
                identity = (str(path), index)
                if identity in seen:
                    continue
                seen.add(identity)
                if not _has_truetype_outlines(str(path), index, mtime):
                    continue
                found.append(FontFile(path=path, index=index, key=key, bold=bold, italic=italic))
    return found


def _face_indices(path: Path) -> list[int]:
    """Return the face indices inside a font file."""
    if path.suffix.lower() not in (".ttc", ".otc"):
        return [0]
    try:
        from fontTools.ttLib import TTCollection

        with TTCollection(str(path), lazy=True) as collection:
            return list(range(min(len(collection.fonts), 4)))
    except Exception:  # pragma: no cover - malformed collection
        return [0]


@lru_cache(maxsize=512)
def _has_truetype_outlines(path: str, index: int, mtime: float) -> bool:
    """Whether a face uses quadratic (``glyf``) outlines.

    ReportLab can only embed TrueType outlines; an OpenType font with
    PostScript/CFF outlines raises at registration time. Faces are screened here
    so the resolver never proposes a font the PDF writer will reject.

    ``mtime`` participates in the cache key so an updated font is re-read.
    """
    del mtime
    try:
        from fontTools.ttLib import TTFont

        with TTFont(path, fontNumber=index, lazy=True) as font:
            return "glyf" in font
    except Exception:  # pragma: no cover - unreadable or exotic font
        return False


@lru_cache(maxsize=512)
def _character_map(path: str, index: int, mtime: float) -> frozenset[int]:
    """Return the code points a font face can draw.

    ``mtime`` participates in the cache key so an updated font is re-read.
    """
    del mtime
    try:
        from fontTools.ttLib import TTFont

        with TTFont(path, fontNumber=index, lazy=True) as font:
            table = font.getBestCmap()
            return frozenset(table.keys())
    except Exception:  # pragma: no cover - unreadable or exotic font
        return frozenset()


def coverage_of(font: FontFile, characters: str) -> float:
    """Fraction of ``characters`` the face can render.

    Args:
        font: The face to test.
        characters: Distinct characters from the document.

    Returns:
        A value between 0.0 and 1.0; 1.0 when ``characters`` is empty.
    """
    if not characters:
        return 1.0
    try:
        mtime = font.path.stat().st_mtime
    except OSError:  # pragma: no cover - font vanished mid-run
        return 0.0
    table = _character_map(str(font.path), font.index, mtime)
    if not table:
        return 0.0
    hits = sum(1 for char in characters if ord(char) in table)
    return hits / len(characters)


def _preference_rank(key: str, script: str) -> int:
    """Rank a family against the preference list for ``script`` (lower is better)."""
    preferences = _PREFERENCES.get(script, ()) + _LAST_RESORT
    for rank, wanted in enumerate(preferences):
        if wanted in key:
            return rank
    return len(preferences) + 1


def _pick_variant(
    candidates: list[FontFile], regular: FontFile, *, bold: bool, italic: bool
) -> FontFile:
    """Find the bold/italic sibling of ``regular``, or reuse it."""
    for font in candidates:
        if font.key == regular.key and font.bold is bold and font.italic is italic:
            return font
    return regular


def resolve_font(characters: str, *, extra_dir: str | None = None) -> FontChoice:
    """Choose the best available font for a document.

    Fonts are ranked by how much of the document they can actually draw, with
    the per-script preference list used only to break ties. This is what lets
    OpenBook typeset a language it has never seen before, as long as *some*
    installed font covers it.

    Args:
        characters: Distinct characters from the translated text, as produced by
            :func:`sample_characters`.
        extra_dir: Additional font directory to search first.

    Returns:
        The chosen :class:`FontChoice`.

    Raises:
        openbook.errors.RenderError: If no usable font could be found at all.
    """
    from openbook.errors import RenderError

    script = detect_script(characters)
    fonts = discover_fonts(extra_dir)
    if not fonts:
        raise RenderError(
            "No fonts were found on this system. Install a font package "
            "(for example fonts-dejavu) or set OPENBOOK_FONT_DIR."
        )

    scored: list[tuple[float, int, FontFile]] = []
    for font in fonts:
        if font.bold or font.italic:
            continue  # regular faces only compete for the body font
        score = coverage_of(font, characters)
        if score <= 0.0:
            continue
        scored.append((score, _preference_rank(font.key, script), font))
    if not scored:
        # Every regular face failed; fall back to anything with a character map.
        for font in fonts:
            score = coverage_of(font, characters)
            if score > 0.0:
                scored.append((score, _preference_rank(font.key, script), font))
    if not scored:
        raise RenderError("No installed font can render this translation.")

    # Highest coverage first; among fonts within 2% of the best, prefer the
    # nicest family for the script.
    best_score = max(item[0] for item in scored)
    shortlist = [item for item in scored if item[0] >= best_score - 0.02]
    shortlist.sort(key=lambda item: (item[1], -item[0]))
    score, _, regular = shortlist[0]

    missing = tuple(sorted({c for c in characters if not _can_draw(regular, c)}))[:24]
    return FontChoice(
        family=f"OpenBook-{regular.key or 'body'}",
        regular=regular,
        bold=_pick_variant(fonts, regular, bold=True, italic=False),
        italic=_pick_variant(fonts, regular, bold=False, italic=True),
        bold_italic=_pick_variant(fonts, regular, bold=True, italic=True),
        script=script,
        coverage=score,
        rtl=is_rtl_script(script),
        cjk_wrap=script in _CJK_SCRIPTS,
        missing=missing,
    )


def _can_draw(font: FontFile, char: str) -> bool:
    """Whether one character is present in a face's character map."""
    try:
        mtime = font.path.stat().st_mtime
    except OSError:  # pragma: no cover
        return False
    return ord(char) in _character_map(str(font.path), font.index, mtime)


def register(choice: FontChoice) -> str:
    """Register a :class:`FontChoice` with ReportLab.

    Args:
        choice: The font set to register.

    Returns:
        The family name to use in paragraph styles.

    Raises:
        openbook.errors.RenderError: If ReportLab rejected the font files.
    """
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont as RLFont

    from openbook.errors import RenderError

    faces = {
        choice.family: choice.regular,
        f"{choice.family}-Bold": choice.bold,
        f"{choice.family}-Italic": choice.italic,
        f"{choice.family}-BoldItalic": choice.bold_italic,
    }
    try:
        for name, font in faces.items():
            if name in pdfmetrics.getRegisteredFontNames():
                continue
            pdfmetrics.registerFont(RLFont(name, str(font.path), subfontIndex=font.index))
        pdfmetrics.registerFontFamily(
            choice.family,
            normal=choice.family,
            bold=f"{choice.family}-Bold",
            italic=f"{choice.family}-Italic",
            boldItalic=f"{choice.family}-BoldItalic",
        )
    except Exception as exc:
        raise RenderError(f"Could not load font {choice.regular.path.name}: {exc}") from exc
    return choice.family
