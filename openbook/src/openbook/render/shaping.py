"""Right-to-left shaping and PDF text escaping.

ReportLab draws glyphs strictly left to right and does not implement the
Unicode bidirectional algorithm, so Arabic and Hebrew have to be reordered into
visual order before they are handed over, and Arabic letters have to be replaced
by their contextual forms.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

_ARABIC_RANGES = ((0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF))


@lru_cache(maxsize=1)
def _bidi_display() -> Any:
    """Import ``python-bidi``'s display function across its API versions."""
    try:
        from bidi import get_display

        return get_display
    except (ImportError, AttributeError):
        pass
    try:
        from bidi.algorithm import get_display

        return get_display
    except ImportError:  # pragma: no cover - dependency is declared
        return None


@lru_cache(maxsize=1)
def _reshaper() -> Any:
    """Build an Arabic reshaper that keeps vowel marks.

    ``arabic-reshaper`` strips harakat by default, which silently removes
    tanwīn, shadda and every short vowel from the translation — fine for a
    screenshot, wrong for a book. Both settings are turned off so the text the
    model produced is the text that reaches the page.
    """
    try:
        from arabic_reshaper import ArabicReshaper

        return ArabicReshaper(configuration={"delete_harakat": False, "delete_tatweel": False})
    except ImportError:  # pragma: no cover - dependency is declared
        return None


def has_arabic(text: str) -> bool:
    """Whether ``text`` contains Arabic-script letters.

    Args:
        text: Any text.

    Returns:
        ``True`` when at least one character falls in an Arabic block.
    """
    return any(any(lo <= ord(c) <= hi for lo, hi in _ARABIC_RANGES) for c in text)


def shape(text: str, *, rtl: bool) -> str:
    """Prepare text for a renderer with no bidi support.

    Args:
        text: Logical-order text.
        rtl: Whether the document's script runs right to left.

    Returns:
        Visual-order text for RTL scripts, with Arabic letters joined into their
        contextual forms. Left-to-right text is returned unchanged.
    """
    if not rtl or not text:
        return text
    prepared = text
    if has_arabic(text):
        reshaper = _reshaper()
        if reshaper is not None:
            try:
                prepared = reshaper.reshape(prepared)
            except Exception:  # pragma: no cover - malformed input
                prepared = text
    display = _bidi_display()
    if display is None:  # pragma: no cover - dependency is declared
        return prepared
    try:
        return str(display(prepared))
    except Exception:  # pragma: no cover - malformed input
        return prepared


def escape(text: str) -> str:
    """Escape text for ReportLab's inline markup.

    Args:
        text: Text already in the order it should be drawn.

    Returns:
        Text safe to place inside a ``Paragraph``.
    """
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def prepare(text: str, *, rtl: bool) -> str:
    """Shape and escape a run of text in one step.

    Args:
        text: Logical-order text.
        rtl: Whether the document's script runs right to left.

    Returns:
        Markup-safe, correctly ordered text.
    """
    return escape(shape(text, rtl=rtl))


def prepare_lines(text: str, *, rtl: bool) -> str:
    """Prepare multi-line text, keeping its line breaks.

    Args:
        text: Logical-order text whose newlines are significant.
        rtl: Whether the document's script runs right to left.

    Returns:
        Markup with ``<br/>`` in place of each newline.
    """
    return "<br/>".join(prepare(line, rtl=rtl) if line.strip() else "" for line in text.split("\n"))
