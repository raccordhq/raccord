"""PDF reader.

Extracting a *book* from a PDF means more than pulling the text out: PDFs carry
running heads, folio numbers and hard line wrapping that would otherwise be
translated as if they were prose. This module strips those artefacts and
reflows the remaining lines back into paragraphs before translation.
"""

from __future__ import annotations

import io
import re
import statistics
from collections import Counter

from openbook.errors import EmptyBookError, UnsupportedFormatError
from openbook.ingest.text import _looks_like_heading, title_from_filename
from openbook.models import BlockKind, Book, BookBuilder

_DIGITS_RE = re.compile(r"\d+")
_PAGE_NUMBER_RE = re.compile(r"^[\[\(]?\s*(?:page\s*)?[ivxlcdm\d]{1,7}\s*[\]\)]?$", re.IGNORECASE)
_HYPHEN_END_RE = re.compile(r"(\w)[-‐‑]$")
_SENTENCE_END_RE = re.compile(r"[.!?…]['\"”’»)\]]*$")


def _normalise(line: str) -> str:
    """Mask digits so ``Page 12`` and ``Page 13`` compare equal."""
    return _DIGITS_RE.sub("#", " ".join(line.split()).lower())


def _repeating_lines(pages: list[list[str]], edge: int = 2) -> set[str]:
    """Find header/footer lines that repeat across most pages.

    Args:
        pages: Per-page lists of text lines.
        edge: How many lines at each page boundary to consider.

    Returns:
        Normalised forms of the lines that should be dropped.
    """
    if len(pages) < 4:
        return set()
    counts: Counter[str] = Counter()
    for lines in pages:
        candidates = lines[:edge] + lines[-edge:]
        for line in set(_normalise(c) for c in candidates if c.strip()):
            counts[line] += 1
    threshold = max(3, int(len(pages) * 0.4))
    return {line for line, count in counts.items() if count >= threshold and len(line) < 120}


def _clean_pages(pages: list[list[str]]) -> list[str]:
    """Drop running heads and folios, returning one flat list of lines."""
    drop = _repeating_lines(pages)
    out: list[str] = []
    for lines in pages:
        kept: list[str] = []
        for position, line in enumerate(lines):
            stripped = line.strip()
            near_edge = position < 2 or position >= len(lines) - 2
            if near_edge and stripped and _normalise(line) in drop:
                continue
            if near_edge and _PAGE_NUMBER_RE.match(stripped):
                continue
            kept.append(line.rstrip())
        out.extend(kept)
        out.append("")  # page boundary behaves like a soft paragraph break
    return out


def _reflow(lines: list[str]) -> list[tuple[str, bool]]:
    """Rebuild paragraphs from hard-wrapped lines.

    Args:
        lines: Cleaned text lines in reading order.

    Returns:
        A list of ``(text, is_heading)`` pairs.
    """
    widths = [len(line.strip()) for line in lines if line.strip()]
    typical = statistics.median(widths) if widths else 60.0
    short_line = typical * 0.75

    units: list[tuple[str, bool]] = []
    buffer: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        text = ""
        for part in buffer:
            if not text:
                text = part
            elif _HYPHEN_END_RE.search(text):
                text = _HYPHEN_END_RE.sub(r"\1", text) + part.lstrip()
            else:
                text = f"{text} {part.lstrip()}"
        collapsed = " ".join(text.split())
        if collapsed:
            units.append((collapsed, False))
        buffer.clear()

    for index, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            flush()
            continue
        if _looks_like_heading(stripped) and len(stripped) < typical:
            flush()
            units.append((stripped, True))
            continue
        indented = len(raw) - len(raw.lstrip()) >= 2
        if buffer and indented:
            flush()
        buffer.append(stripped)
        ends_sentence = bool(_SENTENCE_END_RE.search(stripped))
        next_line = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if ends_sentence and len(stripped) < short_line and next_line:
            flush()
    flush()
    return units


def read_pdf(data: bytes, filename: str) -> Book:
    """Read a text-bearing PDF into a :class:`~openbook.models.Book`.

    Args:
        data: Raw ``.pdf`` bytes.
        filename: Original file name, used as a title fallback.

    Returns:
        The parsed book.

    Raises:
        UnsupportedFormatError: If the file cannot be opened as a PDF.
        EmptyBookError: If the PDF carries no extractable text, which usually
            means it is a scan and needs OCR first.
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise UnsupportedFormatError("PDF support requires the 'pypdf' package") from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:
                raise UnsupportedFormatError("PDF is password protected") from exc
        pages = [(page.extract_text() or "").split("\n") for page in reader.pages]
    except UnsupportedFormatError:
        raise
    except Exception as exc:
        raise UnsupportedFormatError(f"Could not read PDF: {exc}") from exc

    if not any(line.strip() for page in pages for line in page):
        raise EmptyBookError(
            "This PDF contains no extractable text. It is probably a scan — "
            "run OCR on it first, then upload the searchable PDF."
        )

    info = getattr(reader, "metadata", None)
    meta_title = getattr(info, "title", None) if info else None
    meta_author = getattr(info, "author", None) if info else None

    builder = BookBuilder(
        title=(meta_title or "").strip() or title_from_filename(filename),
        author=(meta_author or "").strip() or None,
        source_format="pdf",
    )
    for text, is_heading in _reflow(_clean_pages(pages)):
        if is_heading:
            builder.start_chapter(text)
        else:
            builder.add(BlockKind.PARAGRAPH, text)
    return builder.build()
