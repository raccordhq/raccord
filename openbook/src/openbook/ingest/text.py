"""Plain-text and Markdown readers."""

from __future__ import annotations

import re
from pathlib import PurePosixPath

from openbook.models import Block, BlockKind, Book, BookBuilder

_CHAPTER_WORDS = (
    "chapter|part|book|section|volume|prologue|epilogue|preface|introduction|"
    "foreword|afterword|appendix|interlude|chapitre|partie|kapitel|teil|"
    "cap[íi]tulo|capitolo|глава|часть|第[一二三四五六七八九十百千0-9]+[章節部]"
)
_CHAPTER_RE = re.compile(
    rf"^\s*(?:{_CHAPTER_WORDS})\b[\s.:–—-]*"
    r"(?:[0-9]+|[IVXLCDMivxlcdm]+|[A-Za-z][A-Za-z\- ]{0,40})?\s*[.:]?\s*$",
    re.IGNORECASE,
)
_SEPARATOR_RE = re.compile(r"^[\s*#\-—–~•·_=+]{3,}$")
_HYPHEN_BREAK_RE = re.compile(r"(\w)[-‐]\n(\w)")
_SETEXT_RE = re.compile(r"^(=+|-+)\s*$")
_ATX_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_LIST_RE = re.compile(r"^\s{0,3}(?:[-*+•]|\d{1,3}[.)])\s+(.*)$")
_FENCE_RE = re.compile(r"^\s{0,3}(`{3,}|~{3,})(.*)$")


def decode_text(data: bytes) -> str:
    """Decode raw bytes into text, guessing the encoding when necessary.

    UTF-8 is tried first (with and without BOM); otherwise ``chardet`` picks the
    encoding, and Latin-1 is the final fallback so decoding never fails.

    Args:
        data: Raw file bytes.

    Returns:
        The decoded text with normalised line endings.
    """
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(encoding).replace("\r\n", "\n").replace("\r", "\n")
        except UnicodeDecodeError:
            continue
    try:
        import chardet

        guess = chardet.detect(data[:200_000])
        encoding = guess.get("encoding") or "latin-1"
    except Exception:  # pragma: no cover - chardet is a hard dependency
        encoding = "latin-1"
    text = data.decode(encoding, errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def title_from_filename(filename: str) -> str:
    """Derive a human-readable title from a file name.

    Args:
        filename: Original upload name, possibly with directories.

    Returns:
        The stem with separators turned into spaces, title-cased when the stem
        carried no capitals of its own.
    """
    stem = PurePosixPath(filename.replace("\\", "/")).stem
    cleaned = " ".join(stem.replace("_", " ").replace("-", " ").split())
    if not cleaned:
        return "Untitled"
    if cleaned.islower():
        return cleaned.title()
    return cleaned


def _looks_like_heading(line: str) -> bool:
    """Whether a standalone line reads as a chapter heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 90:
        return False
    if _CHAPTER_RE.match(stripped):
        return True
    letters = [c for c in stripped if c.isalpha()]
    if len(stripped) <= 60 and letters and all(c.isupper() for c in letters):
        return True
    return bool(re.fullmatch(r"[IVXLCDM]{1,7}\.?", stripped))


def _join_lines(lines: list[str]) -> str:
    """Join hard-wrapped lines into one paragraph, undoing hyphenation."""
    joined = "\n".join(line.strip() for line in lines)
    joined = _HYPHEN_BREAK_RE.sub(r"\1\2", joined)
    return " ".join(joined.split())


def read_text(data: bytes, filename: str) -> Book:
    """Read a plain-text book.

    Paragraphs are recovered from blank-line separation, or from single lines
    when the source uses no blank lines at all. Chapter headings, scene breaks
    and hard-wrap hyphenation are all detected.

    Args:
        data: Raw file bytes.
        filename: Original file name, used as a title fallback.

    Returns:
        The parsed book.
    """
    text = decode_text(data)
    lines = text.split("\n")
    blank = sum(1 for line in lines if not line.strip())
    sparse = len(lines) > 20 and blank / max(len(lines), 1) < 0.02

    builder = BookBuilder(title=title_from_filename(filename), source_format="text")
    units: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if not line.strip() or (sparse and current):
            if line.strip():
                current.append(line)
            if current:
                units.append(current)
                current = []
            if line.strip() and sparse:
                continue
        else:
            current.append(line)
    if current:
        units.append(current)

    for unit in units:
        if len(unit) == 1 and _SEPARATOR_RE.match(unit[0].strip()):
            builder.add(BlockKind.SEPARATOR, "")
            continue
        if len(unit) <= 2 and _looks_like_heading(unit[0]):
            builder.start_chapter(" ".join(" ".join(unit).split()))
            continue
        builder.add(BlockKind.PARAGRAPH, _join_lines(unit))
    return builder.build()


def read_markdown(data: bytes, filename: str) -> Book:
    """Read a Markdown document.

    Args:
        data: Raw file bytes.
        filename: Original file name, used as a title fallback.

    Returns:
        The parsed book. Level-1 headings start chapters; fenced code is kept
        verbatim and never translated.
    """
    text = decode_text(data)
    lines = text.split("\n")
    builder = BookBuilder(title=title_from_filename(filename), source_format="markdown")

    doc_title: str | None = None
    buffer: list[str] = []
    buffer_kind = BlockKind.PARAGRAPH
    index = 0
    top_level = 1 if sum(1 for line in lines if line.startswith("# ")) > 1 else 2

    def flush() -> None:
        nonlocal buffer, buffer_kind
        if buffer:
            if buffer_kind is BlockKind.CODE:
                builder.add(BlockKind.CODE, "\n".join(buffer))
            else:
                builder.add(buffer_kind, _join_lines(buffer))
        buffer = []
        buffer_kind = BlockKind.PARAGRAPH

    while index < len(lines):
        line = lines[index]
        fence = _FENCE_RE.match(line)
        if fence:
            flush()
            marker = fence.group(1)
            index += 1
            code: list[str] = []
            while index < len(lines) and not lines[index].strip().startswith(marker[0] * 3):
                code.append(lines[index])
                index += 1
            index += 1
            builder.add(BlockKind.CODE, "\n".join(code))
            continue
        if not line.strip():
            flush()
            index += 1
            continue
        atx = _ATX_RE.match(line)
        if atx:
            flush()
            level = len(atx.group(1))
            heading = atx.group(2).strip()
            if doc_title is None and level == 1:
                doc_title = heading
            if level <= top_level:
                builder.start_chapter(heading)
            else:
                builder.add(BlockKind.HEADING, heading, level=level)
            index += 1
            continue
        if (
            index + 1 < len(lines)
            and _SETEXT_RE.match(lines[index + 1])
            and line.strip()
            and not _LIST_RE.match(line)
        ):
            flush()
            heading = line.strip()
            level = 1 if lines[index + 1].startswith("=") else 2
            if doc_title is None and level == 1:
                doc_title = heading
            if level <= top_level:
                builder.start_chapter(heading)
            else:
                builder.add(BlockKind.HEADING, heading, level=level)
            index += 2
            continue
        if _SEPARATOR_RE.match(line.strip()):
            flush()
            builder.add(BlockKind.SEPARATOR, "")
            index += 1
            continue
        if line.lstrip().startswith(">"):
            flush()
            quote: list[str] = []
            while index < len(lines) and lines[index].lstrip().startswith(">"):
                quote.append(lines[index].lstrip()[1:].strip())
                index += 1
            builder.add(BlockKind.QUOTE, _join_lines(quote))
            continue
        item = _LIST_RE.match(line)
        if item:
            flush()
            builder.add(BlockKind.LIST_ITEM, item.group(1).strip())
            index += 1
            continue
        buffer.append(line)
        index += 1
    flush()

    book = builder.build()
    if doc_title:
        book = Book(
            title=doc_title,
            author=book.author,
            language=book.language,
            chapters=book.chapters,
            source_format=book.source_format,
        )
    return book


def blocks_preview(blocks: tuple[Block, ...], limit: int = 3) -> str:
    """Return a short human-readable preview of the first few blocks.

    Args:
        blocks: Blocks to preview.
        limit: How many blocks to include.

    Returns:
        A newline-joined excerpt, truncated per block.
    """
    parts = []
    for block in blocks[:limit]:
        snippet = block.text[:180]
        if len(block.text) > 180:
            snippet += "…"
        parts.append(snippet)
    return "\n".join(p for p in parts if p)
