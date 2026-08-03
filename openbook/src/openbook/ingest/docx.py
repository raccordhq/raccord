"""Microsoft Word (.docx) reader."""

from __future__ import annotations

import io
import re
import zipfile

from openbook.errors import UnsupportedFormatError
from openbook.ingest.text import title_from_filename
from openbook.models import BlockKind, Book, BookBuilder

_HEADING_STYLE_RE = re.compile(r"^heading\s*(\d)", re.IGNORECASE)


def read_docx(data: bytes, filename: str) -> Book:
    """Read a ``.docx`` file into a :class:`~openbook.models.Book`.

    Word paragraph styles carry the structure: ``Heading 1`` starts a chapter,
    deeper headings become headings, and ``Quote``/``List``/``Code`` styles map
    onto the matching block kinds.

    Args:
        data: Raw ``.docx`` bytes.
        filename: Original file name, used as a title fallback.

    Returns:
        The parsed book.

    Raises:
        UnsupportedFormatError: If the file is not a readable Word document.
    """
    try:
        import docx
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise UnsupportedFormatError("DOCX support requires the 'python-docx' package") from exc

    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise UnsupportedFormatError("File is not a valid .docx document")
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise UnsupportedFormatError(f"Could not read .docx: {exc}") from exc

    core = document.core_properties
    builder = BookBuilder(
        title=(core.title or "").strip() or title_from_filename(filename),
        author=(core.author or "").strip() or None,
        language=(core.language or "").strip() or None,
        source_format="docx",
    )

    top_level = _top_heading_level(document)
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        heading = _HEADING_STYLE_RE.match(style)
        if heading:
            if not text:
                continue
            level = int(heading.group(1))
            if level <= top_level:
                builder.start_chapter(text)
            else:
                builder.add(BlockKind.HEADING, text, level=level)
            continue
        if not text:
            continue
        lowered = style.lower()
        if "quote" in lowered:
            builder.add(BlockKind.QUOTE, text)
        elif "list" in lowered:
            builder.add(BlockKind.LIST_ITEM, text)
        elif "code" in lowered or "preformatted" in lowered:
            builder.add(BlockKind.CODE, text)
        elif style.lower() in {"title", "subtitle"}:
            builder.start_chapter(text)
        else:
            builder.add(BlockKind.PARAGRAPH, text)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            line = " | ".join(c for c in cells if c)
            if line:
                builder.add(BlockKind.PARAGRAPH, line)
    return builder.build()


def _top_heading_level(document: object) -> int:
    """Return the shallowest heading level used, so chapters split sensibly."""
    levels: list[int] = []
    for paragraph in getattr(document, "paragraphs", []):
        style = (paragraph.style.name if paragraph.style is not None else "") or ""
        match = _HEADING_STYLE_RE.match(style)
        if match and paragraph.text.strip():
            levels.append(int(match.group(1)))
    return min(levels) if levels else 1
