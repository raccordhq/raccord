"""Turn an uploaded file of any supported book format into a :class:`Book`.

Format detection is by content first and file extension second, so a
mislabelled upload still lands in the right reader.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import PurePosixPath

from openbook.errors import EmptyBookError, UnsupportedFormatError
from openbook.models import Block, BlockKind, Book, Chapter

__all__ = ["SUPPORTED_EXTENSIONS", "detect_format", "load_book"]

SUPPORTED_EXTENSIONS: tuple[str, ...] = (
    ".epub",
    ".pdf",
    ".docx",
    ".txt",
    ".text",
    ".md",
    ".markdown",
    ".html",
    ".htm",
    ".xhtml",
)

_EXTENSION_FORMATS = {
    ".epub": "epub",
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "text",
    ".text": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".html": "html",
    ".htm": "html",
    ".xhtml": "html",
}


def detect_format(data: bytes, filename: str) -> str:
    """Identify which reader should handle ``data``.

    Args:
        data: The first bytes of the file (the whole file is fine).
        filename: Original upload name.

    Returns:
        One of ``epub``, ``pdf``, ``docx``, ``markdown``, ``html`` or ``text``.

    Raises:
        UnsupportedFormatError: If the file is a container OpenBook cannot read,
            or an extension it does not support and cannot sniff as text.
    """
    suffix = PurePosixPath(filename.replace("\\", "/")).suffix.lower()

    if data[:5] == b"%PDF-":
        return "pdf"
    if data[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = set(archive.namelist())
        except zipfile.BadZipFile as exc:
            raise UnsupportedFormatError("File looks like a zip but could not be opened") from exc
        if "mimetype" in names or any(n.endswith(".opf") for n in names):
            return "epub"
        if "word/document.xml" in names:
            return "docx"
        raise UnsupportedFormatError(
            "Unsupported archive. OpenBook reads EPUB and DOCX, not other zip files."
        )

    if suffix in _EXTENSION_FORMATS:
        return _EXTENSION_FORMATS[suffix]

    head = data[:4096].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html") or b"<body" in head:
        return "html"
    if b"\x00" in data[:4096]:
        raise UnsupportedFormatError(
            f"Unsupported file type '{suffix or 'unknown'}'. "
            f"Supported: {', '.join(SUPPORTED_EXTENSIONS)}."
        )
    return "text"


def load_book(data: bytes, filename: str = "book.txt") -> Book:
    """Parse ``data`` into a structured :class:`~openbook.models.Book`.

    Args:
        data: Raw bytes of the uploaded file.
        filename: Original upload name; used for format detection and as a
            title fallback.

    Returns:
        The parsed, normalised book.

    Raises:
        UnsupportedFormatError: If the format is not supported.
        EmptyBookError: If the file parsed but held no readable text.
    """
    if not data:
        raise EmptyBookError("The uploaded file is empty.")

    kind = detect_format(data, filename)
    if kind == "epub":
        from openbook.ingest.epub import read_epub

        book = read_epub(data, filename)
    elif kind == "pdf":
        from openbook.ingest.pdf import read_pdf

        book = read_pdf(data, filename)
    elif kind == "docx":
        from openbook.ingest.docx import read_docx

        book = read_docx(data, filename)
    elif kind == "html":
        from openbook.ingest.html import read_html

        book = read_html(data, filename)
    elif kind == "markdown":
        from openbook.ingest.text import read_markdown

        book = read_markdown(data, filename)
    else:
        from openbook.ingest.text import read_text

        book = read_text(data, filename)

    book = normalise(book)
    if book.translatable_char_count == 0:
        raise EmptyBookError("No readable text was found in this file.")
    return book


def normalise(book: Book) -> Book:
    """Tidy a freshly parsed book.

    Removes chapters that ended up empty and drops a chapter's opening heading
    when it merely repeats the chapter title (common in EPUBs, where the title
    comes from the table of contents *and* from an ``<h1>``).

    Args:
        book: The book to tidy.

    Returns:
        The tidied book.
    """
    chapters: list[Chapter] = []
    for chapter in book.chapters:
        blocks = list(chapter.blocks)
        if (
            chapter.title
            and blocks
            and blocks[0].kind is BlockKind.HEADING
            and _same_heading(blocks[0].text, chapter.title)
        ):
            blocks.pop(0)
        while blocks and blocks[-1].kind is BlockKind.SEPARATOR:
            blocks.pop()
        while blocks and blocks[0].kind is BlockKind.SEPARATOR:
            blocks.pop(0)
        if not blocks and not chapter.title:
            continue
        if not any(b.text.strip() for b in blocks):
            continue
        chapters.append(
            Chapter(
                id=f"c{len(chapters)}",
                title=chapter.title,
                blocks=tuple(
                    Block(id=f"c{len(chapters)}.b{i}", kind=b.kind, text=b.text, level=b.level)
                    for i, b in enumerate(blocks)
                ),
            )
        )
    return Book(
        title=book.title,
        author=book.author,
        language=book.language,
        chapters=tuple(chapters),
        source_format=book.source_format,
    )


def _same_heading(left: str, right: str) -> bool:
    """Compare two headings ignoring case, spacing and trailing punctuation."""

    def key(value: str) -> str:
        return "".join(ch.lower() for ch in value if ch.isalnum())

    return key(left) == key(right)
