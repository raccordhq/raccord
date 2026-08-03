"""EPUB reader built on ebooklib."""

from __future__ import annotations

import io
import warnings
import zipfile
from typing import Any

from openbook.errors import UnsupportedFormatError
from openbook.ingest.html import blocks_from_html, html_title
from openbook.ingest.text import title_from_filename
from openbook.models import Book, BookBuilder


def _metadata(book: Any, name: str) -> str | None:
    """Return the first Dublin Core metadata value for ``name``."""
    try:
        found = book.get_metadata("DC", name)
    except Exception:  # pragma: no cover - malformed metadata
        return None
    if not found:
        return None
    value = found[0][0]
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    return text or None


def _toc_titles(book: Any) -> dict[str, str]:
    """Map spine document hrefs to the titles the table of contents gives them."""
    titles: dict[str, str] = {}

    def visit(entries: Any) -> None:
        for entry in entries:
            if isinstance(entry, (list, tuple)):
                visit(entry)
                continue
            href = getattr(entry, "href", None)
            title = getattr(entry, "title", None)
            if isinstance(href, str) and isinstance(title, str) and title.strip():
                titles.setdefault(href.split("#")[0], " ".join(title.split()))

    try:
        visit(book.toc)
    except Exception:  # pragma: no cover - malformed navigation
        pass
    return titles


def read_epub(data: bytes, filename: str) -> Book:
    """Read an EPUB file into a :class:`~openbook.models.Book`.

    Each spine document becomes a chapter; its title is taken from the table of
    contents when available and otherwise from the document itself.

    Args:
        data: Raw ``.epub`` bytes.
        filename: Original file name, used as a title fallback.

    Returns:
        The parsed book.

    Raises:
        UnsupportedFormatError: If the archive is not a readable EPUB.
    """
    try:
        import ebooklib
        from ebooklib import epub as epub_module
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise UnsupportedFormatError("EPUB support requires the 'ebooklib' package") from exc

    if not zipfile.is_zipfile(io.BytesIO(data)):
        raise UnsupportedFormatError("File is not a valid EPUB archive")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            source = epub_module.read_epub(io.BytesIO(data), options={"ignore_ncx": False})
        except Exception as exc:
            raise UnsupportedFormatError(f"Could not read EPUB: {exc}") from exc

    builder = BookBuilder(
        title=_metadata(source, "title") or title_from_filename(filename),
        author=_metadata(source, "creator"),
        language=_metadata(source, "language"),
        source_format="epub",
    )
    toc = _toc_titles(source)

    for item in source.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        raw = item.get_content()
        markup = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
        if not markup.strip():
            continue
        name = getattr(item, "file_name", "") or ""
        title = toc.get(name) or toc.get(name.split("/")[-1]) or html_title(markup)
        builder.start_chapter(title)
        blocks_from_html(markup, builder, split_on=None)
    return builder.build()
