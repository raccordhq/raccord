"""HTML to block conversion.

Shared by the standalone-HTML reader and the EPUB reader, since an EPUB is a zip
of XHTML documents.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from openbook.models import BlockKind, BookBuilder

if TYPE_CHECKING:  # pragma: no cover - typing only
    from bs4 import BeautifulSoup

_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_PARAGRAPHISH = {"p", "dd", "dt", "figcaption", "caption", "address", "summary"}
_SKIP = {"script", "style", "head", "title", "meta", "link", "nav", "svg", "noscript"}
_SEPARATOR_CHARS = set("*#-—–~•· \t")


def _make_soup(markup: str) -> BeautifulSoup:
    """Parse markup with lxml, falling back to the stdlib parser.

    EPUB content documents are XHTML, and the HTML parser handles them fine, so
    BeautifulSoup's warning about it is noise here.
    """
    import warnings

    from bs4 import BeautifulSoup

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*XML.*")
        try:
            return BeautifulSoup(markup, "lxml")
        except Exception:  # pragma: no cover - only when lxml is unavailable
            return BeautifulSoup(markup, "html.parser")


def _text_with_breaks(element: Any) -> str:
    """Extract text from an element, turning ``<br>`` into newlines."""
    from bs4.element import NavigableString, Tag

    parts: list[str] = []

    def visit(node: Any) -> None:
        if isinstance(node, NavigableString):
            parts.append(str(node))
            return
        if not isinstance(node, Tag):
            return
        if node.name in _SKIP:
            return
        if node.name == "br":
            parts.append("\n")
            return
        for child in node.children:
            visit(child)

    visit(element)
    return "".join(parts)


def _is_separator(text: str) -> bool:
    """Whether a short line is a decorative scene break rather than prose."""
    stripped = text.strip()
    return bool(stripped) and len(stripped) <= 12 and set(stripped) <= _SEPARATOR_CHARS


def _emit_text(builder: BookBuilder, kind: BlockKind, raw: str, level: int = 0) -> None:
    """Emit ``raw`` as one block, promoting multi-line prose to verse."""
    text = raw.replace("\r\n", "\n").strip()
    if not text:
        return
    if kind is BlockKind.PARAGRAPH and _is_separator(text):
        builder.add(BlockKind.SEPARATOR, "")
        return
    if kind is BlockKind.PARAGRAPH and text.count("\n") >= 1:
        lines = [line.strip() for line in text.split("\n")]
        if sum(1 for line in lines if line) >= 2:
            builder.add(BlockKind.VERSE, "\n".join(lines))
            return
    builder.add(kind, text, level=level)


def _walk(node: Any, builder: BookBuilder, split_on: int | None) -> None:
    """Recursively convert an element tree into blocks."""
    from bs4.element import NavigableString, Tag

    for child in node.children:
        if isinstance(child, NavigableString):
            text = str(child).strip()
            if text:
                _emit_text(builder, BlockKind.PARAGRAPH, text)
            continue
        if not isinstance(child, Tag):
            continue
        name = (child.name or "").lower()
        if name in _SKIP:
            continue
        if name in _HEADINGS:
            level = _HEADINGS[name]
            text = " ".join(_text_with_breaks(child).split())
            if not text:
                continue
            if split_on is not None and level <= split_on:
                builder.start_chapter(text)
            else:
                builder.add(BlockKind.HEADING, text, level=level)
            continue
        if name == "pre":
            _emit_text(builder, BlockKind.CODE, child.get_text())
            continue
        if name == "blockquote":
            _emit_text(builder, BlockKind.QUOTE, _text_with_breaks(child))
            continue
        if name == "li":
            _emit_text(builder, BlockKind.LIST_ITEM, _text_with_breaks(child))
            continue
        if name == "hr":
            builder.add(BlockKind.SEPARATOR, "")
            continue
        if name in _PARAGRAPHISH:
            _emit_text(builder, BlockKind.PARAGRAPH, _text_with_breaks(child))
            continue
        # Container element: recurse, unless it holds only inline content.
        if child.find(["p", "div", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote"]):
            _walk(child, builder, split_on)
        else:
            _emit_text(builder, BlockKind.PARAGRAPH, _text_with_breaks(child))


def blocks_from_html(markup: str, builder: BookBuilder, split_on: int | None = None) -> None:
    """Append the content of an HTML document to ``builder``.

    Args:
        markup: HTML or XHTML source.
        builder: Builder that receives the blocks.
        split_on: Heading level at or above which a new chapter is started, or
            ``None`` to keep everything in the current chapter.
    """
    soup = _make_soup(markup)
    for tag in soup.find_all(list(_SKIP)):
        tag.decompose()
    root = soup.body or soup
    _walk(root, builder, split_on)


def html_title(markup: str) -> str | None:
    """Return the document's ``<title>`` or first ``<h1>``, if any.

    Args:
        markup: HTML or XHTML source.

    Returns:
        A trimmed title, or ``None`` when the document declares none.
    """
    soup = _make_soup(markup)
    if soup.title and soup.title.string:
        text = " ".join(str(soup.title.string).split())
        if text:
            return text
    first = soup.find(["h1", "h2"])
    if first is not None:
        text = " ".join(first.get_text().split())
        if text:
            return text
    return None


def read_html(data: bytes, filename: str) -> Any:
    """Read a standalone HTML file into a :class:`~openbook.models.Book`.

    Args:
        data: Raw file bytes.
        filename: Original file name, used as a title fallback.

    Returns:
        The parsed book.
    """
    from openbook.ingest.text import decode_text, title_from_filename

    markup = decode_text(data)
    builder = BookBuilder(
        title=html_title(markup) or title_from_filename(filename),
        source_format="html",
    )
    soup = _make_soup(markup)
    split_on = 1 if soup.find_all("h1") and len(soup.find_all("h1")) > 1 else 2
    blocks_from_html(markup, builder, split_on=split_on)
    return builder.build()
