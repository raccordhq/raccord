"""Plain-text, Markdown and HTML renderings of a translated book.

The PDF is the headline output, but a translation is more useful when it can
also be re-edited or loaded into an e-reader, so the same book model is written
out in three text formats.
"""

from __future__ import annotations

import html
from pathlib import Path

from openbook.models import Block, BlockKind, Book


def to_markdown(book: Book) -> str:
    """Render the book as Markdown.

    Args:
        book: The translated book.

    Returns:
        A Markdown document with the chapter structure preserved.
    """
    out: list[str] = [f"# {book.title}", ""]
    if book.author:
        out += [f"*{book.author}*", ""]
    if book.language:
        out += [f"Language: {book.language}", ""]
    for chapter in book.chapters:
        if chapter.title:
            out += [f"## {chapter.title}", ""]
        for block in chapter.blocks:
            out += _markdown_block(block)
    return "\n".join(out).rstrip() + "\n"


def _markdown_block(block: Block) -> list[str]:
    """Render one block as Markdown lines."""
    kind = block.kind
    text = block.text
    level = block.level
    if kind is BlockKind.SEPARATOR:
        return ["---", ""]
    if not text.strip():
        return []
    if kind is BlockKind.HEADING:
        return [f"{'#' * min(6, max(3, level))} {text}", ""]
    if kind is BlockKind.QUOTE:
        return [*(f"> {line}" for line in text.split("\n")), ""]
    if kind is BlockKind.VERSE:
        return [*(f"{line}  " for line in text.split("\n")), ""]
    if kind is BlockKind.CODE:
        return ["```", *text.split("\n"), "```", ""]
    if kind is BlockKind.LIST_ITEM:
        return [f"- {text}", ""]
    return [text, ""]


def to_plain_text(book: Book) -> str:
    """Render the book as plain text.

    Args:
        book: The translated book.

    Returns:
        A UTF-8 text document with blank-line paragraph separation.
    """
    out: list[str] = [book.title, ""]
    if book.author:
        out += [book.author, ""]
    for chapter in book.chapters:
        out.append("")
        if chapter.title:
            out += [chapter.title, ""]
        for block in chapter.blocks:
            if block.kind is BlockKind.SEPARATOR:
                out += ["* * *", ""]
            elif block.text.strip():
                out += [block.text, ""]
    return "\n".join(out).rstrip() + "\n"


def to_html(book: Book, *, rtl: bool = False) -> str:
    """Render the book as a single self-contained HTML document.

    The output is deliberately plain and semantic, which makes it a usable input
    for e-book converters such as ``ebook-convert`` or Pandoc.

    Args:
        book: The translated book.
        rtl: Whether to mark the document right-to-left.

    Returns:
        A complete HTML document.
    """
    direction = ' dir="rtl"' if rtl else ""
    parts: list[str] = [
        "<!doctype html>",
        f'<html lang="{html.escape(book.language or "")}"{direction}>',
        "<head>",
        '<meta charset="utf-8">',
        f"<title>{html.escape(book.title)}</title>",
        "<style>",
        "body{font-family:Georgia,'Noto Serif',serif;line-height:1.6;max-width:38em;"
        "margin:3rem auto;padding:0 1.2rem;}",
        "h1{font-size:2rem;margin-bottom:.2em}h2{margin-top:3rem}",
        "blockquote{margin:1.2em 2em;font-size:.95em}",
        ".verse{white-space:pre-wrap;margin:1.2em 2em}",
        "hr{border:0;text-align:center;margin:2em 0}hr:after{content:'* * *'}",
        "</style>",
        "</head>",
        "<body>",
        f"<h1>{html.escape(book.title)}</h1>",
    ]
    if book.author:
        parts.append(f"<p class='author'><em>{html.escape(book.author)}</em></p>")
    for chapter in book.chapters:
        parts.append("<section>")
        if chapter.title:
            parts.append(f"<h2>{html.escape(chapter.title)}</h2>")
        for block in chapter.blocks:
            parts.append(_html_block(block))
        parts.append("</section>")
    parts += ["</body>", "</html>"]
    return "\n".join(part for part in parts if part) + "\n"


def _html_block(block: Block) -> str:
    """Render one block as an HTML element."""
    kind = block.kind
    text = block.text
    level = block.level
    if kind is BlockKind.SEPARATOR:
        return "<hr>"
    if not text.strip():
        return ""
    escaped = html.escape(text)
    if kind is BlockKind.HEADING:
        tag = f"h{min(6, max(3, level))}"
        return f"<{tag}>{escaped}</{tag}>"
    if kind is BlockKind.QUOTE:
        return f"<blockquote><p>{escaped}</p></blockquote>"
    if kind is BlockKind.VERSE:
        return f"<p class='verse'>{escaped}</p>"
    if kind is BlockKind.CODE:
        return f"<pre><code>{escaped}</code></pre>"
    if kind is BlockKind.LIST_ITEM:
        return f"<ul><li>{escaped}</li></ul>"
    return f"<p>{escaped}</p>"


def write_text_outputs(
    book: Book, directory: str | Path, stem: str, *, rtl: bool = False
) -> dict[str, Path]:
    """Write the Markdown, HTML and plain-text renderings side by side.

    Args:
        book: The translated book.
        directory: Destination directory; created if missing.
        stem: Base file name without extension.
        rtl: Whether the translation runs right to left.

    Returns:
        A mapping of format name to the file written.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for name, extension, content in (
        ("markdown", ".md", to_markdown(book)),
        ("html", ".html", to_html(book, rtl=rtl)),
        ("text", ".txt", to_plain_text(book)),
    ):
        path = target / f"{stem}{extension}"
        path.write_text(content, encoding="utf-8")
        written[name] = path
    return written
