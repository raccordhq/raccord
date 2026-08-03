"""Shared fixtures: real files in every supported format, built on the fly."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pytest

PLAIN_BOOK = """The Lantern Keeper

by A. Merrow

CHAPTER I

The lighthouse had not been lit for thirty years. Mira climbed anyway,
counting each of the hundred and twelve steps as she went, and thinking
about the note in her pocket.

At the top she found the lamp, cold and enormous, and a second note in
her grandmother's hand.

* * *

"Light it," the note said. "The ships still come."

CHAPTER II

She lit it. The beam swung out over the water and, for the first time in
three decades, something out there answered.
"""

MARKDOWN_BOOK = """# The Lantern Keeper

## Chapter One

The lighthouse had not been lit for thirty years.

> Light it. The ships still come.

- one hundred
- and twelve steps

```python
print("not translated")
```

## Chapter Two

She lit it.
"""

HTML_BOOK = """<!doctype html>
<html><head><title>The Lantern Keeper</title></head>
<body>
<h1>Chapter One</h1>
<p>The lighthouse had not been lit for thirty years.</p>
<blockquote>Light it. The ships still come.</blockquote>
<hr>
<p>Rain on the glass,<br>salt on the stair,<br>a light that was not there.</p>
<h1>Chapter Two</h1>
<p>She lit it.</p>
</body></html>
"""


@pytest.fixture
def plain_bytes() -> bytes:
    """A plain-text book."""
    return PLAIN_BOOK.encode("utf-8")


@pytest.fixture
def markdown_bytes() -> bytes:
    """A Markdown book."""
    return MARKDOWN_BOOK.encode("utf-8")


@pytest.fixture
def html_bytes() -> bytes:
    """An HTML book."""
    return HTML_BOOK.encode("utf-8")


@pytest.fixture
def epub_bytes(tmp_path: Path) -> bytes:
    """A real EPUB archive with two chapters and metadata."""
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("openbook-test")
    book.set_title("The Lantern Keeper")
    book.set_language("en")
    book.add_author("A. Merrow")

    chapters = []
    for index, (title, body) in enumerate(
        [
            ("Chapter One", "<p>The lighthouse had not been lit for thirty years.</p>"),
            ("Chapter Two", "<p>She lit it.</p><blockquote>The ships still come.</blockquote>"),
        ],
        start=1,
    ):
        item = epub.EpubHtml(title=title, file_name=f"ch{index}.xhtml", lang="en")
        item.content = f"<html><body><h1>{title}</h1>{body}</body></html>"
        book.add_item(item)
        chapters.append(item)

    book.toc = tuple(chapters)
    book.spine = ["nav", *chapters]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())

    target = tmp_path / "book.epub"
    epub.write_epub(str(target), book)
    return target.read_bytes()


@pytest.fixture
def docx_bytes() -> bytes:
    """A real .docx document with headings, a quote and body text."""
    import docx

    document = docx.Document()
    document.core_properties.title = "The Lantern Keeper"
    document.core_properties.author = "A. Merrow"
    document.add_heading("Chapter One", level=1)
    document.add_paragraph("The lighthouse had not been lit for thirty years.")
    document.add_paragraph("Light it. The ships still come.", style="Quote")
    document.add_heading("Chapter Two", level=1)
    document.add_paragraph("She lit it.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture
def pdf_bytes() -> bytes:
    """A real text-bearing PDF with a running head and folios."""
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    buffer = io.BytesIO()
    pdf = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    body = [
        "The lighthouse had not been lit for thirty years. Mira climbed",
        "anyway, counting each of the hundred and twelve steps as she",
        "went, and thinking about the note in her pocket.",
    ]
    for page in range(1, 4):
        pdf.setFont("Helvetica", 9)
        pdf.drawString(60, height - 40, "THE LANTERN KEEPER")
        pdf.setFont("Helvetica", 11)
        y = height - 90
        if page == 1:
            pdf.drawString(60, y, "CHAPTER I")
            y -= 24
        for line in body:
            pdf.drawString(60, y, line)
            y -= 16
        pdf.setFont("Helvetica", 9)
        pdf.drawString(width / 2, 40, str(page))
        pdf.showPage()
    pdf.save()
    return buffer.getvalue()


@pytest.fixture
def not_a_book() -> bytes:
    """A zip archive that is neither EPUB nor DOCX."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.csv", "a,b\n1,2\n")
    return buffer.getvalue()
