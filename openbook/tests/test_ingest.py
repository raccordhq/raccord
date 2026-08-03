"""Every supported format must land in the same structural model."""

from __future__ import annotations

import pytest

from openbook.errors import EmptyBookError, UnsupportedFormatError
from openbook.ingest import detect_format, load_book
from openbook.models import BlockKind


def test_plain_text_recovers_chapters_and_paragraphs(plain_bytes: bytes) -> None:
    book = load_book(plain_bytes, "lantern.txt")
    assert book.source_format == "text"
    titles = [c.title for c in book.chapters]
    assert "CHAPTER I" in titles and "CHAPTER II" in titles
    kinds = {b.kind for b in book.blocks}
    assert BlockKind.PARAGRAPH in kinds
    assert BlockKind.SEPARATOR in kinds
    # Hard-wrapped lines are rejoined into single paragraphs.
    assert any("counting each of the hundred and twelve steps" in b.text for b in book.blocks)
    assert all("\n" not in b.text for b in book.blocks if b.kind is BlockKind.PARAGRAPH)


def test_markdown_keeps_code_out_of_the_translation(markdown_bytes: bytes) -> None:
    book = load_book(markdown_bytes, "lantern.md")
    assert book.title == "The Lantern Keeper"
    code = [b for b in book.blocks if b.kind is BlockKind.CODE]
    assert code and 'print("not translated")' in code[0].text
    assert not code[0].kind.translatable
    assert any(b.kind is BlockKind.QUOTE for b in book.blocks)
    assert sum(1 for b in book.blocks if b.kind is BlockKind.LIST_ITEM) == 2


def test_html_detects_verse_and_separators(html_bytes: bytes) -> None:
    book = load_book(html_bytes, "lantern.html")
    verse = [b for b in book.blocks if b.kind is BlockKind.VERSE]
    assert verse, "line-broken paragraphs should be recognised as verse"
    assert verse[0].text.count("\n") == 2
    assert any(b.kind is BlockKind.SEPARATOR for b in book.blocks)
    assert len(book.chapters) == 2


def test_epub_reads_metadata_and_chapters(epub_bytes: bytes) -> None:
    book = load_book(epub_bytes, "lantern.epub")
    assert book.source_format == "epub"
    assert book.title == "The Lantern Keeper"
    assert book.author == "A. Merrow"
    titles = [c.title for c in book.chapters if c.title]
    assert "Chapter One" in titles and "Chapter Two" in titles
    # The chapter title must not also appear as the chapter's first heading.
    for chapter in book.chapters:
        if chapter.title and chapter.blocks:
            first = chapter.blocks[0]
            assert not (first.kind is BlockKind.HEADING and first.text == chapter.title)


def test_docx_maps_styles_to_block_kinds(docx_bytes: bytes) -> None:
    book = load_book(docx_bytes, "lantern.docx")
    assert book.source_format == "docx"
    assert book.title == "The Lantern Keeper"
    assert [c.title for c in book.chapters] == ["Chapter One", "Chapter Two"]
    assert any(b.kind is BlockKind.QUOTE for b in book.blocks)


def test_pdf_strips_running_heads_and_folios(pdf_bytes: bytes) -> None:
    book = load_book(pdf_bytes, "lantern.pdf")
    assert book.source_format == "pdf"
    text = " ".join(b.text for b in book.blocks)
    assert "lighthouse had not been lit" in text
    # The repeated header and the page numbers must not survive as prose.
    assert "THE LANTERN KEEPER" not in text
    assert not any(b.text.strip() in {"1", "2", "3"} for b in book.blocks)


def test_pdf_rejoins_hard_wrapped_lines(pdf_bytes: bytes) -> None:
    book = load_book(pdf_bytes, "lantern.pdf")
    paragraphs = [b.text for b in book.blocks if b.kind is BlockKind.PARAGRAPH]
    assert any(len(p) > 90 for p in paragraphs), "wrapped lines should be reflowed"


@pytest.mark.parametrize(
    ("payload", "name", "expected"),
    [
        (b"%PDF-1.4 rest", "x.bin", "pdf"),
        (b"hello world", "x.txt", "text"),
        (b"hello world", "x.md", "markdown"),
        (b"<html><body>hi</body></html>", "x.unknown", "html"),
    ],
)
def test_format_detection_prefers_content(payload: bytes, name: str, expected: str) -> None:
    assert detect_format(payload, name) == expected


def test_epub_and_docx_are_told_apart(epub_bytes: bytes, docx_bytes: bytes) -> None:
    assert detect_format(epub_bytes, "mislabelled.txt") == "epub"
    assert detect_format(docx_bytes, "mislabelled.txt") == "docx"


def test_unknown_archive_is_rejected(not_a_book: bytes) -> None:
    with pytest.raises(UnsupportedFormatError):
        load_book(not_a_book, "data.zip")


def test_empty_input_is_rejected() -> None:
    with pytest.raises(EmptyBookError):
        load_book(b"", "empty.txt")
    with pytest.raises(EmptyBookError):
        load_book(b"   \n\n  \n", "blank.txt")


def test_latin1_text_still_decodes() -> None:
    book = load_book("Café naïve résumé Grüße".encode("latin-1"), "cafe.txt")
    assert "Caf" in book.blocks[0].text


def test_trailing_scene_break_is_trimmed(html_bytes: bytes) -> None:
    """A separator at a chapter edge is layout noise, not content."""
    book = load_book(html_bytes, "lantern.html")
    for chapter in book.chapters:
        assert chapter.blocks[0].kind is not BlockKind.SEPARATOR
        assert chapter.blocks[-1].kind is not BlockKind.SEPARATOR


def test_fingerprint_is_stable_and_content_sensitive(plain_bytes: bytes) -> None:
    first = load_book(plain_bytes, "a.txt")
    second = load_book(plain_bytes, "a.txt")
    assert first.fingerprint() == second.fingerprint()
    changed = load_book(plain_bytes.replace(b"thirty", b"forty"), "a.txt")
    assert changed.fingerprint() != first.fingerprint()
