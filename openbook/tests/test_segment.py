"""Batching must never lose, reorder or silently merge text."""

from __future__ import annotations

from openbook.ingest import load_book
from openbook.models import Block, BlockKind, Book, Chapter
from openbook.segment import (
    BOOK_TITLE_ID,
    apply_translations,
    plan_batches,
    plan_segments,
    split_sentences,
)


def _book(paragraphs: list[str], title: str = "T") -> Book:
    blocks = tuple(
        Block(id=f"c0.b{i}", kind=BlockKind.PARAGRAPH, text=text)
        for i, text in enumerate(paragraphs)
    )
    return Book(title=title, author=None, language=None, chapters=(Chapter("c0", "Ch", blocks),))


def test_every_translatable_block_becomes_a_segment(plain_bytes: bytes) -> None:
    book = load_book(plain_bytes, "a.txt")
    segments = plan_segments(book)
    keys = {s.key for s in segments}
    assert BOOK_TITLE_ID in keys
    for block in book.blocks:
        if block.kind.translatable and block.text.strip():
            assert any(s.block_id == block.id for s in segments)


def test_batches_never_span_chapters(plain_bytes: bytes) -> None:
    book = load_book(plain_bytes, "a.txt")
    for batch in plan_batches(book, 200):
        chapters = {s.key.split(".")[0].split("#")[0] for s in batch.segments}
        assert len(chapters) == 1


def test_long_paragraphs_split_at_sentence_boundaries() -> None:
    sentence = "This is a sentence of a reasonable length. "
    book = _book([sentence * 20])
    batches = plan_batches(book, 400)
    pieces = [s for b in batches for s in b.segments if s.block_id == "c0.b0"]
    assert len(pieces) > 1
    assert all(p.parts == len(pieces) for p in pieces)
    assert all(len(p.text) <= 400 for p in pieces)


def test_split_pieces_reassemble_into_one_block() -> None:
    sentence = "This is a sentence of a reasonable length. "
    book = _book([sentence * 20])
    segments = plan_segments(book, 400)
    translations = {s.key: s.text.upper() for s in segments}
    rebuilt = apply_translations(book, translations)
    assert len(rebuilt.chapters[0].blocks) == 1
    assert rebuilt.chapters[0].blocks[0].text.startswith("THIS IS A SENTENCE")


def test_batches_carry_neighbouring_context() -> None:
    book = _book([f"Paragraph number {i} with enough text to matter." for i in range(12)])
    batches = plan_batches(book, 120)
    assert len(batches) > 2
    assert batches[0].context_before == ""
    assert batches[1].context_before, "later batches must see what came before"
    assert batches[0].context_after, "earlier batches must see what comes next"
    assert batches[-1].context_after == ""


def test_untranslatable_blocks_are_never_sent() -> None:
    blocks = (
        Block(id="c0.b0", kind=BlockKind.CODE, text="print(1)"),
        Block(id="c0.b1", kind=BlockKind.SEPARATOR, text=""),
        Block(id="c0.b2", kind=BlockKind.PARAGRAPH, text="Real prose."),
    )
    book = Book("T", None, None, (Chapter("c0", None, blocks),))
    keys = {s.block_id for s in plan_segments(book)}
    assert "c0.b2" in keys
    assert "c0.b0" not in keys and "c0.b1" not in keys


def test_missing_translations_keep_the_source_text() -> None:
    book = _book(["First paragraph.", "Second paragraph."])
    rebuilt = apply_translations(book, {"c0.b0": "Premier paragraphe."})
    texts = [b.text for b in rebuilt.chapters[0].blocks]
    assert texts == ["Premier paragraphe.", "Second paragraph."]


def test_titles_are_translated_too() -> None:
    book = _book(["Body."], title="Original Title")
    rebuilt = apply_translations(book, {BOOK_TITLE_ID: "Titre", "c0#title": "Chapitre"})
    assert rebuilt.title == "Titre"
    assert rebuilt.chapters[0].title == "Chapitre"


def test_blank_translation_falls_back_to_the_source() -> None:
    book = _book(["Body."], title="Original Title")
    rebuilt = apply_translations(book, {BOOK_TITLE_ID: "   "})
    assert rebuilt.title == "Original Title"


def test_split_sentences_respects_the_budget() -> None:
    assert split_sentences("short", 100) == ["short"]
    chunks = split_sentences("word " * 500, 200)
    assert all(len(c) <= 200 for c in chunks)
    assert "".join(chunks).replace(" ", "") == ("word " * 500).replace(" ", "")


def test_split_sentences_handles_text_with_no_spaces() -> None:
    chunks = split_sentences("x" * 500, 100)
    assert all(len(c) <= 100 for c in chunks)
    assert "".join(chunks) == "x" * 500


def test_cjk_sentences_split_on_ideographic_punctuation() -> None:
    text = "灯台は三十年ものあいだ灯されていなかった。" * 12
    chunks = split_sentences(text, 120)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)
