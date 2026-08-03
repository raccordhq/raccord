"""The translation pipeline, exercised end to end against the fake engine."""

from __future__ import annotations

import pytest

from openbook.ingest import load_book
from openbook.languages import resolve
from openbook.models import Block, BlockKind, Book, Chapter
from openbook.translate.fake import FakeChatModel
from openbook.translate.glossary import parse_survey
from openbook.translate.parsing import clean_single, parse_segments
from openbook.translate.pipeline import translate_book
from openbook.translate.prompts import TASK_TRANSLATE, translate_system


def _book(paragraphs: list[str]) -> Book:
    blocks = tuple(
        Block(id=f"c0.b{i}", kind=BlockKind.PARAGRAPH, text=t) for i, t in enumerate(paragraphs)
    )
    return Book("A Title", "An Author", "en", (Chapter("c0", "Chapter One", blocks),))


# --- response parsing --------------------------------------------------------


def test_parse_segments_reads_well_formed_output() -> None:
    assert parse_segments("[[1]]\nun\n[[2]]\ndeux", 2) == ["un", "deux"]


def test_parse_segments_tolerates_formatting_noise() -> None:
    response = "**[[1]]** un\n\n> [[2]] : deux"
    assert parse_segments(response, 2) == ["un", "deux"]


def test_parse_segments_keeps_internal_line_breaks() -> None:
    parsed = parse_segments("[[1]]\nline one\nline two\n[[2]]\nx", 2)
    assert parsed is not None
    assert parsed[0] == "line one\nline two"


@pytest.mark.parametrize(
    "response",
    [
        "[[1]]\nun",  # too few
        "[[1]]\nun\n[[2]]\ndeux\n[[3]]\ntrois",  # too many
        "[[1]]\nun\n[[1]]\nagain",  # duplicated marker
        "[[1]]\n\n[[2]]\ndeux",  # empty segment
        "just some prose with no markers at all",
    ],
)
def test_parse_segments_rejects_malformed_output(response: str) -> None:
    assert parse_segments(response, 2) is None


def test_clean_single_strips_markers_and_fences() -> None:
    assert clean_single("```\n[[1]] bonjour\n```") == "bonjour"
    assert clean_single("  bonjour  ") == "bonjour"


# --- survey ------------------------------------------------------------------


def test_survey_parses_and_renders_a_glossary() -> None:
    survey = parse_survey(
        '```json\n{"source_language": "English", "register": "gothic",'
        ' "terms": [{"source": "Ringwraith", "target": "Spectre", "note": "invented"}]}\n```'
    )
    assert survey.source_language == "English"
    assert survey.terms[0].target == "Spectre"
    assert "Ringwraith → Spectre" in survey.render()


def test_survey_survives_unparseable_output() -> None:
    assert parse_survey("sorry, I cannot do that").terms == ()
    assert parse_survey("{not json at all}").source_language == ""


def test_glossary_reaches_every_translation_request() -> None:
    system = translate_system("French", "gothic", "- Ringwraith → Spectre")
    assert TASK_TRANSLATE in system
    assert "Spectre" in system
    assert "French" in system


# --- pipeline ----------------------------------------------------------------


async def test_translation_preserves_structure(plain_bytes: bytes) -> None:
    book = load_book(plain_bytes, "a.txt")
    outcome = await translate_book(book, resolve("French"), FakeChatModel())

    assert outcome.segments_failed == 0
    assert len(outcome.book.chapters) == len(book.chapters)
    for before, after in zip(book.chapters, outcome.book.chapters, strict=True):
        assert len(before.blocks) == len(after.blocks)
        for source, target in zip(before.blocks, after.blocks, strict=True):
            assert source.kind is target.kind
            assert source.id == target.id
    assert outcome.book.title.startswith("[xx]")


async def test_untranslatable_blocks_pass_through_unchanged(markdown_bytes: bytes) -> None:
    book = load_book(markdown_bytes, "a.md")
    outcome = await translate_book(book, resolve("German"), FakeChatModel())
    code_before = [b.text for b in book.blocks if b.kind is BlockKind.CODE]
    code_after = [b.text for b in outcome.book.blocks if b.kind is BlockKind.CODE]
    assert code_before == code_after


async def test_verse_keeps_its_line_count(html_bytes: bytes) -> None:
    book = load_book(html_bytes, "a.html")
    outcome = await translate_book(book, resolve("Italian"), FakeChatModel())
    before = [b for b in book.blocks if b.kind is BlockKind.VERSE]
    after = [b for b in outcome.book.blocks if b.kind is BlockKind.VERSE]
    assert before and len(before) == len(after)
    assert before[0].text.count("\n") == after[0].text.count("\n")


async def test_survey_terms_are_reported() -> None:
    model = FakeChatModel(
        source_language="English",
        terms=[{"source": "Mira", "target": "Mira", "note": "name"}],
    )
    outcome = await translate_book(_book(["Mira climbed."]), resolve("Spanish"), model)
    assert outcome.survey.source_language == "English"
    assert outcome.survey.terms[0].source == "Mira"


async def test_malformed_batch_is_repaired_not_dropped() -> None:
    book = _book([f"Paragraph {i} with some length to it." for i in range(6)])
    model = FakeChatModel(drop_segments=2)
    outcome = await translate_book(book, resolve("French"), model, batch_chars=100_000)
    assert outcome.segments_failed == 0
    assert all(b.text.startswith("[xx]") for b in outcome.book.chapters[0].blocks)


async def test_engine_failure_leaves_source_text_and_is_reported() -> None:
    book = _book(["Only paragraph."])
    # Enough failures to exhaust the batch attempt, the repair and the per-segment retry.
    outcome = await translate_book(book, resolve("French"), FakeChatModel(fail_times=99))
    assert outcome.segments_failed > 0
    assert outcome.errors
    assert outcome.book.chapters[0].blocks[0].text == "Only paragraph."


async def test_progress_is_monotonic_and_completes() -> None:
    book = _book([f"Paragraph {i} with some length to it." for i in range(20)])
    seen: list[float] = []
    await translate_book(
        book,
        resolve("French"),
        FakeChatModel(),
        batch_chars=120,
        concurrency=3,
        progress=lambda p: seen.append(p.fraction),
    )
    assert seen and seen[-1] == 1.0
    assert seen == sorted(seen)


async def test_free_form_language_is_accepted() -> None:
    outcome = await translate_book(_book(["Text."]), resolve("Middle Egyptian"), FakeChatModel())
    assert outcome.target.name == "Middle Egyptian"
    system = outcome  # the request must name the language the user typed
    assert system.target.code == "middle-egyptian"


async def test_batches_are_sized_by_the_character_budget() -> None:
    book = _book([f"Paragraph {i} with a reasonable amount of text in it." for i in range(20)])
    model = FakeChatModel()
    await translate_book(book, resolve("French"), model, batch_chars=150)
    translation_calls = [c for c in model.calls if TASK_TRANSLATE in c[0]]
    assert len(translation_calls) > 3, "a small budget must produce several batches"
