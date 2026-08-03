"""Font selection, RTL shaping, and PDF/text output."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfReader

from openbook.models import Block, BlockKind, Book, Chapter
from openbook.render.fonts import (
    coverage_of,
    detect_script,
    discover_fonts,
    is_rtl_script,
    resolve_font,
    sample_characters,
)
from openbook.render.pdf import PdfMetadata, render_pdf
from openbook.render.shaping import escape, has_arabic, prepare_lines, shape
from openbook.render.text import to_html, to_markdown, to_plain_text, write_text_outputs

SAMPLES = {
    "Latin": "Le phare n'avait pas été allumé depuis trente ans.",
    "Cyrillic": "Маяк не зажигали тридцать лет.",
    "Greek": "Ο φάρος δεν είχε ανάψει εδώ και τριάντα χρόνια.",
    "Arabic": "لم تُضَأ المنارة منذ ثلاثين عاماً.",
    "Hebrew": "המגדלור לא הודלק שלושים שנה.",
    "Devanagari": "तीस वर्षों से प्रकाशस्तंभ नहीं जलाया गया था।",
    "Japanese": "灯台は三十年ものあいだ灯されていなかった。",
    "Hangul": "등대는 삼십 년 동안 불이 켜지지 않았다.",
    "Thai": "ประภาคารไม่ได้ถูกจุดมาสามสิบปีแล้ว",
}


def _book(text: str, title: str = "A Title") -> Book:
    blocks = (
        Block("c0.b0", BlockKind.PARAGRAPH, text),
        Block("c0.b1", BlockKind.QUOTE, text),
        Block("c0.b2", BlockKind.VERSE, f"{text}\n{text}"),
        Block("c0.b3", BlockKind.SEPARATOR, ""),
        Block("c0.b4", BlockKind.LIST_ITEM, text),
        Block("c0.b5", BlockKind.CODE, "print('kept')"),
        Block("c0.b6", BlockKind.PARAGRAPH, text),
    )
    return Book(
        title, "An Author", None, (Chapter("c0", "One", blocks), Chapter("c1", "Two", blocks))
    )


# --- script detection --------------------------------------------------------


@pytest.mark.parametrize(("expected", "text"), list(SAMPLES.items()))
def test_script_detection(expected: str, text: str) -> None:
    assert detect_script(text) == expected


def test_script_detection_ignores_latin_punctuation_and_numerals() -> None:
    assert detect_script('«Мира», 112 — "да"!') == "Cyrillic"
    assert detect_script("") == "Latin"
    assert detect_script("12345 ... !?") == "Latin"


def test_rtl_scripts_are_flagged() -> None:
    assert is_rtl_script("Arabic") and is_rtl_script("Hebrew")
    assert not is_rtl_script("Latin") and not is_rtl_script("Japanese")


# --- font resolution ---------------------------------------------------------


def test_only_reportlab_loadable_fonts_are_offered() -> None:
    """ReportLab cannot embed PostScript/CFF outlines, so they must be filtered."""
    fonts = discover_fonts()
    assert fonts, "the test machine must have some fonts installed"
    assert all(font.path.suffix.lower() in (".ttf", ".otf", ".ttc", ".otc") for font in fonts)
    from openbook.render.fonts import _has_truetype_outlines

    for font in fonts[:40]:
        assert _has_truetype_outlines(str(font.path), font.index, font.path.stat().st_mtime)


@pytest.mark.parametrize(("script", "text"), list(SAMPLES.items()))
def test_a_covering_font_is_found_for_every_script(script: str, text: str) -> None:
    choice = resolve_font(sample_characters([text]))
    assert choice.script == script
    assert choice.coverage == 1.0, f"no font covers {script}: missing {choice.missing}"


def test_font_choice_reports_cjk_and_rtl_behaviour() -> None:
    assert resolve_font(sample_characters([SAMPLES["Japanese"]])).cjk_wrap
    assert resolve_font(sample_characters([SAMPLES["Arabic"]])).rtl
    latin = resolve_font(sample_characters([SAMPLES["Latin"]]))
    assert not latin.cjk_wrap and not latin.rtl


def test_coverage_is_measured_not_guessed() -> None:
    fonts = [f for f in discover_fonts() if "dejavuserif" in f.key]
    if not fonts:
        pytest.skip("DejaVu Serif is not installed")
    assert coverage_of(fonts[0], "abcdef") == 1.0
    assert coverage_of(fonts[0], SAMPLES["Japanese"]) < 1.0


def test_sample_characters_deduplicates_and_caps() -> None:
    assert sorted(sample_characters(["aab", "bc"])) == ["a", "b", "c"]
    assert len(sample_characters(["".join(chr(0x4E00 + i) for i in range(500))], limit=100)) == 100


# --- shaping -----------------------------------------------------------------


def test_arabic_is_reshaped_and_reordered() -> None:
    source = SAMPLES["Arabic"]
    out = shape(source, rtl=True)
    assert out != source
    assert len(out) >= len(source) - 2


def test_arabic_vowel_marks_survive_reshaping() -> None:
    """arabic-reshaper deletes harakat by default; a book must keep them."""
    out = shape("لم تُضَأ المنارة منذ ثلاثين عاماً.", rtl=True)
    assert any(0x064B <= ord(c) <= 0x0652 for c in out)


def test_hebrew_is_reversed_into_visual_order() -> None:
    out = shape("שלום עולם", rtl=True)
    assert out != "שלום עולם"
    assert set(out) == set("שלום עולם")


def test_ltr_text_is_untouched() -> None:
    assert shape("Hello, world.", rtl=False) == "Hello, world."
    assert has_arabic("Hello") is False


def test_markup_is_escaped() -> None:
    assert escape("a & b <tag>") == "a &amp; b &lt;tag&gt;"
    assert prepare_lines("one\ntwo", rtl=False) == "one<br/>two"


# --- PDF ---------------------------------------------------------------------


@pytest.mark.parametrize(("script", "text"), list(SAMPLES.items()))
def test_pdf_renders_and_contains_the_text(tmp_path: Path, script: str, text: str) -> None:
    target = tmp_path / f"{script}.pdf"
    report = render_pdf(
        _book(text),
        target,
        metadata=PdfMetadata(target_language=script, model="fake", source_filename="x.txt"),
    )
    assert target.is_file() and target.stat().st_size > 1000
    assert report.pages >= 3
    assert report.coverage == 1.0
    assert report.script == script
    assert not report.warnings

    reader = PdfReader(str(target))
    assert len(reader.pages) == report.pages
    extracted = "".join(page.extract_text() or "" for page in reader.pages)
    assert extracted.strip()


def test_pdf_has_a_title_page_contents_and_folios(tmp_path: Path) -> None:
    target = tmp_path / "book.pdf"
    render_pdf(_book(SAMPLES["Latin"], title="The Lantern Keeper"), target)
    reader = PdfReader(str(target))
    first = reader.pages[0].extract_text() or ""
    assert "The Lantern Keeper" in first
    assert "An Author" in first
    contents = reader.pages[1].extract_text() or ""
    assert "Contents" in contents
    assert "One" in contents and "Two" in contents
    body = reader.pages[2].extract_text() or ""
    assert "3" in body, "body pages carry a folio"


def test_pdf_records_provenance_on_the_colophon(tmp_path: Path) -> None:
    target = tmp_path / "book.pdf"
    render_pdf(
        _book(SAMPLES["Latin"]),
        target,
        metadata=PdfMetadata(
            target_language="French",
            source_language="English",
            model="claude-opus-5",
            source_filename="lantern.epub",
            source_format="epub",
            glossary=(("Mira", "Mira"),),
        ),
    )
    text = "".join(page.extract_text() or "" for page in PdfReader(str(target)).pages)
    assert "claude-opus-5" in text
    assert "lantern.epub" in text
    assert "English" in text and "French" in text


def test_pdf_of_a_single_untitled_chapter_still_renders(tmp_path: Path) -> None:
    book = Book(
        "Solo", None, None, (Chapter("c0", None, (Block("c0.b0", BlockKind.PARAGRAPH, "Hi."),)),)
    )
    report = render_pdf(book, tmp_path / "solo.pdf")
    assert report.pages >= 1


# --- text outputs ------------------------------------------------------------


def test_markdown_preserves_structure() -> None:
    markdown = to_markdown(_book("Body text."))
    assert markdown.startswith("# A Title")
    assert "## One" in markdown
    assert "> Body text." in markdown
    assert "```" in markdown
    assert "- Body text." in markdown


def test_html_is_escaped_and_directional() -> None:
    book = _book("Tom & Jerry <b>")
    html = to_html(book, rtl=True)
    assert 'dir="rtl"' in html
    assert "&amp;" in html and "&lt;b&gt;" in html
    assert "<b>" not in html.split("<style>")[0]
    assert "<blockquote>" in html and "<pre><code>" in html


def test_plain_text_uses_blank_line_paragraphs() -> None:
    text = to_plain_text(_book("Body text."))
    assert text.startswith("A Title")
    assert "* * *" in text


def test_all_text_outputs_are_written(tmp_path: Path) -> None:
    written = write_text_outputs(_book("Body."), tmp_path, "out", rtl=False)
    assert set(written) == {"markdown", "html", "text"}
    for path in written.values():
        assert path.is_file() and path.read_text(encoding="utf-8").strip()
