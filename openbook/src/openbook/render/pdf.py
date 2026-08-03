"""Typeset a translated book as a PDF.

The output is meant to read like a book rather than a text dump: a title page, a
table of contents, chapter openings, running heads and folios. Everything the
renderer needs to know about the target language — which font can draw it, which
way it runs, how to break its lines — is derived from the translated text
itself, not from the language name.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
)
from reportlab.platypus.tableofcontents import TableOfContents

from openbook.errors import RenderError
from openbook.models import Block, BlockKind, Book
from openbook.render import fonts as font_module
from openbook.render.shaping import prepare, prepare_lines, shape

PAGE_MARGIN = 54.0
"""Page margin in points (0.75 inch)."""


@dataclass(slots=True)
class RenderReport:
    """What the renderer produced.

    Attributes:
        path: Where the PDF was written.
        pages: Number of pages.
        font_family: Family the body text was set in.
        font_file: File name of the regular face.
        script: Dominant script detected in the translation.
        coverage: Fraction of the text's characters the font can draw.
        warnings: Anything the reader should know about the output.
    """

    path: Path
    pages: int
    font_family: str
    font_file: str
    script: str
    coverage: float
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PdfMetadata:
    """Provenance printed on the colophon page.

    Attributes:
        target_language: Language the book was translated into.
        source_language: Language it was translated from, if detected.
        model: Identifier of the translation engine.
        source_format: Format the book was read from.
        source_filename: Name of the uploaded file.
        glossary: ``(source, target)`` pairs printed as a terminology note.
        notes: Extra colophon lines.
    """

    target_language: str = ""
    source_language: str = ""
    model: str = ""
    source_format: str = ""
    source_filename: str = ""
    glossary: tuple[tuple[str, str], ...] = ()
    notes: tuple[str, ...] = ()


class ChapterHeading(Paragraph):  # type: ignore[misc]
    """A chapter title that also feeds the table of contents and running heads.

    Attributes:
        running_title: The plain, already-shaped title to draw in the header.
    """

    def __init__(self, markup: str, style: ParagraphStyle, running_title: str) -> None:
        """Create the heading.

        Args:
            markup: Escaped, shaped markup for the visible heading.
            style: Paragraph style to set it in.
            running_title: Plain shaped text for the running head and TOC.
        """
        super().__init__(markup, style)
        self.running_title = running_title


@dataclass(slots=True)
class _RunningState:
    """Mutable state shared between the story and the page decorator."""

    title: str
    chapter: str = ""


class _BookTemplate(BaseDocTemplate):  # type: ignore[misc]
    """Document template that routes chapter headings to the TOC and headers."""

    running: _RunningState

    def afterFlowable(self, flowable: Any) -> None:  # noqa: N802 - ReportLab hook
        """Record each chapter heading as it is laid out.

        Args:
            flowable: The flowable ReportLab has just placed.
        """
        if isinstance(flowable, ChapterHeading):
            self.running.chapter = flowable.running_title
            self.notify("TOCEntry", (0, flowable.running_title, self.page))


def _decorator(state: _RunningState, family: str, size: float) -> Any:
    """Build the per-page callback that draws running heads and folios."""
    width, height = A4

    def draw(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(family, max(6.0, size - 2.5))
        canvas.setFillGray(0.4)
        heading = (state.chapter if doc.page % 2 == 0 else state.title) or state.title
        if len(heading) > 76:
            heading = heading[:73] + "…"
        top = height - PAGE_MARGIN + 16
        if doc.page % 2 == 0:
            canvas.drawString(PAGE_MARGIN, top, heading)
        else:
            canvas.drawRightString(width - PAGE_MARGIN, top, heading)
        canvas.drawCentredString(width / 2.0, PAGE_MARGIN - 20, str(doc.page))
        canvas.restoreState()

    return draw


def _build_styles(family: str, size: float, *, rtl: bool, cjk: bool) -> dict[str, ParagraphStyle]:
    """Assemble the paragraph styles for one document."""
    leading = size * (1.75 if cjk else 1.45)
    body_align = TA_RIGHT if rtl else TA_JUSTIFY
    flush = TA_RIGHT if rtl else TA_LEFT

    def make(name: str, **kwargs: Any) -> ParagraphStyle:
        base: dict[str, Any] = {
            "fontName": family,
            "fontSize": size,
            "leading": leading,
            "alignment": body_align,
        }
        if cjk:
            base["wordWrap"] = "CJK"
        base.update(kwargs)
        return ParagraphStyle(name, **base)

    indent = size * 1.6
    return {
        "body_first": make("body_first", firstLineIndent=0),
        "body": make("body", firstLineIndent=indent),
        "heading": make(
            "heading",
            fontName=f"{family}-Bold",
            fontSize=size * 1.15,
            leading=leading * 1.15,
            spaceBefore=leading,
            spaceAfter=leading * 0.4,
            alignment=flush,
        ),
        "quote": make(
            "quote",
            leftIndent=size * 2,
            rightIndent=size * 2,
            fontSize=size - 0.5,
            spaceBefore=leading * 0.5,
            spaceAfter=leading * 0.5,
        ),
        "verse": make(
            "verse",
            leftIndent=0 if rtl else size * 2.5,
            rightIndent=size * 2.5 if rtl else 0,
            alignment=flush,
            spaceBefore=leading * 0.5,
            spaceAfter=leading * 0.5,
        ),
        "list": make(
            "list",
            leftIndent=size * 1.8,
            bulletIndent=size * 0.6,
            spaceAfter=leading * 0.25,
            alignment=flush,
        ),
        "code": make(
            "code",
            fontSize=size - 1.5,
            leading=(size - 1.5) * 1.35,
            leftIndent=size * 1.8,
            alignment=TA_LEFT,
            spaceBefore=leading * 0.4,
            spaceAfter=leading * 0.4,
        ),
        "separator": make(
            "separator", alignment=TA_CENTER, spaceBefore=leading, spaceAfter=leading
        ),
        "chapter": make(
            "chapter",
            fontName=f"{family}-Bold",
            fontSize=size * 1.9,
            leading=size * 2.3,
            alignment=flush,
            spaceAfter=leading * 1.6,
        ),
        "book_title": make(
            "book_title",
            fontName=f"{family}-Bold",
            fontSize=size * 2.5,
            leading=size * 3.0,
            alignment=TA_CENTER,
        ),
        "book_author": make(
            "book_author", fontSize=size * 1.3, leading=size * 1.7, alignment=TA_CENTER
        ),
        "cover_note": make(
            "cover_note", fontSize=size - 1, leading=size * 1.4, alignment=TA_CENTER
        ),
        "colophon": make(
            "colophon",
            fontSize=size - 1.5,
            leading=(size - 1.5) * 1.5,
            alignment=TA_LEFT,
            firstLineIndent=0,
        ),
        "toc": make(
            "toc",
            alignment=flush,
            firstLineIndent=0,
            leftIndent=0,
            rightIndent=0,
            spaceAfter=leading * 0.3,
        ),
    }


def _block_flowable(
    block: Block, styles: dict[str, ParagraphStyle], *, rtl: bool, first: bool
) -> Any | None:
    """Turn one block into a flowable, or ``None`` when it should be skipped."""
    if block.kind is BlockKind.SEPARATOR:
        return Paragraph("* * *", styles["separator"])
    if not block.text.strip():
        return None
    if block.kind is BlockKind.HEADING:
        return Paragraph(prepare(block.text, rtl=rtl), styles["heading"])
    if block.kind is BlockKind.QUOTE:
        return Paragraph(prepare(block.text, rtl=rtl), styles["quote"])
    if block.kind is BlockKind.VERSE:
        return Paragraph(prepare_lines(block.text, rtl=rtl), styles["verse"])
    if block.kind is BlockKind.CODE:
        return Paragraph(prepare_lines(block.text, rtl=False), styles["code"])
    if block.kind is BlockKind.LIST_ITEM:
        return Paragraph(prepare(block.text, rtl=rtl), styles["list"], bulletText="•")
    return Paragraph(prepare(block.text, rtl=rtl), styles["body_first" if first else "body"])


def _colophon(
    meta: PdfMetadata,
    choice: font_module.FontChoice,
    styles: dict[str, ParagraphStyle],
    *,
    rtl: bool,
) -> list[Any]:
    """Build the closing page describing how the translation was made."""
    lines: list[str] = []
    if meta.source_filename:
        lines.append(f"Source file: {meta.source_filename} ({meta.source_format or 'unknown'})")
    if meta.source_language and meta.target_language:
        lines.append(f"Translated from {meta.source_language} into {meta.target_language}")
    elif meta.target_language:
        lines.append(f"Translated into {meta.target_language}")
    if meta.model:
        lines.append(f"Translation engine: {meta.model}")
    lines.append(f"Typeset in {choice.regular.path.stem} ({choice.script} script)")
    lines.extend(meta.notes)

    out: list[Any] = [Paragraph(prepare(line, rtl=False), styles["colophon"]) for line in lines]
    if meta.glossary:
        out.append(Spacer(1, 12))
        out.append(Paragraph("Fixed terminology used throughout:", styles["colophon"]))
        for source, target in meta.glossary[:40]:
            out.append(
                Paragraph(
                    f"{prepare(source, rtl=False)} &#8594; {prepare(target, rtl=rtl)}",
                    styles["colophon"],
                )
            )
    return out


def render_pdf(
    book: Book,
    path: str | Path,
    *,
    metadata: PdfMetadata | None = None,
    font_dir: str | None = None,
    base_font_size: float = 10.5,
) -> RenderReport:
    """Typeset ``book`` into a PDF file.

    Args:
        book: The translated book.
        path: Destination file path; parent directories are created.
        metadata: Provenance for the colophon page.
        font_dir: Extra directory to search for fonts.
        base_font_size: Body text size in points.

    Returns:
        A :class:`RenderReport` describing the output.

    Raises:
        RenderError: If no usable font exists, or ReportLab could not build the
            document.
    """
    meta = metadata or PdfMetadata()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    texts = [book.title, book.author or "", meta.target_language]
    for chapter in book.chapters:
        texts.append(chapter.title or "")
        texts.extend(block.text for block in chapter.blocks)
    choice = font_module.resolve_font(font_module.sample_characters(texts), extra_dir=font_dir)
    family = font_module.register(choice)

    rtl = choice.rtl
    styles = _build_styles(family, base_font_size, rtl=rtl, cjk=choice.cjk_wrap)
    state = _RunningState(title=shape(book.title, rtl=rtl))

    width, height = A4
    body_frame = Frame(
        PAGE_MARGIN,
        PAGE_MARGIN,
        width - 2 * PAGE_MARGIN,
        height - 2 * PAGE_MARGIN - 10,
        id="body",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    cover_frame = Frame(
        PAGE_MARGIN,
        PAGE_MARGIN,
        width - 2 * PAGE_MARGIN,
        height - 2 * PAGE_MARGIN,
        id="cover",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )

    doc = _BookTemplate(
        str(destination),
        pagesize=A4,
        title=book.title,
        author=book.author or "",
        subject=f"Translated into {meta.target_language}" if meta.target_language else "",
        creator="OpenBook",
        leftMargin=PAGE_MARGIN,
        rightMargin=PAGE_MARGIN,
        topMargin=PAGE_MARGIN,
        bottomMargin=PAGE_MARGIN,
    )
    doc.running = state
    doc.addPageTemplates(
        [
            PageTemplate(id="cover", frames=[cover_frame]),
            PageTemplate(
                id="body", frames=[body_frame], onPage=_decorator(state, family, base_font_size)
            ),
        ]
    )

    story: list[Any] = [NextPageTemplate("body"), Spacer(1, height * 0.2)]
    story.append(Paragraph(prepare(book.title, rtl=rtl), styles["book_title"]))
    if book.author:
        story.append(Spacer(1, 14))
        story.append(Paragraph(prepare(book.author, rtl=rtl), styles["book_author"]))
    if meta.target_language:
        note = (
            f"Translated from {meta.source_language} into {meta.target_language}"
            if meta.source_language
            else f"Translated into {meta.target_language}"
        )
        story.append(Spacer(1, 34))
        story.append(Paragraph(prepare(note, rtl=False), styles["cover_note"]))
    story.append(PageBreak())

    if sum(1 for c in book.chapters if c.title) >= 2:
        toc = TableOfContents()
        toc.levelStyles = [styles["toc"]]
        story.append(Paragraph("Contents", styles["heading"]))
        story.append(Spacer(1, 10))
        story.append(toc)
        story.append(PageBreak())

    for index, chapter in enumerate(book.chapters):
        if index > 0:
            story.append(PageBreak())
        if chapter.title:
            story.append(
                ChapterHeading(
                    prepare(chapter.title, rtl=rtl),
                    styles["chapter"],
                    shape(chapter.title, rtl=rtl),
                )
            )
        first = True
        for block in chapter.blocks:
            flowable = _block_flowable(block, styles, rtl=rtl, first=first)
            if flowable is None:
                continue
            story.append(flowable)
            if block.kind is BlockKind.PARAGRAPH:
                first = False

    colophon = _colophon(meta, choice, styles, rtl=rtl)
    if colophon:
        story.append(PageBreak())
        story.append(Paragraph("About this translation", styles["heading"]))
        story.append(Spacer(1, 8))
        story.extend(colophon)

    try:
        doc.multiBuild(story)
    except Exception as exc:
        raise RenderError(f"Could not typeset the PDF: {exc}") from exc

    warnings: list[str] = []
    if choice.coverage < 0.999 and choice.missing:
        sample = "".join(choice.missing[:12])
        warnings.append(
            f"{choice.regular.path.name} cannot draw every character in this translation "
            f"(for example: {sample}). Install a fuller font such as Noto and point "
            f"OPENBOOK_FONT_DIR at it for a cleaner PDF."
        )
    return RenderReport(
        path=destination,
        pages=doc.page,
        font_family=choice.family,
        font_file=choice.regular.path.name,
        script=choice.script,
        coverage=choice.coverage,
        warnings=warnings,
    )
