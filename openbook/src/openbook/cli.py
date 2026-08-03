"""Command-line interface: ``openbook serve | translate | inspect | languages``."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from openbook.config import load_settings
from openbook.errors import OpenBookError
from openbook.ingest import SUPPORTED_EXTENSIONS, load_book
from openbook.languages import catalog, resolve
from openbook.translate.anthropic_model import EFFORT_CHOICES, MODEL_CHOICES

_FORMAT_CHOICES = ("pdf", "markdown", "html", "text")


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="openbook",
        description="Translate any book into any language and typeset it as a PDF.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="run the web application")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    translate = subparsers.add_parser("translate", help="translate one book")
    translate.add_argument("input", help=f"book file ({', '.join(SUPPORTED_EXTENSIONS)})")
    translate.add_argument("--to", "-t", required=True, dest="target", help="target language")
    translate.add_argument("-o", "--output", help="output PDF path")
    translate.add_argument("--model", default=None, choices=[m for m, _ in MODEL_CHOICES])
    translate.add_argument("--effort", default=None, choices=list(EFFORT_CHOICES))
    translate.add_argument("--concurrency", type=int, default=None)
    translate.add_argument("--batch-chars", type=int, default=None)
    translate.add_argument("--font-dir", default=None)
    translate.add_argument(
        "--format",
        default="pdf",
        help=f"comma-separated outputs from {','.join(_FORMAT_CHOICES)}",
    )

    inspect = subparsers.add_parser("inspect", help="show what the parser found, translate nothing")
    inspect.add_argument("input")
    inspect.add_argument("--blocks", type=int, default=6, help="blocks to preview per chapter")

    subparsers.add_parser("languages", help="list the built-in languages")
    return parser


def _cmd_languages() -> int:
    """Print the built-in language list."""
    for language in catalog():
        rtl = "  (right-to-left)" if language.rtl else ""
        print(f"{language.code:<8} {language.name:<24} {language.endonym}{rtl}")
    print("\nAny other language name also works — the list is only a shortcut.")
    return 0


def _cmd_inspect(path: str, blocks: int) -> int:
    """Parse a book and describe its structure."""
    data = Path(path).read_bytes()
    book = load_book(data, Path(path).name)
    print(f"Title      : {book.title}")
    print(f"Author     : {book.author or '—'}")
    print(f"Format     : {book.source_format}")
    print(f"Chapters   : {len(book.chapters)}")
    print(f"Characters : {book.translatable_char_count:,} translatable of {book.char_count:,}")
    print(f"Fingerprint: {book.fingerprint()}")
    print()
    for chapter in book.chapters:
        print(f"— {chapter.title or '(untitled)'}  [{len(chapter.blocks)} blocks]")
        for block in chapter.blocks[:blocks]:
            snippet = block.text.replace("\n", " ⏎ ")[:96]
            print(f"    {block.kind.value:<10} {snippet}")
        if len(chapter.blocks) > blocks:
            print(f"    … {len(chapter.blocks) - blocks} more")
    return 0


async def _translate(args: argparse.Namespace) -> int:
    """Run a translation from the command line."""
    from openbook.render.pdf import PdfMetadata, render_pdf
    from openbook.render.text import to_html, to_markdown, to_plain_text
    from openbook.translate.anthropic_model import AnthropicChatModel
    from openbook.translate.pipeline import Progress, translate_book

    settings = load_settings()
    source = Path(args.input)
    if not source.is_file():
        print(f"openbook: no such file: {source}", file=sys.stderr)
        return 2

    formats = [f.strip() for f in args.format.split(",") if f.strip()]
    unknown = [f for f in formats if f not in _FORMAT_CHOICES]
    if unknown:
        print(f"openbook: unknown format(s): {', '.join(unknown)}", file=sys.stderr)
        return 2

    language = resolve(args.target)
    book = load_book(source.read_bytes(), source.name)
    print(
        f"{book.title} — {len(book.chapters)} chapters, "
        f"{book.translatable_char_count:,} characters → {language.name}",
        file=sys.stderr,
    )

    model = AnthropicChatModel(
        api_key=settings.api_key,
        model=args.model or settings.model,
        effort=args.effort or settings.effort,
    )

    last = [-1]

    def report(progress: Progress) -> None:
        percent = int(progress.fraction * 100)
        if percent != last[0]:
            last[0] = percent
            print(f"\r  {percent:3d}%  {progress.message[:70]:<70}", end="", file=sys.stderr)

    try:
        outcome = await translate_book(
            book,
            language,
            model,
            batch_chars=args.batch_chars or settings.batch_chars,
            concurrency=args.concurrency or settings.concurrency,
            progress=report,
        )
    finally:
        await model.aclose()
    print(file=sys.stderr)

    default_out = source.with_name(f"{source.stem}.{language.code}.pdf")
    pdf_path = Path(args.output) if args.output else default_out
    stem = pdf_path.with_suffix("")

    if outcome.segments_failed:
        print(
            f"  note: {outcome.segments_failed} of {outcome.segments_total} passages kept "
            "their original text",
            file=sys.stderr,
        )
    for error in outcome.errors[:3]:
        print(f"  note: {error}", file=sys.stderr)

    if "pdf" in formats:
        report_pdf = render_pdf(
            outcome.book,
            pdf_path,
            metadata=PdfMetadata(
                target_language=language.name,
                source_language=outcome.survey.source_language,
                model=outcome.model,
                source_format=book.source_format,
                source_filename=source.name,
                glossary=tuple((t.source, t.target) for t in outcome.survey.terms[:40]),
            ),
            font_dir=args.font_dir or settings.font_dir,
        )
        print(f"  {report_pdf.path}  ({report_pdf.pages} pages, {report_pdf.font_file})")
        for warning in report_pdf.warnings:
            print(f"  warning: {warning}", file=sys.stderr)
    for name, suffix, renderer in (
        ("markdown", ".md", to_markdown),
        ("text", ".txt", to_plain_text),
    ):
        if name in formats:
            path = stem.with_suffix(suffix)
            path.write_text(renderer(outcome.book), encoding="utf-8")
            print(f"  {path}")
    if "html" in formats:
        path = stem.with_suffix(".html")
        path.write_text(to_html(outcome.book, rtl=language.rtl), encoding="utf-8")
        print(f"  {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point for the ``openbook`` command.

    Args:
        argv: Argument list; defaults to ``sys.argv[1:]``.

    Returns:
        A process exit code.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.command == "languages":
            return _cmd_languages()
        if args.command == "inspect":
            return _cmd_inspect(args.input, args.blocks)
        if args.command == "serve":
            from openbook.web.app import serve

            settings = load_settings()
            if not settings.has_api_key:
                print(
                    "openbook: warning: ANTHROPIC_API_KEY is not set; translations will fail.",
                    file=sys.stderr,
                )
            print(f"OpenBook on http://{args.host}:{args.port}", file=sys.stderr)
            serve(args.host, args.port)
            return 0
        if args.command == "translate":
            return asyncio.run(_translate(args))
    except OpenBookError as exc:
        print(f"openbook: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:  # pragma: no cover - interactive
        print("\nopenbook: interrupted", file=sys.stderr)
        return 130
    return 2


if __name__ == "__main__":  # pragma: no cover - script entry
    raise SystemExit(main())
