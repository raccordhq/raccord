"""Rendering a translated book into deliverable files."""

from __future__ import annotations

from openbook.render.text import to_html, to_markdown, to_plain_text, write_text_outputs

__all__ = [
    "PdfMetadata",
    "RenderReport",
    "render_pdf",
    "to_html",
    "to_markdown",
    "to_plain_text",
    "write_text_outputs",
]


def __getattr__(name: str) -> object:
    """Import the PDF renderer lazily so ReportLab is only loaded when needed."""
    if name in ("render_pdf", "RenderReport", "PdfMetadata"):
        from openbook.render import pdf

        return getattr(pdf, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
