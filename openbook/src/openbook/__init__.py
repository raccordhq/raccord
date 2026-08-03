"""OpenBook — translate any book into any language and typeset it as a PDF.

The public surface is small and stable:

- :func:`openbook.ingest.load_book` parses any supported file into a
  :class:`openbook.models.Book`.
- :func:`openbook.translate.translate_book` translates it.
- :func:`openbook.render.render_pdf` typesets the result.
- :func:`openbook.web.create_app` serves all three over HTTP.
"""

from __future__ import annotations

from openbook.errors import (
    EmptyBookError,
    OpenBookError,
    RenderError,
    TranslationError,
    UnsupportedFormatError,
)
from openbook.ingest import SUPPORTED_EXTENSIONS, load_book
from openbook.languages import Language, catalog, resolve
from openbook.models import Block, BlockKind, Book, Chapter

__version__ = "0.1.0"

__all__ = [
    "SUPPORTED_EXTENSIONS",
    "Block",
    "BlockKind",
    "Book",
    "Chapter",
    "EmptyBookError",
    "Language",
    "OpenBookError",
    "RenderError",
    "TranslationError",
    "UnsupportedFormatError",
    "__version__",
    "catalog",
    "load_book",
    "resolve",
]
