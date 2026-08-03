"""Exception hierarchy for OpenBook."""

from __future__ import annotations


class OpenBookError(Exception):
    """Base class for every error raised by OpenBook."""


class UnsupportedFormatError(OpenBookError):
    """Raised when an uploaded file is not a book format OpenBook can read."""


class EmptyBookError(OpenBookError):
    """Raised when a file parsed successfully but contained no readable text."""


class TranslationError(OpenBookError):
    """Raised when the translation engine could not produce a usable result."""


class RenderError(OpenBookError):
    """Raised when the translated book could not be typeset into a PDF."""
