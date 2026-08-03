"""Core document model.

Every input format is normalised into the same :class:`Book` structure before it
is translated, and the translated :class:`Book` is what the PDF renderer
typesets. Keeping one structural model in the middle is what lets OpenBook
accept "any book" and emit a faithfully laid out translation: headings stay
headings, verse keeps its line breaks, and code blocks are never translated.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace
from enum import Enum


class BlockKind(str, Enum):
    """The structural role of a run of text inside a chapter."""

    HEADING = "heading"
    """A section heading below the chapter title."""

    PARAGRAPH = "paragraph"
    """Ordinary flowing prose."""

    QUOTE = "quote"
    """Block quotation, rendered indented."""

    VERSE = "verse"
    """Poetry or song lyrics; internal line breaks are significant."""

    LIST_ITEM = "list_item"
    """A single bullet or numbered item."""

    CODE = "code"
    """Preformatted text that must be copied through untranslated."""

    SEPARATOR = "separator"
    """A scene break. Carries no text."""

    @property
    def translatable(self) -> bool:
        """Whether text of this kind should be sent to the translation engine."""
        return self not in (BlockKind.CODE, BlockKind.SEPARATOR)

    @property
    def preserves_line_breaks(self) -> bool:
        """Whether newlines inside the block are meaningful and must survive."""
        return self in (BlockKind.VERSE, BlockKind.CODE)


@dataclass(frozen=True, slots=True)
class Block:
    """An atomic unit of text.

    Attributes:
        id: Stable identifier, unique within the book. Used to match a
            translated block back to its source.
        kind: Structural role of the block.
        text: The block's text. Empty for :attr:`BlockKind.SEPARATOR`.
        level: Heading depth (1 = highest). Only meaningful for headings.
    """

    id: str
    kind: BlockKind
    text: str
    level: int = 0

    def with_text(self, text: str) -> Block:
        """Return a copy of this block carrying ``text`` instead.

        Args:
            text: Replacement text, typically the translation.

        Returns:
            A new :class:`Block` with the same identity and structure.
        """
        return replace(self, text=text)


@dataclass(frozen=True, slots=True)
class Chapter:
    """A top-level division of a book.

    Attributes:
        id: Stable identifier, unique within the book.
        title: Chapter title, if the source declared one.
        blocks: Ordered content of the chapter.
    """

    id: str
    title: str | None
    blocks: tuple[Block, ...]

    @property
    def char_count(self) -> int:
        """Total number of characters across the chapter's blocks."""
        return sum(len(b.text) for b in self.blocks)


@dataclass(frozen=True, slots=True)
class Book:
    """A whole book, normalised away from its original file format.

    Attributes:
        title: Book title. Falls back to the uploaded file name.
        author: Author, when the source declared one.
        language: BCP-47-ish tag or language name for the text as it stands.
        chapters: Ordered chapters.
        source_format: Short name of the format this book was read from.
    """

    title: str
    author: str | None
    language: str | None
    chapters: tuple[Chapter, ...]
    source_format: str = "unknown"

    @property
    def blocks(self) -> tuple[Block, ...]:
        """Every block in the book, in reading order."""
        return tuple(b for ch in self.chapters for b in ch.blocks)

    @property
    def char_count(self) -> int:
        """Total number of characters of body text in the book."""
        return sum(ch.char_count for ch in self.chapters)

    @property
    def translatable_char_count(self) -> int:
        """Characters that will actually be sent to the translation engine."""
        return sum(len(b.text) for b in self.blocks if b.kind.translatable and b.text.strip())

    def fingerprint(self) -> str:
        """Return a stable content hash of the book.

        Two structurally identical books produce the same fingerprint, which
        makes translation runs cacheable and reproducible.

        Returns:
            A 16-character hex digest.
        """
        digest = hashlib.sha256()
        digest.update(self.title.encode("utf-8"))
        digest.update(b"\0")
        digest.update((self.author or "").encode("utf-8"))
        for chapter in self.chapters:
            digest.update(b"\1")
            digest.update((chapter.title or "").encode("utf-8"))
            for block in chapter.blocks:
                digest.update(b"\2")
                digest.update(block.kind.value.encode("utf-8"))
                digest.update(str(block.level).encode("utf-8"))
                digest.update(block.text.encode("utf-8"))
        return digest.hexdigest()[:16]


@dataclass(slots=True)
class BookBuilder:
    """Incrementally assembles a :class:`Book` while a parser walks a file.

    The builder owns block and chapter identifier allocation so that every
    parser produces the same identifier scheme (``c3``, ``c3.b12``), and it
    drops empty blocks and empty chapters as it goes.
    """

    title: str
    author: str | None = None
    language: str | None = None
    source_format: str = "unknown"
    _chapters: list[Chapter] = field(default_factory=list)
    _current_title: str | None = None
    _current_blocks: list[Block] = field(default_factory=list)
    _open: bool = False

    def start_chapter(self, title: str | None = None) -> None:
        """Close any open chapter and begin a new one.

        Args:
            title: Title of the new chapter, if known.
        """
        self.flush_chapter()
        self._current_title = _clean(title) if title else None
        self._current_blocks = []
        self._open = True

    def add(self, kind: BlockKind, text: str, level: int = 0) -> None:
        """Append a block to the open chapter, starting one if needed.

        Blocks whose text is blank are discarded, except separators which carry
        no text by design.

        Args:
            kind: Structural role of the block.
            text: Raw text; whitespace is normalised.
            level: Heading depth, for headings.
        """
        if not self._open:
            self.start_chapter(None)
        cleaned = _clean_block(kind, text)
        if not cleaned and kind is not BlockKind.SEPARATOR:
            return
        index = len(self._current_blocks)
        block_id = f"c{len(self._chapters)}.b{index}"
        self._current_blocks.append(Block(id=block_id, kind=kind, text=cleaned, level=level))

    def flush_chapter(self) -> None:
        """Finish the open chapter, discarding it if it has no content."""
        if not self._open:
            return
        self._open = False
        has_text = any(b.text.strip() for b in self._current_blocks)
        if not has_text and not self._current_title:
            self._current_blocks = []
            self._current_title = None
            return
        self._chapters.append(
            Chapter(
                id=f"c{len(self._chapters)}",
                title=self._current_title,
                blocks=tuple(self._current_blocks),
            )
        )
        self._current_blocks = []
        self._current_title = None

    def build(self) -> Book:
        """Close the builder and return the finished book.

        Returns:
            The assembled :class:`Book`.
        """
        self.flush_chapter()
        return Book(
            title=_clean(self.title) or "Untitled",
            author=_clean(self.author) if self.author else None,
            language=self.language,
            chapters=tuple(self._chapters),
            source_format=self.source_format,
        )


def _clean(text: str | None) -> str:
    """Collapse whitespace in a short string such as a title."""
    if not text:
        return ""
    return " ".join(text.split())


def _clean_block(kind: BlockKind, text: str) -> str:
    """Normalise a block's whitespace according to its kind."""
    if kind is BlockKind.SEPARATOR:
        return ""
    if kind.preserves_line_breaks:
        lines = [line.rstrip() for line in text.replace("\r\n", "\n").split("\n")]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        return "\n".join(lines)
    return _clean(text)
