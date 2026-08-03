"""Split a book into translation-sized batches and put it back together.

Translation quality depends heavily on what the model sees at once. Batches are
built so that they never straddle a chapter boundary, never split a paragraph
unless the paragraph alone exceeds the budget, and always carry a little
surrounding source text as read-only context.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from openbook.models import Block, BlockKind, Book, Chapter

BOOK_TITLE_ID = "#book.title"
"""Segment id used for the book's own title."""

CHAPTER_TITLE_SUFFIX = "#title"
"""Suffix appended to a chapter id to form its title segment id."""

DEFAULT_BATCH_CHARS = 3500
"""Default number of source characters per request to the model."""

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…。！？；;])[\s　]+")
_CONTEXT_CHARS = 320


@dataclass(frozen=True, slots=True)
class Segment:
    """One unit of text handed to the translation engine.

    Attributes:
        key: Unique identifier for this segment across the whole book.
        block_id: Identifier of the block the segment came from.
        kind: Structural role, so the prompt can say "this is a heading".
        text: Source text.
        part: Zero-based index when a long block was split.
        parts: Total number of pieces the block was split into.
    """

    key: str
    block_id: str
    kind: BlockKind
    text: str
    part: int = 0
    parts: int = 1


@dataclass(frozen=True, slots=True)
class Batch:
    """A group of segments translated in a single model call.

    Attributes:
        index: Zero-based position of the batch in the book.
        chapter_title: Title of the chapter the batch belongs to, for context.
        segments: The segments to translate, in order.
        context_before: Trailing source text preceding the batch.
        context_after: Leading source text following the batch.
    """

    index: int
    chapter_title: str | None
    segments: tuple[Segment, ...]
    context_before: str
    context_after: str

    @property
    def char_count(self) -> int:
        """Total source characters in the batch."""
        return sum(len(s.text) for s in self.segments)


def split_sentences(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into chunks of at most ``max_chars`` characters.

    Sentence boundaries are preferred; a single sentence longer than the budget
    is split on whitespace, and a run with no whitespace at all is split hard.

    Args:
        text: Text to split.
        max_chars: Maximum size of each chunk. Values below 1 are treated as 1.

    Returns:
        The chunks, in order. Joining them with a single space reconstructs the
        input up to whitespace normalisation.
    """
    max_chars = max(1, max_chars)
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    for sentence in _SENTENCE_SPLIT_RE.split(text):
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            pieces.append(sentence)
            continue
        words = sentence.split(" ")
        current = ""
        for word in words:
            candidate = f"{current} {word}".strip() if current else word
            if len(candidate) > max_chars and current:
                pieces.append(current)
                current = word
            else:
                current = candidate
            while len(current) > max_chars:
                pieces.append(current[:max_chars])
                current = current[max_chars:]
        if current:
            pieces.append(current)

    chunks: list[str] = []
    buffer = ""
    for piece in pieces:
        candidate = f"{buffer} {piece}".strip() if buffer else piece
        if len(candidate) > max_chars and buffer:
            chunks.append(buffer)
            buffer = piece
        else:
            buffer = candidate
    if buffer:
        chunks.append(buffer)
    return chunks or [text]


def _segments_for_block(block: Block, max_chars: int) -> list[Segment]:
    """Build the segments a single block contributes."""
    if not block.kind.translatable or not block.text.strip():
        return []
    if block.kind.preserves_line_breaks or len(block.text) <= max_chars:
        return [Segment(key=block.id, block_id=block.id, kind=block.kind, text=block.text)]
    chunks = split_sentences(block.text, max_chars)
    return [
        Segment(
            key=f"{block.id}/{index}",
            block_id=block.id,
            kind=block.kind,
            text=chunk,
            part=index,
            parts=len(chunks),
        )
        for index, chunk in enumerate(chunks)
    ]


def plan_segments(book: Book, max_chars: int = DEFAULT_BATCH_CHARS) -> list[Segment]:
    """List every segment in the book, including titles, in reading order.

    Args:
        book: The source book.
        max_chars: Maximum characters per segment.

    Returns:
        All segments the translator must produce.
    """
    segments: list[Segment] = [
        Segment(
            key=BOOK_TITLE_ID,
            block_id=BOOK_TITLE_ID,
            kind=BlockKind.HEADING,
            text=book.title,
        )
    ]
    for chapter in book.chapters:
        if chapter.title:
            key = f"{chapter.id}{CHAPTER_TITLE_SUFFIX}"
            segments.append(
                Segment(key=key, block_id=key, kind=BlockKind.HEADING, text=chapter.title)
            )
        for block in chapter.blocks:
            segments.extend(_segments_for_block(block, max_chars))
    return segments


def plan_batches(book: Book, max_chars: int = DEFAULT_BATCH_CHARS) -> list[Batch]:
    """Group the book's segments into model-sized batches.

    Args:
        book: The source book.
        max_chars: Approximate source-character budget per batch.

    Returns:
        Batches in reading order. Batches never span two chapters.
    """
    max_chars = max(200, max_chars)
    grouped: list[tuple[str | None, list[Segment]]] = []

    title_segment = Segment(
        key=BOOK_TITLE_ID, block_id=BOOK_TITLE_ID, kind=BlockKind.HEADING, text=book.title
    )
    grouped.append((None, [title_segment]))

    for chapter in book.chapters:
        chapter_segments: list[Segment] = []
        if chapter.title:
            key = f"{chapter.id}{CHAPTER_TITLE_SUFFIX}"
            chapter_segments.append(
                Segment(key=key, block_id=key, kind=BlockKind.HEADING, text=chapter.title)
            )
        for block in chapter.blocks:
            chapter_segments.extend(_segments_for_block(block, max_chars))
        if not chapter_segments:
            continue
        current: list[Segment] = []
        size = 0
        for segment in chapter_segments:
            if current and size + len(segment.text) > max_chars:
                grouped.append((chapter.title, current))
                current = []
                size = 0
            current.append(segment)
            size += len(segment.text)
        if current:
            grouped.append((chapter.title, current))

    batches: list[Batch] = []
    for index, (chapter_title, segments) in enumerate(grouped):
        before = ""
        if index > 0:
            previous = grouped[index - 1][1]
            before = previous[-1].text[-_CONTEXT_CHARS:] if previous else ""
        after = ""
        if index + 1 < len(grouped):
            following = grouped[index + 1][1]
            after = following[0].text[:_CONTEXT_CHARS] if following else ""
        batches.append(
            Batch(
                index=index,
                chapter_title=chapter_title,
                segments=tuple(segments),
                context_before=before,
                context_after=after,
            )
        )
    return batches


def apply_translations(book: Book, translations: dict[str, str]) -> Book:
    """Rebuild ``book`` with translated text substituted in.

    Segments that have no translation keep their source text, so a partial
    result is still a readable book.

    Args:
        book: The source book.
        translations: Mapping of segment key to translated text.

    Returns:
        A new :class:`~openbook.models.Book` carrying the translation.
    """
    title = translations.get(BOOK_TITLE_ID, book.title).strip() or book.title
    chapters: list[Chapter] = []
    for chapter in book.chapters:
        new_title = chapter.title
        if chapter.title:
            new_title = (
                translations.get(f"{chapter.id}{CHAPTER_TITLE_SUFFIX}", chapter.title).strip()
                or chapter.title
            )
        blocks: list[Block] = []
        for block in chapter.blocks:
            if not block.kind.translatable or not block.text.strip():
                blocks.append(block)
                continue
            if block.id in translations:
                blocks.append(block.with_text(translations[block.id]))
                continue
            parts: list[str] = []
            index = 0
            while f"{block.id}/{index}" in translations:
                parts.append(translations[f"{block.id}/{index}"])
                index += 1
            blocks.append(block.with_text(" ".join(parts)) if parts else block)
        chapters.append(Chapter(id=chapter.id, title=new_title, blocks=tuple(blocks)))
    return Book(
        title=title,
        author=book.author,
        language=book.language,
        chapters=tuple(chapters),
        source_format=book.source_format,
    )
