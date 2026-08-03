"""Prompt construction for the translation passes.

Two things make the difference between a rough machine translation and one that
reads like a book: the model must see enough surrounding context to resolve
pronouns and register, and it must be held to a fixed terminology for names and
invented words across hundreds of separate requests. Both are handled here.
"""

from __future__ import annotations

from openbook.models import BlockKind
from openbook.segment import Batch

TASK_SURVEY = "OPENBOOK_TASK: SURVEY"
"""Marker identifying the survey pass, used by the fake engine in tests."""

TASK_TRANSLATE = "OPENBOOK_TASK: TRANSLATE"
"""Marker identifying the translation pass."""

SEGMENT_OPEN = "[[{index}]]"
"""Delimiter the model must emit before each translated segment."""

_KIND_HINTS = {
    BlockKind.HEADING: "a heading — keep it short and title-like",
    BlockKind.PARAGRAPH: "a prose paragraph",
    BlockKind.QUOTE: "a block quotation",
    BlockKind.VERSE: "verse — preserve the line breaks exactly, one output line per input line",
    BlockKind.LIST_ITEM: "a list item",
}


def survey_system() -> str:
    """Return the system prompt for the survey pass.

    Returns:
        Instructions asking the model to identify the source language and
        extract the terminology that must stay consistent.
    """
    return (
        f"{TASK_SURVEY}\n"
        "You are a literary translator preparing to translate a complete book. "
        "Before translating, you survey the text and produce a style sheet.\n\n"
        "Return ONLY a JSON object, with no prose and no code fences, shaped like:\n"
        "{\n"
        '  "source_language": "English",\n'
        '  "register": "one sentence on tone, period and narrative voice",\n'
        '  "terms": [{"source": "Ringwraith", "target": "Spectre de l\'Anneau", '
        '"note": "invented term"}]\n'
        "}\n\n"
        "Rules for `terms`:\n"
        "- Include proper nouns, invented words, honorifics, titles of address, "
        "recurring epithets and any phrase whose translation must not drift.\n"
        "- Give the single translation you will use everywhere in the book.\n"
        "- Keep real personal names in their original form unless the target "
        "language uses a different script, in which case transliterate them.\n"
        "- At most 60 entries, ordered by importance."
    )


def survey_prompt(title: str, author: str | None, excerpts: list[str], target_name: str) -> str:
    """Build the user turn for the survey pass.

    Args:
        title: Book title.
        author: Author, if known.
        excerpts: Representative passages sampled from across the book.
        target_name: Name of the target language.

    Returns:
        The prompt text.
    """
    header = [f"Book title: {title}"]
    if author:
        header.append(f"Author: {author}")
    header.append(f"Target language: {target_name}")
    body = "\n\n---\n\n".join(excerpts)
    return "\n".join(header) + "\n\nExcerpts sampled from across the book:\n\n" + body


def translate_system(target_name: str, style: str, glossary: str) -> str:
    """Return the system prompt for the translation pass.

    Args:
        target_name: Name of the target language, as the user asked for it.
        style: One-line description of the book's register, from the survey.
        glossary: Rendered glossary lines, or an empty string.

    Returns:
        The system prompt.
    """
    parts = [
        f"{TASK_TRANSLATE}",
        f"You are an expert literary translator translating a book into {target_name}.",
        "",
        "Translate for a reader of the target language who will never see the "
        "original. Aim for accuracy of meaning first, then naturalness. Preserve "
        "the author's register, imagery, humour and rhythm. Do not summarise, "
        "expand, censor, modernise or explain. Do not add translator's notes. "
        "Convert idioms into the closest idiom of the target language rather "
        "than translating them word for word. Keep numbers, measurements and "
        "proper nouns faithful.",
    ]
    if style:
        parts += ["", f"Register of this book: {style}"]
    if glossary:
        parts += [
            "",
            "Fixed terminology — use these renderings every single time:",
            glossary,
        ]
    parts += [
        "",
        "OUTPUT FORMAT — this is mechanical and must be exact:",
        "For each numbered input segment, emit a line containing only its marker "
        "(for example `[[3]]`), then the translated text of that segment on the "
        "following lines.",
        "Emit every marker from 1 to N, in order, exactly once.",
        "Translate each segment on its own; never merge two segments and never "
        "split one into two markers.",
        "Output nothing else: no preamble, no commentary, no markers of your own.",
        "If a segment is a proper name or a number that needs no change, repeat it unchanged.",
    ]
    return "\n".join(parts)


def translate_prompt(batch: Batch, target_name: str) -> str:
    """Build the user turn for one batch of segments.

    Args:
        batch: The batch to translate.
        target_name: Name of the target language.

    Returns:
        The prompt text, including read-only context and the numbered segments.
    """
    lines: list[str] = []
    if batch.chapter_title:
        lines.append(f"Current chapter: {batch.chapter_title}")
    if batch.context_before:
        lines.append(
            "Context — the source text immediately BEFORE this batch. "
            "Do not translate it; use it only to stay consistent:\n"
            f"<<<{batch.context_before}>>>"
        )
    if batch.context_after:
        lines.append(
            "Context — the source text immediately AFTER this batch. "
            "Do not translate it:\n"
            f"<<<{batch.context_after}>>>"
        )

    lines.append(f"Translate the following {len(batch.segments)} segment(s) into {target_name}.")
    for position, segment in enumerate(batch.segments, start=1):
        hint = _KIND_HINTS.get(segment.kind, "a prose paragraph")
        if segment.parts > 1:
            hint += (
                f" — piece {segment.part + 1} of {segment.parts} of a longer paragraph, "
                "so do not add an opening or closing flourish"
            )
        lines.append(f"{SEGMENT_OPEN.format(index=position)} ({hint})\n{segment.text}")

    lines.append(
        f"Now output the {len(batch.segments)} translated segment(s) using the "
        "[[n]] markers, and nothing else."
    )
    return "\n\n".join(lines)


def repair_prompt(batch: Batch, target_name: str, produced: int) -> str:
    """Build a corrective prompt after a malformed batch response.

    Args:
        batch: The batch that failed to parse.
        target_name: Name of the target language.
        produced: How many segments the model actually returned.

    Returns:
        The prompt text.
    """
    expected = len(batch.segments)
    return (
        f"Your previous answer contained {produced} segment(s) but exactly "
        f"{expected} are required.\n\n" + translate_prompt(batch, target_name)
    )
