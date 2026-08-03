"""The two-pass translation pipeline.

Pass one surveys the book — detecting the source language and locking down the
terminology that must not drift. Pass two translates every batch, in parallel,
each request carrying that terminology plus a window of surrounding source
text. Because the context each batch needs comes from the *source*, batches are
independent and can run concurrently without losing consistency.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from openbook.errors import TranslationError
from openbook.languages import Language
from openbook.models import Book
from openbook.segment import (
    DEFAULT_BATCH_CHARS,
    Batch,
    Segment,
    apply_translations,
    plan_batches,
)
from openbook.translate.glossary import Survey, parse_survey
from openbook.translate.parsing import clean_single, parse_segments
from openbook.translate.ports import ChatModel
from openbook.translate.prompts import (
    repair_prompt,
    survey_prompt,
    survey_system,
    translate_prompt,
    translate_system,
)

DEFAULT_CONCURRENCY = 4
"""Batches translated at once. Kept modest to stay inside API rate limits."""

_SURVEY_EXCERPT_CHARS = 2400
_SURVEY_SAMPLES = 3


@dataclass(frozen=True, slots=True)
class Progress:
    """A progress snapshot handed to the caller's callback.

    Attributes:
        stage: ``survey``, ``translating`` or ``assembling``.
        done: Batches finished so far.
        total: Batches in the book.
        chars_done: Source characters translated so far.
        chars_total: Source characters in the book.
        message: Human-readable status line.
    """

    stage: str
    done: int
    total: int
    chars_done: int
    chars_total: int
    message: str

    @property
    def fraction(self) -> float:
        """Completion in the range 0.0 to 1.0."""
        if self.chars_total <= 0:
            return 1.0 if self.stage == "assembling" else 0.0
        return min(1.0, self.chars_done / self.chars_total)


@dataclass(slots=True)
class TranslationOutcome:
    """Everything a finished translation run produced.

    Attributes:
        book: The translated book.
        survey: What the survey pass learned.
        model: Identifier of the engine used.
        target: The target language.
        segments_total: Number of segments the book was split into.
        segments_failed: Segments the engine could not translate; these keep
            their source text so the book is still complete and readable.
        errors: Distinct error messages seen during the run.
    """

    book: Book
    survey: Survey
    model: str
    target: Language
    segments_total: int = 0
    segments_failed: int = 0
    errors: list[str] = field(default_factory=list)


ProgressCallback = Callable[[Progress], None]


def _excerpts(book: Book) -> list[str]:
    """Sample representative passages from across the book."""
    blocks = [b for b in book.blocks if b.kind.translatable and b.text.strip()]
    if not blocks:
        return []
    joined: list[str] = []
    positions = [0.0, 0.35, 0.7][:_SURVEY_SAMPLES]
    for position in positions:
        start = int(len(blocks) * position)
        chunk: list[str] = []
        size = 0
        for block in blocks[start:]:
            chunk.append(block.text)
            size += len(block.text)
            if size >= _SURVEY_EXCERPT_CHARS:
                break
        if chunk:
            joined.append("\n\n".join(chunk)[:_SURVEY_EXCERPT_CHARS])
    return joined


async def run_survey(book: Book, target: Language, model: ChatModel) -> Survey:
    """Run the survey pass.

    A failed survey is not fatal: translation proceeds without a glossary rather
    than aborting the whole book.

    Args:
        book: The source book.
        target: The target language.
        model: The engine.

    Returns:
        The parsed :class:`~openbook.translate.glossary.Survey`, possibly empty.
    """
    excerpts = _excerpts(book)
    if not excerpts:
        return Survey()
    try:
        response = await model.complete(
            system=survey_system(),
            prompt=survey_prompt(book.title, book.author, excerpts, target.name),
            max_tokens=8000,
        )
    except Exception:  # noqa: BLE001 - the glossary is an optimisation, not a requirement
        return Survey()
    return parse_survey(response)


async def _translate_one(
    segment: Segment, batch: Batch, target: Language, model: ChatModel, system: str
) -> str:
    """Translate a single segment on its own, used when a batch will not parse."""
    solo = Batch(
        index=batch.index,
        chapter_title=batch.chapter_title,
        segments=(segment,),
        context_before=batch.context_before,
        context_after=batch.context_after,
    )
    response = await model.complete(
        system=system,
        prompt=translate_prompt(solo, target.name),
        max_tokens=_max_tokens_for(len(segment.text)),
    )
    parsed = parse_segments(response, 1)
    return parsed[0] if parsed else clean_single(response)


async def translate_batch(
    batch: Batch, target: Language, model: ChatModel, system: str
) -> tuple[dict[str, str], list[str]]:
    """Translate one batch, repairing or splitting it if the response is malformed.

    Args:
        batch: The batch to translate.
        target: The target language.
        model: The engine.
        system: The shared system prompt for the translation pass.

    Returns:
        A ``(translations, errors)`` pair. ``translations`` maps segment key to
        translated text; keys absent from it could not be translated.
    """
    expected = len(batch.segments)
    max_tokens = _max_tokens_for(batch.char_count)
    errors: list[str] = []

    try:
        response = await model.complete(
            system=system, prompt=translate_prompt(batch, target.name), max_tokens=max_tokens
        )
        parsed = parse_segments(response, expected)
        if parsed is None:
            produced = _count_markers(response)
            response = await model.complete(
                system=system,
                prompt=repair_prompt(batch, target.name, produced),
                max_tokens=max_tokens,
            )
            parsed = parse_segments(response, expected)
    except TranslationError as exc:
        errors.append(str(exc))
        parsed = None
    except Exception as exc:  # noqa: BLE001 - keep going; the book must still finish
        errors.append(f"{type(exc).__name__}: {exc}")
        parsed = None

    if parsed is not None:
        return {seg.key: text for seg, text in zip(batch.segments, parsed, strict=True)}, errors

    # Last resort: one request per segment, so one bad response costs one paragraph.
    translations: dict[str, str] = {}
    for segment in batch.segments:
        try:
            translations[segment.key] = await _translate_one(segment, batch, target, model, system)
        except Exception as exc:  # noqa: BLE001 - a missing segment keeps its source text
            errors.append(f"{segment.key}: {type(exc).__name__}: {exc}")
    return translations, errors


async def translate_book(
    book: Book,
    target: Language,
    model: ChatModel,
    *,
    batch_chars: int = DEFAULT_BATCH_CHARS,
    concurrency: int = DEFAULT_CONCURRENCY,
    progress: ProgressCallback | None = None,
) -> TranslationOutcome:
    """Translate a whole book.

    Args:
        book: The parsed source book.
        target: The language to translate into.
        model: The engine to use.
        batch_chars: Approximate source characters per request.
        concurrency: How many batches to translate at once.
        progress: Called after the survey and after each finished batch.

    Returns:
        The :class:`TranslationOutcome`, including the translated book. Segments
        the engine could not handle keep their source text, so the result is
        always a complete, renderable book.
    """
    batches = plan_batches(book, batch_chars)
    chars_total = sum(b.char_count for b in batches)
    segments_total = sum(len(b.segments) for b in batches)

    def report(stage: str, done: int, chars_done: int, message: str) -> None:
        if progress is not None:
            progress(
                Progress(
                    stage=stage,
                    done=done,
                    total=len(batches),
                    chars_done=chars_done,
                    chars_total=chars_total,
                    message=message,
                )
            )

    report("survey", 0, 0, f"Reading {book.title} and building a glossary…")
    survey = await run_survey(book, target, model)
    system = translate_system(target.name, survey.register, survey.render())

    semaphore = asyncio.Semaphore(max(1, concurrency))
    translations: dict[str, str] = {}
    errors: list[str] = []
    done = 0
    chars_done = 0
    lock = asyncio.Lock()

    async def worker(batch: Batch) -> None:
        nonlocal done, chars_done
        async with semaphore:
            result, batch_errors = await translate_batch(batch, target, model, system)
        async with lock:
            translations.update(result)
            for error in batch_errors:
                if error not in errors:
                    errors.append(error)
            done += 1
            chars_done += batch.char_count
            report(
                "translating",
                done,
                chars_done,
                f"Translated {done} of {len(batches)} sections into {target.name}…",
            )

    if batches:
        await asyncio.gather(*(worker(batch) for batch in batches))

    report("assembling", len(batches), chars_total, "Assembling the translated book…")
    translated = apply_translations(book, translations)
    return TranslationOutcome(
        book=translated,
        survey=survey,
        model=model.name,
        target=target,
        segments_total=segments_total,
        segments_failed=max(0, segments_total - len(translations)),
        errors=errors[:20],
    )


def _max_tokens_for(source_chars: int) -> int:
    """Pick a response ceiling with room for expansion and for thinking.

    Translations routinely run longer than their source, and scripts such as
    Devanagari or Thai tokenise less densely than Latin text, so the allowance
    is generous.

    Args:
        source_chars: Characters of source text in the request.

    Returns:
        A ``max_tokens`` value.
    """
    estimated = int(source_chars / 2.0) + 2000
    return max(4000, min(32000, estimated + 8000))


def _count_markers(response: str) -> int:
    """Count how many segment markers a malformed response contained."""
    import re

    return len(re.findall(r"^\s*\[+\s*\d{1,4}\s*\]+", response, flags=re.MULTILINE))
