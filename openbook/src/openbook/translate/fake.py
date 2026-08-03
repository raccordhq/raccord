"""A deterministic stand-in for a real translation engine.

The whole pipeline — segmentation, glossary, marker parsing, reassembly, PDF
rendering, the HTTP API — is exercised in tests against this class, so the test
suite needs no API key, no network and no GPU.
"""

from __future__ import annotations

import json
from collections.abc import Callable

from openbook.errors import TranslationError
from openbook.translate.parsing import parse_segments
from openbook.translate.prompts import TASK_SURVEY

_TRAILING_INSTRUCTION = "Now output the"


def tag_transform(text: str, tag: str = "xx") -> str:
    """Prefix every line of ``text`` with ``tag``.

    Structure-preserving on purpose: tests assert that verse keeps its line
    count and that paragraphs come back one-for-one.

    Args:
        text: Source text.
        tag: Short marker standing in for the target language.

    Returns:
        The transformed text.
    """
    return "\n".join(f"[{tag}] {line}" if line.strip() else line for line in text.split("\n"))


class FakeChatModel:
    """A :class:`~openbook.translate.ports.ChatModel` that never leaves the process.

    It parses the batch prompt it is given, applies ``transform`` to each
    segment, and re-emits the segments with their markers — the same contract a
    real engine must satisfy.

    Attributes:
        calls: Every ``(system, prompt)`` pair the pipeline sent, in order.
    """

    def __init__(
        self,
        *,
        transform: Callable[[str], str] | None = None,
        source_language: str = "English",
        terms: list[dict[str, str]] | None = None,
        drop_segments: int = 0,
        fail_times: int = 0,
    ) -> None:
        """Initialise the fake.

        Args:
            transform: Applied to each source segment. Defaults to
                :func:`tag_transform`.
            source_language: Value reported by the survey pass.
            terms: Glossary entries reported by the survey pass.
            drop_segments: Emit this many fewer segments than asked for on the
                first batch response, to exercise the repair path.
            fail_times: Raise :class:`~openbook.errors.TranslationError` this
                many times before succeeding, to exercise retry handling.
        """
        self._transform = transform or tag_transform
        self._source_language = source_language
        self._terms = terms or []
        self._drop_segments = drop_segments
        self._fail_times = fail_times
        self.calls: list[tuple[str, str]] = []

    @property
    def name(self) -> str:
        """Identifier recorded in job metadata."""
        return "fake"

    async def aclose(self) -> None:
        """Match the real engine's shutdown hook. Nothing to release."""
        return None

    async def complete(self, *, system: str, prompt: str, max_tokens: int = 8192) -> str:
        """Produce a canned response shaped like a real engine's.

        Args:
            system: System instructions; used to tell the two passes apart.
            prompt: The batch prompt.
            max_tokens: Ignored.

        Returns:
            A survey JSON object or a marker-delimited translation.

        Raises:
            TranslationError: While ``fail_times`` has not been exhausted.
        """
        self.calls.append((system, prompt))
        if self._fail_times > 0:
            self._fail_times -= 1
            raise TranslationError("fake engine failure")

        if TASK_SURVEY in system:
            return json.dumps(
                {
                    "source_language": self._source_language,
                    "register": "plain test prose",
                    "terms": self._terms,
                }
            )
        return self._translate(prompt)

    def _translate(self, prompt: str) -> str:
        """Echo the prompt's segments back, transformed."""
        expected = _expected_count(prompt)
        sources = parse_segments(prompt, expected) if expected else None
        if sources is None:
            # Single-segment fallback request: the prompt carries no markers.
            return self._transform(_strip_instruction(prompt).strip())

        sources = [_strip_instruction(text) for text in sources]
        if self._drop_segments > 0 and len(sources) > self._drop_segments:
            sources = sources[: len(sources) - self._drop_segments]
            self._drop_segments = 0
        return "\n".join(
            f"[[{index}]]\n{self._transform(text)}" for index, text in enumerate(sources, start=1)
        )


def _expected_count(prompt: str) -> int:
    """Read the segment count out of the prompt's instruction line."""
    marker = "Translate the following "
    start = prompt.find(marker)
    if start < 0:
        return 0
    rest = prompt[start + len(marker) :]
    digits = ""
    for char in rest:
        if char.isdigit():
            digits += char
        else:
            break
    return int(digits) if digits else 0


def _strip_instruction(text: str) -> str:
    """Drop the trailing instruction paragraph that follows the last segment."""
    lines = text.split("\n")
    for index, line in enumerate(lines):
        if line.strip().startswith(_TRAILING_INSTRUCTION):
            return "\n".join(lines[:index]).rstrip()
    return text.rstrip()
