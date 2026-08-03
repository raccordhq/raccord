"""The boundary between OpenBook and whatever model does the translating.

Everything above this line is deterministic, testable Python. Everything below
it is a swappable engine. The test suite runs entirely against
:class:`~openbook.translate.fake.FakeChatModel`, so no GPU, no network and no
API key are needed to exercise the whole pipeline.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class ChatModel(Protocol):
    """A single-turn instruction-following text model."""

    @property
    def name(self) -> str:
        """Identifier of the underlying model, recorded in job metadata."""
        ...

    async def complete(self, *, system: str, prompt: str, max_tokens: int = 8192) -> str:
        """Run one completion.

        Args:
            system: System instructions describing the task and constraints.
            prompt: The user turn containing the material to work on.
            max_tokens: Upper bound on the response length.

        Returns:
            The model's response text.

        Raises:
            openbook.errors.TranslationError: If the engine could not produce a
                usable response after its own retries, including when the model
                declined the request.
        """
        ...
