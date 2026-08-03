"""Claude-backed translation engine.

This is the only module in OpenBook that talks to a network service. It is
imported lazily so the rest of the package — and the whole test suite — works
without the ``anthropic`` package or an API key present.
"""

from __future__ import annotations

import asyncio
import os
from typing import Any

from openbook.errors import TranslationError

DEFAULT_MODEL = "claude-opus-5"
"""Default engine. Highest translation quality; override for cheaper runs."""

MODEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("claude-opus-5", "Claude Opus 5 — highest accuracy (default)"),
    ("claude-sonnet-5", "Claude Sonnet 5 — faster and cheaper"),
    ("claude-haiku-4-5", "Claude Haiku 4.5 — fastest, drafts only"),
)
"""Engines offered in the web UI, best first."""

EFFORT_CHOICES: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
"""Reasoning-effort levels accepted by the current Claude models."""

_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_RETRYABLE_STATUS = (408, 409, 429, 500, 502, 503, 504, 529)


class AnthropicChatModel:
    """Translation engine backed by the Claude Messages API.

    Requests stream, because a batch of book text plus the model's reasoning can
    take long enough for a non-streaming HTTP request to time out. Server-side
    refusal fallbacks are requested by default so that a passage which trips a
    safety classifier is retried on another model inside the same call rather
    than leaving a hole in the book.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "medium",
        max_retries: int = 4,
        timeout: float = 600.0,
        base_url: str | None = None,
        use_fallbacks: bool = True,
    ) -> None:
        """Create the engine.

        Args:
            api_key: Anthropic API key. Defaults to ``ANTHROPIC_API_KEY``.
            model: Model id; see :data:`MODEL_CHOICES`.
            effort: Reasoning effort. ``medium`` is a good balance for
                translation, which is judgement-heavy but not search-heavy.
            max_retries: Retries the SDK performs for transient failures.
            timeout: Per-request timeout in seconds.
            base_url: Override the API base URL.
            use_fallbacks: Ask the API to retry a declined request on another
                model instead of returning the refusal.

        Raises:
            TranslationError: If the ``anthropic`` package is missing or no API
                key is available.
        """
        try:
            from anthropic import AsyncAnthropic
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise TranslationError(
                "Translating requires the 'anthropic' package. Install OpenBook's "
                "dependencies with: pip install -e ."
            ) from exc

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise TranslationError(
                "No Anthropic API key found. Set ANTHROPIC_API_KEY in the environment "
                "(or a .env file) before starting OpenBook."
            )
        if effort not in EFFORT_CHOICES:
            raise TranslationError(f"Unknown effort level {effort!r}")

        options: dict[str, Any] = {"api_key": key, "max_retries": max_retries, "timeout": timeout}
        if base_url:
            options["base_url"] = base_url
        self._client = AsyncAnthropic(**options)
        self._model = model
        self._effort = effort
        self._use_fallbacks = use_fallbacks

    @property
    def name(self) -> str:
        """The model id, recorded in job metadata."""
        return self._model

    async def aclose(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.close()

    async def complete(self, *, system: str, prompt: str, max_tokens: int = 16000) -> str:
        """Run one completion against Claude.

        Args:
            system: System instructions.
            prompt: The user turn.
            max_tokens: Ceiling on thinking plus response tokens.

        Returns:
            The concatenated text of the response.

        Raises:
            TranslationError: If the request failed after retries, the model
                declined it, or the response held no text.
        """
        request: dict[str, Any] = {
            "model": self._model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_config": {"effort": self._effort},
        }
        message = await self._send(request)

        if getattr(message, "stop_reason", None) == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise TranslationError(
                "The model declined to translate this passage"
                + (f" (category: {category})" if category else "")
                + ". The rest of the book will still be translated."
            )

        text = "".join(
            block.text
            for block in getattr(message, "content", [])
            if getattr(block, "type", None) == "text"
        )
        if not text.strip():
            raise TranslationError("The model returned an empty response.")
        return text

    async def _send(self, request: dict[str, Any]) -> Any:
        """Stream one request, retrying transient failures with backoff."""
        import anthropic

        last: Exception | None = None
        for attempt in range(3):
            try:
                return await self._stream_once(request)
            except anthropic.APIStatusError as exc:
                if exc.status_code not in _RETRYABLE_STATUS:
                    raise TranslationError(f"Claude API error {exc.status_code}: {exc}") from exc
                last = exc
            except anthropic.APIConnectionError as exc:
                last = exc
            await asyncio.sleep(2.0 * (2**attempt))
        raise TranslationError(f"Claude API unavailable after retries: {last}")

    async def _stream_once(self, request: dict[str, Any]) -> Any:
        """Issue the streaming request, degrading if fallbacks are unsupported."""
        if self._use_fallbacks:
            try:
                async with self._client.beta.messages.stream(
                    **request, betas=[_FALLBACK_BETA], fallbacks="default"
                ) as stream:
                    return await stream.get_final_message()
            except TypeError:
                # SDK predates the fallbacks parameter.
                self._use_fallbacks = False
            except Exception as exc:  # noqa: BLE001 - inspect, then decide
                if not _is_unsupported_parameter(exc):
                    raise
                self._use_fallbacks = False
        async with self._client.messages.stream(**request) as stream:
            return await stream.get_final_message()


def _is_unsupported_parameter(exc: Exception) -> bool:
    """Whether an error means the deployment rejects the fallbacks beta."""
    try:
        import anthropic
    except ImportError:  # pragma: no cover - dependency is declared
        return False
    if not isinstance(exc, anthropic.BadRequestError):
        return False
    message = str(exc).lower()
    return "fallback" in message or "beta" in message
