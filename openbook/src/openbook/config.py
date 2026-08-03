"""Runtime configuration, read from the environment and an optional ``.env``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from openbook.segment import DEFAULT_BATCH_CHARS
from openbook.translate.anthropic_model import DEFAULT_MODEL
from openbook.translate.pipeline import DEFAULT_CONCURRENCY

DEFAULT_MAX_UPLOAD_MB = 40


def load_dotenv(path: str | Path = ".env") -> None:
    """Load ``KEY=value`` pairs from a dotenv file into the environment.

    Existing environment variables win, so an explicit export always beats the
    file. Missing files are ignored.

    Args:
        path: Path to the dotenv file.
    """
    source = Path(path)
    if not source.is_file():
        return
    for raw in source.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


@dataclass(frozen=True, slots=True)
class Settings:
    """Everything the app needs to know at startup.

    Attributes:
        model: Translation model id.
        effort: Reasoning effort passed to the engine.
        concurrency: Batches translated at once.
        batch_chars: Source characters per request.
        max_upload_bytes: Largest upload accepted.
        work_dir: Directory job artifacts are written to.
        font_dir: Extra font directory for the PDF renderer.
        api_key: Anthropic API key, if one is configured.
        job_ttl_seconds: How long finished jobs and their files are kept.
    """

    model: str = DEFAULT_MODEL
    effort: str = "medium"
    concurrency: int = DEFAULT_CONCURRENCY
    batch_chars: int = DEFAULT_BATCH_CHARS
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024
    work_dir: Path = Path("/tmp/openbook")
    font_dir: str | None = None
    api_key: str | None = None
    job_ttl_seconds: int = 24 * 3600

    @property
    def has_api_key(self) -> bool:
        """Whether a translation engine can actually be constructed."""
        return bool(self.api_key)


def load_settings(*, work_dir: str | Path | None = None) -> Settings:
    """Build :class:`Settings` from the environment.

    Args:
        work_dir: Override for the artifact directory.

    Returns:
        The resolved settings.
    """
    load_dotenv()

    def integer(name: str, default: int) -> int:
        raw = os.environ.get(name)
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    directory = Path(
        work_dir
        or os.environ.get("OPENBOOK_WORK_DIR")
        or Path(os.environ.get("TMPDIR", "/tmp")) / "openbook"
    )
    return Settings(
        model=os.environ.get("OPENBOOK_MODEL") or DEFAULT_MODEL,
        effort=os.environ.get("OPENBOOK_EFFORT") or "medium",
        concurrency=max(1, integer("OPENBOOK_CONCURRENCY", DEFAULT_CONCURRENCY)),
        batch_chars=max(500, integer("OPENBOOK_BATCH_CHARS", DEFAULT_BATCH_CHARS)),
        max_upload_bytes=max(1, integer("OPENBOOK_MAX_UPLOAD_MB", DEFAULT_MAX_UPLOAD_MB))
        * 1024
        * 1024,
        work_dir=directory,
        font_dir=os.environ.get("OPENBOOK_FONT_DIR"),
        api_key=os.environ.get("ANTHROPIC_API_KEY"),
        job_ttl_seconds=max(60, integer("OPENBOOK_JOB_TTL_SECONDS", 24 * 3600)),
    )
