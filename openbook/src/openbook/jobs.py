"""Background translation jobs.

A book takes minutes to translate, so the HTTP layer hands the work to a job
that reports progress and writes its artifacts to disk. The store is in-process
and deliberately simple: OpenBook is a local-first tool, not a multi-tenant
service.
"""

from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

from openbook.errors import OpenBookError
from openbook.ingest import load_book
from openbook.languages import Language, resolve
from openbook.render.text import write_text_outputs
from openbook.translate.pipeline import Progress, translate_book
from openbook.translate.ports import ChatModel

ModelFactory = Callable[[], ChatModel]


class JobStatus(str, Enum):
    """Lifecycle of a translation job."""

    QUEUED = "queued"
    PARSING = "parsing"
    TRANSLATING = "translating"
    RENDERING = "rendering"
    DONE = "done"
    FAILED = "failed"


_ACTIVE = (JobStatus.QUEUED, JobStatus.PARSING, JobStatus.TRANSLATING, JobStatus.RENDERING)


@dataclass(slots=True)
class Job:
    """One book being translated.

    Attributes:
        id: Opaque job identifier used in URLs.
        filename: Name of the uploaded file.
        target: The language the user asked for, as they typed it.
        language: The resolved target language.
        model: Identifier of the translation engine.
        status: Where the job has got to.
        message: Human-readable status line.
        fraction: Completion between 0.0 and 1.0.
        title: Title of the book, once parsed.
        author: Author, once parsed.
        source_chars: Characters of translatable source text.
        chapters: Number of chapters found.
        source_language: Language detected by the survey pass.
        outputs: Format name to file name, for finished jobs.
        warnings: Non-fatal problems worth showing the user.
        error: Failure message, when ``status`` is ``failed``.
        segments_failed: Segments that kept their source text.
        segments_total: Segments the book was split into.
        pages: Pages in the rendered PDF.
        created_at: Unix timestamp the job was created.
        updated_at: Unix timestamp of the last change.
    """

    id: str
    filename: str
    target: str
    language: Language
    model: str
    status: JobStatus = JobStatus.QUEUED
    message: str = "Queued"
    fraction: float = 0.0
    title: str = ""
    author: str | None = None
    source_chars: int = 0
    chapters: int = 0
    source_language: str = ""
    outputs: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    segments_failed: int = 0
    segments_total: int = 0
    pages: int = 0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    @property
    def active(self) -> bool:
        """Whether the job is still running."""
        return self.status in _ACTIVE

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view for the API.

        Returns:
            A plain dictionary describing the job.
        """
        return {
            "id": self.id,
            "filename": self.filename,
            "target": self.target,
            "target_language": self.language.name,
            "target_endonym": self.language.endonym,
            "rtl": self.language.rtl,
            "model": self.model,
            "status": self.status.value,
            "message": self.message,
            "fraction": round(self.fraction, 4),
            "title": self.title,
            "author": self.author,
            "source_chars": self.source_chars,
            "chapters": self.chapters,
            "source_language": self.source_language,
            "outputs": sorted(self.outputs),
            "warnings": self.warnings,
            "error": self.error,
            "segments_failed": self.segments_failed,
            "segments_total": self.segments_total,
            "pages": self.pages,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


class JobStore:
    """Holds jobs and owns the directory their artifacts live in."""

    def __init__(self, root: str | Path, *, ttl_seconds: int = 24 * 3600) -> None:
        """Create the store.

        Args:
            root: Directory to write job artifacts into.
            ttl_seconds: How long a finished job is kept before its files are
                deleted.
        """
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._ttl = ttl_seconds
        self._jobs: dict[str, Job] = {}

    def create(self, *, filename: str, target: str, model: str) -> Job:
        """Register a new job.

        Args:
            filename: Name of the uploaded file.
            target: Target language as the user typed it.
            model: Engine identifier.

        Returns:
            The created :class:`Job`.

        Raises:
            ValueError: If ``target`` is blank.
        """
        language = resolve(target)
        job = Job(
            id=uuid.uuid4().hex[:16],
            filename=filename,
            target=target,
            language=language,
            model=model,
        )
        self._jobs[job.id] = job
        self.directory(job).mkdir(parents=True, exist_ok=True)
        return job

    def get(self, job_id: str) -> Job | None:
        """Look up a job by id.

        Args:
            job_id: The identifier from :meth:`create`.

        Returns:
            The job, or ``None`` if it is unknown or expired.
        """
        return self._jobs.get(job_id)

    def list(self) -> list[Job]:
        """Return every known job, newest first.

        Returns:
            The jobs in the store.
        """
        return sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)

    def directory(self, job: Job) -> Path:
        """Return the directory holding a job's artifacts.

        Args:
            job: The job.

        Returns:
            The artifact directory path.
        """
        return self.root / job.id

    def output_path(self, job: Job, fmt: str) -> Path | None:
        """Resolve a finished output file.

        Only names recorded in :attr:`Job.outputs` resolve, so a crafted format
        string cannot reach outside the job directory.

        Args:
            job: The job.
            fmt: Output format name, such as ``pdf``.

        Returns:
            The file path, or ``None`` if the job produced no such output.
        """
        name = job.outputs.get(fmt)
        if not name:
            return None
        path = self.directory(job) / name
        return path if path.is_file() else None

    def update(self, job: Job, **changes: Any) -> Job:
        """Apply changes to a job and stamp it as updated.

        Args:
            job: The job to modify.
            **changes: Attributes to set.

        Returns:
            The same job instance.
        """
        for key, value in changes.items():
            setattr(job, key, value)
        job.updated_at = time.time()
        return job

    def purge_expired(self) -> int:
        """Delete jobs whose time-to-live has elapsed.

        Returns:
            How many jobs were removed.
        """
        cutoff = time.time() - self._ttl
        stale = [j for j in self._jobs.values() if not j.active and j.updated_at < cutoff]
        for job in stale:
            shutil.rmtree(self.directory(job), ignore_errors=True)
            self._jobs.pop(job.id, None)
        return len(stale)

    def remove(self, job: Job) -> None:
        """Delete a job and its artifacts.

        Args:
            job: The job to remove.
        """
        shutil.rmtree(self.directory(job), ignore_errors=True)
        self._jobs.pop(job.id, None)


def _safe_stem(name: str, fallback: str) -> str:
    """Turn a book title into a safe, readable file stem."""
    cleaned = "".join(c if c.isalnum() or c in " -_" else "-" for c in name).strip()
    cleaned = "-".join(cleaned.split())
    return (cleaned[:60] or fallback).strip("-") or fallback


async def run_job(
    store: JobStore,
    job: Job,
    data: bytes,
    model_factory: ModelFactory,
    *,
    batch_chars: int = 3500,
    concurrency: int = 4,
    font_dir: str | None = None,
) -> Job:
    """Parse, translate and render one book.

    Failures are recorded on the job rather than raised, so the HTTP layer can
    report them and the server stays up.

    Args:
        store: The store owning the job.
        job: The job to run.
        data: Raw bytes of the uploaded file.
        model_factory: Builds the translation engine. Called once, inside the
            job, so a missing API key fails this job and not the server.
        batch_chars: Source characters per model request.
        concurrency: Batches translated at once.
        font_dir: Extra font directory for the PDF renderer.

    Returns:
        The finished job.
    """
    from openbook.render.pdf import PdfMetadata, render_pdf

    directory = store.directory(job)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        store.update(job, status=JobStatus.PARSING, message="Reading the book…", fraction=0.02)
        book = await asyncio.to_thread(load_book, data, job.filename)
        store.update(
            job,
            title=book.title,
            author=book.author,
            chapters=len(book.chapters),
            source_chars=book.translatable_char_count,
            status=JobStatus.TRANSLATING,
            message=f"Found {len(book.chapters)} chapters. Preparing to translate…",
            fraction=0.05,
        )

        model = model_factory()

        def on_progress(progress: Progress) -> None:
            store.update(
                job,
                message=progress.message,
                # Translation occupies 5%–90% of the reported progress bar.
                fraction=0.05 + 0.85 * progress.fraction,
            )

        outcome = await translate_book(
            book,
            job.language,
            model,
            batch_chars=batch_chars,
            concurrency=concurrency,
            progress=on_progress,
        )

        store.update(
            job,
            status=JobStatus.RENDERING,
            message="Typesetting the PDF…",
            fraction=0.92,
            source_language=outcome.survey.source_language,
            segments_failed=outcome.segments_failed,
            segments_total=outcome.segments_total,
        )

        stem = _safe_stem(f"{outcome.book.title} {job.language.code}", job.id)
        metadata = PdfMetadata(
            target_language=job.language.name,
            source_language=outcome.survey.source_language,
            model=outcome.model,
            source_format=book.source_format,
            source_filename=job.filename,
            glossary=tuple((t.source, t.target) for t in outcome.survey.terms[:40]),
            notes=(
                (f"{outcome.segments_failed} passages kept their original text.",)
                if outcome.segments_failed
                else ()
            ),
        )
        report = await asyncio.to_thread(
            render_pdf,
            outcome.book,
            directory / f"{stem}.pdf",
            metadata=metadata,
            font_dir=font_dir,
        )
        outputs = {"pdf": report.path.name}
        extra = await asyncio.to_thread(
            partial(write_text_outputs, outcome.book, directory, stem, rtl=job.language.rtl)
        )
        for name, path in extra.items():
            outputs[name] = path.name

        warnings = list(report.warnings)
        if outcome.segments_failed:
            warnings.append(
                f"{outcome.segments_failed} of {outcome.segments_total} passages could not be "
                "translated and kept their original text."
            )
        warnings.extend(outcome.errors[:3])

        store.update(
            job,
            status=JobStatus.DONE,
            message=f"Done — {report.pages} pages in {job.language.name}.",
            fraction=1.0,
            outputs=outputs,
            warnings=warnings,
            pages=report.pages,
        )
    except OpenBookError as exc:
        store.update(job, status=JobStatus.FAILED, error=str(exc), message="Failed", fraction=1.0)
    except Exception as exc:  # noqa: BLE001 - one bad book must not stop the server
        store.update(
            job,
            status=JobStatus.FAILED,
            error=f"{type(exc).__name__}: {exc}",
            message="Failed",
            fraction=1.0,
        )
    return job
