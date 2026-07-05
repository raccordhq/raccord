"""Content-addressed, write-once blob store (I3).

Layout: ``<project>/.raccord/blobs/<aa>/<sha256>`` where ``aa`` is the first
two hex characters of the content hash. Blobs are immutable: this class
exposes no delete or overwrite operation, and re-putting identical bytes is a
no-op that returns the same ref.
"""

import itertools
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from raccord.core.errors import BlobNotFoundError, RaccordError
from raccord.core.ids import content_id

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Temp names must be unique per (process, thread, call) so concurrent puts of
# identical content never share a temp file. A counter, not entropy (I7).
_TMP_COUNTER = itertools.count()


@dataclass(frozen=True, slots=True)
class BlobRef:
    """Reference to an immutable blob, by hex sha256 of its content."""

    sha256: str

    def __str__(self) -> str:
        return self.sha256


class BlobStore:
    """Write-once, content-addressed file store under ``<root>/.raccord/blobs``."""

    def __init__(self, project_root: Path) -> None:
        self._dir = Path(project_root) / ".raccord" / "blobs"

    def put(self, data: bytes) -> BlobRef:
        """Store bytes and return their content ref.

        Idempotent: identical bytes map to the same path, and an existing
        blob is never rewritten. New blobs land via a temp file + atomic
        rename, so a crash cannot leave a half-written blob at its final
        path.
        """
        ref = BlobRef(content_id(data))
        path = self._path(ref)
        if path.exists():
            return ref
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(
            f"{path.name}.{os.getpid()}.{threading.get_ident()}.{next(_TMP_COUNTER)}.tmp"
        )
        tmp.write_bytes(data)
        os.replace(tmp, path)
        return ref

    def get(self, ref: BlobRef) -> bytes:
        """Read a blob's bytes.

        Raises:
            BlobNotFoundError: If the ref is not in the store.
        """
        try:
            return self._path(ref).read_bytes()
        except FileNotFoundError as exc:
            raise BlobNotFoundError(ref.sha256) from exc

    def exists(self, ref: BlobRef) -> bool:
        """Whether the ref is present in the store."""
        return self._path(ref).exists()

    def open_path(self, ref: BlobRef) -> Path:
        """Filesystem path of an existing blob, for read-only use.

        Raises:
            BlobNotFoundError: If the ref is not in the store.
        """
        path = self._path(ref)
        if not path.exists():
            raise BlobNotFoundError(ref.sha256)
        return path

    def _path(self, ref: BlobRef) -> Path:
        if not _SHA256_RE.match(ref.sha256):
            raise RaccordError(f"malformed blob ref: {ref.sha256!r}")
        return self._dir / ref.sha256[:2] / ref.sha256
