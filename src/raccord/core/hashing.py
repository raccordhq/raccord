"""Canonical serialization and hashing.

Every hash in raccord goes through this module (I2): content-addressed ids,
bundle hashes, world versions, and snapshot hashes all reduce to
``sha256_hex(canonical_json(obj))``, so byte-identical semantics are
guaranteed project-wide.
"""

import hashlib
import json
import math
from pathlib import Path

from raccord.core.errors import RaccordError


def canonical_json(obj: object) -> bytes:
    """Serialize a JSON-representable tree to canonical bytes.

    Canonical means: sorted keys, minimal separators, UTF-8, floats via
    Python's shortest round-trip ``repr``. NaN and infinities are rejected,
    as are non-string dict keys and any non-JSON type — silent coercion
    would make hashes lie.

    Args:
        obj: A tree of dict/list/tuple/str/int/float/bool/None.

    Returns:
        Canonical JSON as UTF-8 bytes.

    Raises:
        RaccordError: If the tree contains a non-finite float, a non-string
            dict key, or an unsupported type.
    """
    _validate(obj, "$")
    text = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Hex-encoded sha256 of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Hex-encoded sha256 of a file's bytes, streamed.

    Weight files run to tens of gigabytes; this never loads one whole.

    Raises:
        OSError: If the file cannot be read (callers decide how a missing
            file is reported — for ``model verify`` it is a finding, not a
            crash).
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def content_hash(obj: object) -> str:
    """sha256 over the canonical JSON of ``obj``."""
    return sha256_hex(canonical_json(obj))


def _validate(obj: object, path: str) -> None:
    if obj is None or isinstance(obj, (int, bool)):
        return
    if isinstance(obj, str):
        try:
            obj.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise RaccordError(f"unencodable string at {path}: {exc}") from exc
        return
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise RaccordError(f"non-finite float at {path} cannot be canonicalized")
        return
    if isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _validate(item, f"{path}[{i}]")
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            if not isinstance(key, str):
                raise RaccordError(f"non-string dict key at {path}: {key!r}")
            _validate(value, f"{path}.{key}")
        return
    raise RaccordError(f"unsupported type at {path}: {type(obj).__name__}")
