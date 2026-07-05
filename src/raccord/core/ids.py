"""Identifier generation.

Two id families:

- Content-hash ids for content-addressed objects (blobs, bundles, take
  manifests): sha256 of canonical bytes — :func:`content_id`.
- Row ids for user-created records (entities, states, rules, ...): ULID —
  :func:`new_ulid`.

**Documented exception to invariant I7:** ULID generation draws 80 bits of
entropy from ``os.urandom`` plus a millisecond wall-clock timestamp. This is
the ONLY place library code may use unseeded entropy. Row ids never influence
compiled conditioning content or seed derivation; they DO appear in
world-scoped hashes (event-log versions, snapshot hashes), where they are
pinned by the immutable event log — identical logs always hash identically.
"""

import os
import time
from dataclasses import dataclass

from raccord.core.hashing import sha256_hex

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def content_id(data: bytes) -> str:
    """Content-hash id (hex sha256) for content-addressed bytes."""
    return sha256_hex(data)


@dataclass(frozen=True, slots=True)
class BlobRef:
    """Reference to an immutable content-addressed blob, by hex sha256."""

    sha256: str

    def __str__(self) -> str:
        return self.sha256


def new_ulid(*, timestamp_ms: int | None = None, entropy: bytes | None = None) -> str:
    """Generate a 26-character Crockford-base32 ULID.

    Args:
        timestamp_ms: Millisecond timestamp override (tests/replays only).
        entropy: The 10 entropy bytes, overridden (tests/replays only).

    Returns:
        A 26-character ULID string; lexicographic order follows creation
        time at millisecond granularity.

    Raises:
        ValueError: If overrides are out of range.
    """
    ms = time.time_ns() // 1_000_000 if timestamp_ms is None else timestamp_ms
    rand = os.urandom(10) if entropy is None else entropy
    if not 0 <= ms < 1 << 48:
        raise ValueError(f"ULID timestamp out of range: {ms}")
    if len(rand) != 10:
        raise ValueError(f"ULID entropy must be exactly 10 bytes, got {len(rand)}")
    value = (ms << 80) | int.from_bytes(rand, "big")
    chars = []
    for _ in range(26):
        chars.append(_CROCKFORD[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))
