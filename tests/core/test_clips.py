"""Synthetic clip codec: canonical round trips and the identity hash space."""

import math

import pytest

from raccord.core.clips import (
    SyntheticClip,
    SyntheticFace,
    SyntheticFrame,
    decode_clip,
    encode_clip,
    unit_hash_vector,
)
from raccord.core.errors import RaccordError

CLIP = SyntheticClip(
    fps=16.0,
    frames=(
        SyntheticFrame(base_color=(10, 20, 30)),
        SyntheticFrame(
            base_color=(10, 20, 30),
            faces=(SyntheticFace(2, 8, 15, 40, vector=unit_hash_vector(b"elena-ref")),),
        ),
    ),
)


def test_round_trip_and_canonical_bytes() -> None:
    data = encode_clip(CLIP)
    assert decode_clip(data) == CLIP
    assert encode_clip(decode_clip(data)) == data  # canonical: stable bytes (I2)


def test_garbage_is_rejected() -> None:
    with pytest.raises(RaccordError, match="synthetic clip"):
        decode_clip(b"\x00\x01\x02")
    with pytest.raises(RaccordError, match="kind"):
        decode_clip(b'{"fps": 16}')
    with pytest.raises(RaccordError, match="malformed"):
        decode_clip(b'{"kind": "raccord-synthetic-clip-v1", "fps": 16, "frames": [{}]}')


def test_unit_hash_vector_is_deterministic_and_unit_length() -> None:
    a = unit_hash_vector(b"elena-ref")
    assert a == unit_hash_vector(b"elena-ref")
    assert a != unit_hash_vector(b"marco-ref")
    assert math.isclose(math.sqrt(sum(v * v for v in a)), 1.0, rel_tol=1e-9)
    assert len(a) == 8
