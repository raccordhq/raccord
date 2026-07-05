"""Content-hash ids and ULIDs."""

import hashlib

import pytest

from raccord.core.ids import content_id, new_ulid

_CROCKFORD = set("0123456789ABCDEFGHJKMNPQRSTVWXYZ")


def test_content_id_is_sha256() -> None:
    assert content_id(b"") == hashlib.sha256(b"").hexdigest()
    assert content_id(b"raccord") == hashlib.sha256(b"raccord").hexdigest()


def test_ulid_shape() -> None:
    ulid = new_ulid()
    assert len(ulid) == 26
    assert set(ulid) <= _CROCKFORD


def test_ulid_zero_is_all_zeros() -> None:
    assert new_ulid(timestamp_ms=0, entropy=b"\x00" * 10) == "0" * 26


def test_ulid_orders_by_timestamp() -> None:
    entropy = b"\x7f" * 10
    earlier = new_ulid(timestamp_ms=1_000, entropy=entropy)
    later = new_ulid(timestamp_ms=2_000, entropy=entropy)
    assert earlier < later


def test_ulids_are_unique() -> None:
    ids = {new_ulid() for _ in range(1_000)}
    assert len(ids) == 1_000


def test_ulid_rejects_bad_overrides() -> None:
    with pytest.raises(ValueError, match="entropy"):
        new_ulid(entropy=b"\x00" * 9)
    with pytest.raises(ValueError, match="timestamp"):
        new_ulid(timestamp_ms=-1)
    with pytest.raises(ValueError, match="timestamp"):
        new_ulid(timestamp_ms=1 << 48)
