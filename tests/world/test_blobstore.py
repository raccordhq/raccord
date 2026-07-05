"""Blob CAS (acceptance 3, invariant I3)."""

import hashlib
from pathlib import Path

import pytest

from raccord.core.errors import BlobNotFoundError, RaccordError
from raccord.world.blobstore import BlobRef, BlobStore


@pytest.fixture()
def blobs(tmp_project: Path) -> BlobStore:
    return BlobStore(tmp_project)


def test_put_get_round_trip(blobs: BlobStore) -> None:
    data = b"reference image bytes"
    ref = blobs.put(data)
    assert blobs.get(ref) == data


def test_ref_is_content_hash(blobs: BlobStore) -> None:
    data = b"xyz"
    assert blobs.put(data).sha256 == hashlib.sha256(data).hexdigest()


def test_reput_is_idempotent(blobs: BlobStore, tmp_project: Path) -> None:
    data = b"same bytes"
    ref1 = blobs.put(data)
    path = blobs.open_path(ref1)
    mtime = path.stat().st_mtime_ns
    ref2 = blobs.put(data)
    assert ref1 == ref2
    assert path.stat().st_mtime_ns == mtime  # existing blob untouched
    assert blobs.get(ref1) == data


def test_distinct_content_distinct_paths(blobs: BlobStore) -> None:
    ref_a = blobs.put(b"a")
    ref_b = blobs.put(b"b")
    assert ref_a != ref_b
    assert blobs.get(ref_a) == b"a"
    assert blobs.get(ref_b) == b"b"


def test_layout_is_sharded_by_hash_prefix(blobs: BlobStore, tmp_project: Path) -> None:
    ref = blobs.put(b"layout")
    path = blobs.open_path(ref)
    expected = tmp_project / ".raccord" / "blobs" / ref.sha256[:2] / ref.sha256
    assert path == expected


def test_exists(blobs: BlobStore) -> None:
    ref = blobs.put(b"here")
    assert blobs.exists(ref)
    assert not blobs.exists(BlobRef("0" * 64))


def test_get_missing_raises(blobs: BlobStore) -> None:
    with pytest.raises(BlobNotFoundError):
        blobs.get(BlobRef("0" * 64))


def test_open_path_missing_raises(blobs: BlobStore) -> None:
    with pytest.raises(BlobNotFoundError):
        blobs.open_path(BlobRef("0" * 64))


def test_malformed_ref_rejected(blobs: BlobStore) -> None:
    with pytest.raises(RaccordError):
        blobs.get(BlobRef("../../etc/passwd"))


def test_no_overwrite_or_delete_api_exists() -> None:
    mutators = {"delete", "remove", "overwrite", "unlink", "clear", "pop"}
    public = {name for name in dir(BlobStore) if not name.startswith("_")}
    assert public.isdisjoint(mutators)
    assert public == {"put", "get", "exists", "open_path"}
