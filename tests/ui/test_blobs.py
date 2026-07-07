"""Blob streaming with HTTP Range support (M9 acceptance 4)."""

from pathlib import Path

from fastapi.testclient import TestClient

from raccord.ui.server import create_app
from raccord.world.store import WorldStore
from tests.ui.conftest import MP4_BYTES, PNG_BYTES, make_facade


def _client_and_blobs(root: Path) -> tuple[TestClient, str, str]:
    with WorldStore(root) as store:
        video = store.blobs.put(MP4_BYTES).sha256
        image = store.blobs.put(PNG_BYTES).sha256
    client = TestClient(create_app(root, make_facade(root), project_id="p"))
    return client, video, image


def test_full_body_with_sniffed_content_types(ui_project: Path) -> None:
    client, video, image = _client_and_blobs(ui_project)

    response = client.get(f"/blobs/{video}")
    assert response.status_code == 200
    assert response.content == MP4_BYTES
    assert response.headers["content-type"].startswith("video/mp4")
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["content-length"] == str(len(MP4_BYTES))

    response = client.get(f"/blobs/{image}")
    assert response.headers["content-type"].startswith("image/png")


def test_partial_content_ranges(ui_project: Path) -> None:
    client, video, _ = _client_and_blobs(ui_project)
    size = len(MP4_BYTES)

    response = client.get(f"/blobs/{video}", headers={"Range": "bytes=10-19"})
    assert response.status_code == 206
    assert response.content == MP4_BYTES[10:20]
    assert response.headers["content-range"] == f"bytes 10-19/{size}"
    assert response.headers["content-length"] == "10"

    open_ended = client.get(f"/blobs/{video}", headers={"Range": f"bytes={size - 8}-"})
    assert open_ended.status_code == 206
    assert open_ended.content == MP4_BYTES[-8:]

    suffix = client.get(f"/blobs/{video}", headers={"Range": "bytes=-16"})
    assert suffix.status_code == 206
    assert suffix.content == MP4_BYTES[-16:]
    assert suffix.headers["content-range"] == f"bytes {size - 16}-{size - 1}/{size}"

    # an end past the blob is clamped, not an error (RFC 9110)
    clamped = client.get(f"/blobs/{video}", headers={"Range": f"bytes=0-{size + 100}"})
    assert clamped.status_code == 206
    assert clamped.content == MP4_BYTES


def test_unsatisfiable_and_malformed_ranges(ui_project: Path) -> None:
    client, video, _ = _client_and_blobs(ui_project)
    size = len(MP4_BYTES)

    unsatisfiable = client.get(f"/blobs/{video}", headers={"Range": f"bytes={size}-"})
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{size}"

    backwards = client.get(f"/blobs/{video}", headers={"Range": "bytes=20-10"})
    assert backwards.status_code == 416

    # malformed ranges are ignored: full body, per RFC 9110
    malformed = client.get(f"/blobs/{video}", headers={"Range": "bytes=abc"})
    assert malformed.status_code == 200
    assert malformed.content == MP4_BYTES


def test_unknown_and_malformed_refs_are_404(ui_project: Path) -> None:
    client, _, _ = _client_and_blobs(ui_project)
    assert client.get(f"/blobs/{'0' * 64}").status_code == 404
    assert client.get("/blobs/not-a-sha").status_code == 404
