"""The HTTP API and the job lifecycle, driven against the fake engine."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from openbook.config import Settings
from openbook.translate.fake import FakeChatModel
from openbook.web.app import create_app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """A test client whose jobs translate with the fake engine."""
    settings = Settings(work_dir=tmp_path / "jobs", api_key=None, concurrency=2, batch_chars=800)
    app = create_app(settings, model_factory=FakeChatModel)
    with TestClient(app) as test_client:
        yield test_client


def _wait(client: TestClient, job_id: str, timeout: float = 30.0) -> dict:
    """Poll a job until it reaches a terminal state."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        payload = client.get(f"/api/jobs/{job_id}").json()
        if payload["status"] in ("done", "failed"):
            return payload
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish: {payload}")


def test_index_serves_the_ui(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "OpenBook" in response.text
    assert "/api/jobs" in response.text


def test_config_lists_languages_models_and_limits(client: TestClient) -> None:
    payload = client.get("/api/config").json()
    names = {entry["name"] for entry in payload["languages"]}
    assert {"Japanese", "Arabic", "French"} <= names
    assert any(entry["rtl"] for entry in payload["languages"])
    assert payload["models"] and payload["models"][0]["id"].startswith("claude-")
    assert ".epub" in payload["extensions"] and ".pdf" in payload["extensions"]
    assert payload["ready"] is True


def test_health_reports_engine_state(client: TestClient) -> None:
    payload = client.get("/api/health").json()
    assert payload["status"] == "ok"
    assert payload["engine_configured"] is True


def test_upload_translates_and_produces_a_downloadable_pdf(
    client: TestClient, epub_bytes: bytes
) -> None:
    response = client.post(
        "/api/jobs",
        data={"language": "French"},
        files={"file": ("lantern.epub", epub_bytes, "application/epub+zip")},
    )
    assert response.status_code == 202
    job_id = response.json()["id"]

    job = _wait(client, job_id)
    assert job["status"] == "done", job.get("error")
    assert job["fraction"] == 1.0
    assert job["chapters"] >= 2
    assert job["pages"] >= 1
    assert job["segments_failed"] == 0
    assert set(job["outputs"]) == {"pdf", "markdown", "html", "text"}

    pdf = client.get(f"/api/jobs/{job_id}/download/pdf")
    assert pdf.status_code == 200
    assert pdf.headers["content-type"] == "application/pdf"
    assert pdf.content.startswith(b"%PDF")

    tmp = Path(client.app.state.settings.work_dir) / job_id
    written = next(tmp.glob("*.pdf"))
    assert len(PdfReader(str(written)).pages) == job["pages"]

    for fmt in ("markdown", "html", "text"):
        other = client.get(f"/api/jobs/{job_id}/download/{fmt}")
        assert other.status_code == 200 and other.content.strip()


def test_pasted_text_is_accepted(client: TestClient) -> None:
    response = client.post(
        "/api/jobs",
        data={
            "language": "Japanese",
            "text": "CHAPTER I\n\nThe lighthouse was cold.\n\nShe lit it anyway.",
            "title": "Pasted",
        },
    )
    assert response.status_code == 202
    job = _wait(client, response.json()["id"])
    assert job["status"] == "done", job.get("error")
    assert job["title"]


def test_free_form_language_is_accepted(client: TestClient) -> None:
    response = client.post(
        "/api/jobs", data={"language": "Middle Egyptian", "text": "A short passage."}
    )
    job = _wait(client, response.json()["id"])
    assert job["status"] == "done", job.get("error")
    assert job["target_language"] == "Middle Egyptian"


def test_rtl_languages_are_flagged_for_the_ui(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"language": "Arabic", "text": "A short passage."})
    assert response.json()["rtl"] is True


def test_request_without_a_book_is_rejected(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"language": "French"})
    assert response.status_code == 400
    assert "paste" in response.json()["detail"].lower()


def test_blank_language_is_rejected(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"language": "   ", "text": "Something."})
    assert response.status_code == 400


def test_unknown_model_is_rejected(client: TestClient) -> None:
    response = client.post(
        "/api/jobs", data={"language": "French", "text": "Hi.", "model": "gpt-9"}
    )
    assert response.status_code == 400


def test_oversized_upload_is_rejected(tmp_path: Path) -> None:
    settings = Settings(work_dir=tmp_path / "jobs", max_upload_bytes=64)
    app = create_app(settings, model_factory=FakeChatModel)
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs",
            data={"language": "French"},
            files={"file": ("big.txt", b"x" * 500, "text/plain")},
        )
    assert response.status_code == 413


def test_unreadable_file_fails_the_job_not_the_server(
    client: TestClient, not_a_book: bytes
) -> None:
    response = client.post(
        "/api/jobs",
        data={"language": "French"},
        files={"file": ("data.zip", not_a_book, "application/zip")},
    )
    job = _wait(client, response.json()["id"])
    assert job["status"] == "failed"
    assert job["error"]
    # The server is still healthy afterwards.
    assert client.get("/api/health").json()["status"] == "ok"


def test_missing_job_returns_404(client: TestClient) -> None:
    assert client.get("/api/jobs/deadbeef").status_code == 404
    assert client.get("/api/jobs/deadbeef/download/pdf").status_code == 404


def test_download_of_an_unfinished_job_returns_404(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"language": "French", "text": "Hi."})
    job_id = response.json()["id"]
    assert client.get(f"/api/jobs/{job_id}/download/nonsense").status_code == 404


def test_download_format_cannot_escape_the_job_directory(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"language": "French", "text": "Hi."})
    job_id = response.json()["id"]
    _wait(client, job_id)
    for attack in ("..%2f..%2fetc%2fpasswd", "....//etc/passwd"):
        assert client.get(f"/api/jobs/{job_id}/download/{attack}").status_code == 404


def test_jobs_can_be_listed_and_deleted(client: TestClient) -> None:
    response = client.post("/api/jobs", data={"language": "French", "text": "Hi there."})
    job_id = response.json()["id"]
    _wait(client, job_id)

    assert any(job["id"] == job_id for job in client.get("/api/jobs").json()["jobs"])
    directory = Path(client.app.state.settings.work_dir) / job_id
    assert directory.is_dir()

    assert client.delete(f"/api/jobs/{job_id}").status_code == 204
    assert client.get(f"/api/jobs/{job_id}").status_code == 404
    assert not directory.exists()


def test_server_starts_without_an_api_key(tmp_path: Path) -> None:
    """A missing key must fail the job, not prevent the server from booting."""
    app = create_app(Settings(work_dir=tmp_path / "jobs", api_key=None))
    with TestClient(app) as client:
        assert client.get("/api/health").json()["engine_configured"] is False
        assert client.get("/api/config").json()["ready"] is False
        response = client.post("/api/jobs", data={"language": "French", "text": "Hi."})
        assert response.status_code == 202
        job = _wait(client, response.json()["id"])
        assert job["status"] == "failed"
        assert "ANTHROPIC_API_KEY" in (job["error"] or "")
