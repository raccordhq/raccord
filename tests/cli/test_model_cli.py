"""M8: the model registry CLI — scan pins weight files, verify detects drift."""

import hashlib
from pathlib import Path

import pytest
from typer.testing import CliRunner

from raccord.cli.app import app
from raccord.world.store import WorldStore

runner = CliRunner()


def _run(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, f"{args}: {result.output}"
    return result.output


def _fail(*args: str) -> str:
    result = runner.invoke(app, list(args))
    assert result.exit_code != 0, f"{args} unexpectedly succeeded: {result.output}"
    return result.output


@pytest.fixture()
def project(tmp_path: Path) -> Path:
    root = tmp_path / "movie"
    _run("init", str(root))
    return root


@pytest.fixture()
def weights(tmp_path: Path) -> Path:
    """A ComfyUI-style weights tree: roles inferred from directory names."""
    root = tmp_path / "weights"
    (root / "checkpoints").mkdir(parents=True)
    (root / "loras").mkdir()
    (root / "checkpoints" / "wan2.1-t2v.safetensors").write_bytes(b"wan-checkpoint-weights")
    (root / "loras" / "elena-id.safetensors").write_bytes(b"elena-lora-weights")
    (root / "README.txt").write_text("not a weight file", encoding="utf-8")
    return root


def test_scan_pins_weight_files_by_content_hash(project: Path, weights: Path) -> None:
    out = _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    assert "pinned 2" in out
    with WorldStore(project) as store:
        rows = {(r.role, r.name): r for r in store.registry_rows("wan2.x")}
    checkpoint = rows[("checkpoint", "wan2.1-t2v.safetensors")]
    assert checkpoint.content_hash == hashlib.sha256(b"wan-checkpoint-weights").hexdigest()
    assert checkpoint.source_path is not None
    lora = rows[("lora", "elena-id.safetensors")]
    assert lora.content_hash == hashlib.sha256(b"elena-lora-weights").hexdigest()


def test_scan_is_idempotent(project: Path, weights: Path) -> None:
    _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    out = _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    assert "pinned 0" in out
    assert "unchanged 2" in out


def test_scan_flags_drift_instead_of_repinning(project: Path, weights: Path) -> None:
    _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    (weights / "checkpoints" / "wan2.1-t2v.safetensors").write_bytes(b"tampered!")
    out = _fail("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    assert "drift" in out
    with WorldStore(project) as store:  # the original pin survives (I3)
        rows = {(r.role, r.name): r for r in store.registry_rows("wan2.x")}
    original = hashlib.sha256(b"wan-checkpoint-weights").hexdigest()
    assert rows[("checkpoint", "wan2.1-t2v.safetensors")].content_hash == original


def test_scan_flat_dir_needs_role(project: Path, tmp_path: Path) -> None:
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "model.safetensors").write_bytes(b"weights")
    out = _fail("model", "scan", str(flat), "--family", "wan2.x", "-p", str(project))
    assert "--role" in out
    _run(
        "model", "scan", str(flat), "--family", "wan2.x", "--role", "checkpoint", "-p", str(project)
    )


def test_model_list_shows_pins(project: Path, weights: Path) -> None:
    _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    out = _run("model", "list", "-p", str(project))
    assert "wan2.1-t2v.safetensors" in out
    assert "elena-id.safetensors" in out
    assert "wan2.x" in out


def test_verify_detects_tampered_weight_file(project: Path, weights: Path) -> None:
    _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    assert "ok" in _run("model", "verify", "-p", str(project))

    (weights / "loras" / "elena-id.safetensors").write_bytes(b"evil-weights")
    out = _fail("model", "verify", "-p", str(project))
    assert "drift" in out and "elena-id.safetensors" in out


def test_verify_flags_missing_file(project: Path, weights: Path) -> None:
    _run("model", "scan", str(weights), "--family", "wan2.x", "-p", str(project))
    (weights / "checkpoints" / "wan2.1-t2v.safetensors").unlink()
    out = _fail("model", "verify", "-p", str(project))
    assert "missing" in out


def test_verify_skips_rows_without_source_path(project: Path) -> None:
    with WorldStore(project) as store:
        store.register_model("fake", "checkpoint", "fake-checkpoint", "0" * 64)
    out = _run("model", "verify", "-p", str(project))
    assert "unverifiable" in out
