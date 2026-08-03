"""The command-line interface."""

from __future__ import annotations

from pathlib import Path

import pytest
from pypdf import PdfReader

from openbook import cli
from openbook.translate.fake import FakeChatModel


@pytest.fixture(autouse=True)
def fake_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``openbook translate`` use the deterministic fake engine."""
    monkeypatch.setattr(
        "openbook.translate.anthropic_model.AnthropicChatModel",
        lambda **kwargs: FakeChatModel(),
    )


def test_languages_lists_the_registry(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["languages"]) == 0
    out = capsys.readouterr().out
    assert "Japanese" in out and "日本語" in out
    assert "right-to-left" in out
    assert "Any other language name also works" in out


def test_inspect_describes_the_parsed_book(
    tmp_path: Path, plain_bytes: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "lantern.txt"
    source.write_bytes(plain_bytes)
    assert cli.main(["inspect", str(source)]) == 0
    out = capsys.readouterr().out
    assert "Chapters" in out
    assert "CHAPTER I" in out
    assert "paragraph" in out


def test_translate_writes_a_pdf(
    tmp_path: Path, plain_bytes: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "lantern.txt"
    source.write_bytes(plain_bytes)
    target = tmp_path / "out.pdf"

    assert cli.main(["translate", str(source), "--to", "French", "-o", str(target)]) == 0

    assert target.is_file()
    assert len(PdfReader(str(target)).pages) >= 2
    assert str(target) in capsys.readouterr().out


def test_translate_can_emit_every_format(tmp_path: Path, plain_bytes: bytes) -> None:
    source = tmp_path / "lantern.txt"
    source.write_bytes(plain_bytes)
    target = tmp_path / "out.pdf"

    code = cli.main(
        [
            "translate",
            str(source),
            "--to",
            "Japanese",
            "-o",
            str(target),
            "--format",
            "pdf,markdown,html,text",
        ]
    )
    assert code == 0
    for suffix in (".pdf", ".md", ".html", ".txt"):
        assert target.with_suffix(suffix).is_file()


def test_translate_defaults_the_output_path(tmp_path: Path, plain_bytes: bytes) -> None:
    source = tmp_path / "lantern.txt"
    source.write_bytes(plain_bytes)
    assert cli.main(["translate", str(source), "--to", "German"]) == 0
    assert (tmp_path / "lantern.de.pdf").is_file()


def test_translate_rejects_a_missing_file(tmp_path: Path) -> None:
    assert cli.main(["translate", str(tmp_path / "nope.txt"), "--to", "French"]) == 2


def test_translate_rejects_an_unknown_format(tmp_path: Path, plain_bytes: bytes) -> None:
    source = tmp_path / "lantern.txt"
    source.write_bytes(plain_bytes)
    assert cli.main(["translate", str(source), "--to", "French", "--format", "epub"]) == 2


def test_unreadable_book_exits_cleanly(
    tmp_path: Path, not_a_book: bytes, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "data.zip"
    source.write_bytes(not_a_book)
    assert cli.main(["translate", str(source), "--to", "French"]) == 1
    assert "openbook:" in capsys.readouterr().err
