"""SQLite bootstrap: WAL, schema v1, migration stub."""

import sqlite3
from pathlib import Path

import pytest

from raccord.core.errors import SchemaVersionError
from raccord.world.db import migrate, open_db

EXPECTED_TABLES = {
    "entities",
    "entity_states",
    "reference_images",
    "embeddings",
    "world_events",
    "rules",
    "scenes",
    "shots",
    "takes",
    "verdicts",
    "model_registry",
}


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row["name"] for row in rows}


def test_open_creates_schema_v1(tmp_project: Path) -> None:
    conn = open_db(tmp_project / "world.db")
    try:
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == 1
        assert _tables(conn) >= EXPECTED_TABLES
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    finally:
        conn.close()


def test_reopen_is_a_noop(tmp_project: Path) -> None:
    path = tmp_project / "world.db"
    first = open_db(path)
    first.execute("INSERT INTO scenes (id, number, title) VALUES ('s1', 1, 'opening')")
    first.commit()
    first.close()
    second = open_db(path)
    try:
        assert int(second.execute("PRAGMA user_version").fetchone()[0]) == 1
        row = second.execute("SELECT title FROM scenes WHERE id = 's1'").fetchone()
        assert row["title"] == "opening"
    finally:
        second.close()


def test_newer_schema_rejected(tmp_project: Path) -> None:
    path = tmp_project / "world.db"
    open_db(path).close()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA user_version = 99")
    try:
        with pytest.raises(SchemaVersionError):
            migrate(conn)
    finally:
        conn.close()
