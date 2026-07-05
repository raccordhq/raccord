"""SQLite bootstrap: WAL, schema v1, migration stub."""

import sqlite3
from pathlib import Path

import pytest

import raccord.world.db as db_module
from raccord.core.errors import MigrationError, SchemaVersionError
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
    "verdicts_feedback",
    "model_registry",
    "jobs",
    "job_deps",
}


def _tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {row["name"] for row in rows}


def test_open_creates_latest_schema(tmp_project: Path) -> None:
    conn = open_db(tmp_project / "world.db")
    try:
        version = int(conn.execute("PRAGMA user_version").fetchone()[0])
        assert version == db_module.LATEST_SCHEMA_VERSION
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
        version = int(second.execute("PRAGMA user_version").fetchone()[0])
        assert version == db_module.LATEST_SCHEMA_VERSION
        row = second.execute("SELECT title FROM scenes WHERE id = 's1'").fetchone()
        assert row["title"] == "opening"
    finally:
        second.close()


def test_v1_database_upgrades_to_v2_preserving_rows(tmp_project: Path) -> None:
    """A database left at v1 by an M1 build migrates forward without data loss."""
    path = tmp_project / "world.db"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(db_module._migrations()[0])  # v1 schema only
    conn.execute("PRAGMA user_version = 1")
    conn.execute(
        "INSERT INTO model_registry (id, family, role, content_hash, capabilities) "
        "VALUES ('m1', 'wan2.x', 'checkpoint', 'abc', '{}')"
    )
    conn.commit()
    conn.close()

    upgraded = open_db(path)
    try:
        version = int(upgraded.execute("PRAGMA user_version").fetchone()[0])
        assert version == db_module.LATEST_SCHEMA_VERSION
        row = upgraded.execute("SELECT * FROM model_registry WHERE id = 'm1'").fetchone()
        assert row["content_hash"] == "abc"
        assert row["name"] == ""  # new column, default applied
        assert row["weight"] == 1.0
        assert row["entity_id"] is None
    finally:
        upgraded.close()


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


def test_failed_migration_rolls_back_atomically(
    tmp_project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mid-script failure must leave version AND schema at the prior state."""
    path = tmp_project / "world.db"
    open_db(path).close()  # apply all current migrations
    latest = db_module.LATEST_SCHEMA_VERSION
    original = db_module._migrations()
    bad_next = "CREATE TABLE extra1 (x INTEGER);\nCREATE TABLE broken syntax error;\n"
    monkeypatch.setattr(db_module, "_migrations", lambda: [*original, bad_next])

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        with pytest.raises(MigrationError):
            migrate(conn)
        assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == latest
        assert "extra1" not in _tables(conn)  # partial DDL rolled back
    finally:
        conn.close()
    # with the bad migration gone, the database opens cleanly (no bricking)
    monkeypatch.undo()
    open_db(path).close()
