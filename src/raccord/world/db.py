"""SQLite bootstrap and migrations (WAL, PRAGMA user_version)."""

import sqlite3
from importlib import resources
from pathlib import Path

from raccord.core.errors import MigrationError, SchemaVersionError


def open_db(path: Path | str) -> sqlite3.Connection:
    """Open a raccord world database, creating/migrating the schema as needed.

    WAL journal mode and foreign keys are enabled on every connection.
    """
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> None:
    """Bring the schema up to the latest version.

    Each migration step is atomic: its statements and the ``user_version``
    bump share one immediate transaction, so a crash or failing script
    leaves the database exactly at the previous version. ``BEGIN IMMEDIATE``
    also serializes concurrent first opens — the loser re-reads
    ``user_version`` inside its own transaction and skips finished steps.

    Raises:
        SchemaVersionError: If the database is newer than this build.
        MigrationError: If a migration script fails (the step rolls back).
    """
    migrations = _migrations()
    latest = len(migrations)
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version > latest:
        raise SchemaVersionError(
            f"database is at schema v{version}; this build understands up to v{latest}"
        )
    if version == latest:
        return
    previous_isolation = conn.isolation_level
    conn.isolation_level = None  # manual transaction control below
    try:
        while True:
            conn.execute("BEGIN IMMEDIATE")
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version >= latest:
                conn.execute("COMMIT")
                return
            try:
                for statement in _statements(migrations[version]):
                    conn.execute(statement)
                conn.execute(f"PRAGMA user_version = {version + 1:d}")
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                conn.execute("ROLLBACK")
                raise MigrationError(f"migration to schema v{version + 1} failed: {exc}") from exc
    finally:
        conn.isolation_level = previous_isolation


def _migrations() -> list[str]:
    def read(name: str) -> str:
        return (resources.files("raccord.world") / name).read_text(encoding="utf-8")

    return [
        read("schema.sql"),
        read("schema_v2.sql"),
        read("schema_v3.sql"),
        read("schema_v4.sql"),
        read("schema_v5.sql"),
        read("schema_v6.sql"),
        read("schema_v7.sql"),
    ]


LATEST_SCHEMA_VERSION = len(_migrations())


def _statements(script: str) -> list[str]:
    """Split a SQL script into executable statements.

    ``executescript`` cannot be used inside a transaction (it force-commits),
    so migration scripts are split with ``sqlite3.complete_statement`` and
    executed one by one.
    """
    statements: list[str] = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            statements.append(buffer.strip())
            buffer = ""
    trailing = [ln for ln in buffer.splitlines() if ln.strip() and not ln.strip().startswith("--")]
    if trailing:
        statements.append(buffer.strip())
    return statements
