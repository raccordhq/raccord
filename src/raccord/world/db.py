"""SQLite bootstrap and migrations (WAL, PRAGMA user_version)."""

import sqlite3
from importlib import resources
from pathlib import Path

from raccord.core.errors import SchemaVersionError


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

    Migration stub: scripts are applied sequentially, script ``i`` migrating
    ``user_version`` ``i`` to ``i + 1``. Currently there is only v1.

    Raises:
        SchemaVersionError: If the database is newer than this build.
    """
    migrations = _migrations()
    latest = len(migrations)
    version = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if version > latest:
        raise SchemaVersionError(
            f"database is at schema v{version}; this build understands up to v{latest}"
        )
    while version < latest:
        conn.executescript(migrations[version])
        version += 1
        conn.execute(f"PRAGMA user_version = {version:d}")
    conn.commit()


def _migrations() -> list[str]:
    schema_v1 = (resources.files("raccord.world") / "schema.sql").read_text(encoding="utf-8")
    return [schema_v1]
