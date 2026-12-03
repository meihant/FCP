"""Migrate a SQLite entry database from WAL journal mode to DELETE.

Some SQLite entry databases use WAL journal mode.  Opening such a database
with ``immutable=1`` (as ``_open_readonly_db`` does) silently ignores any
uncheckpointed WAL data, which can serve stale results.

This script checkpoints any pending WAL data into the main database file and
switches the journal mode to DELETE, making the database safe for immutable
readers.  If the database is already in DELETE (or any non-WAL) mode, the
script does nothing.

Usage:
    uv run src/lmlm/index/large_scale_index/migrate_sqlite_journal.py \
        --db_path /path/to/entries.db
"""

import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path

import pyrallis
from loguru import logger


@dataclass
class MigrateConfig:
    db_path: Path


def migrate_journal_mode(db_path: Path) -> None:
    """Checkpoint WAL data and switch *db_path* to DELETE journal mode.

    Does nothing if the database already uses a non-WAL journal mode.
    """
    if not db_path.exists():
        logger.error(f"Database not found: {db_path}")
        sys.exit(1)

    conn = sqlite3.connect(str(db_path))
    try:
        current_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        if current_mode.lower() != "wal":
            logger.info(f"Journal mode is already '{current_mode}', nothing to do.")
            return

        logger.info("WAL mode detected — checkpointing and switching to DELETE...")
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.commit()
        logger.info("Migration complete.")
    finally:
        conn.close()


if __name__ == "__main__":
    @pyrallis.wrap()
    def main(config: MigrateConfig) -> None:
        migrate_journal_mode(config.db_path)

    main()
