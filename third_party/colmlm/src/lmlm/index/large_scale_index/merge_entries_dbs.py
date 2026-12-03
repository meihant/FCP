"""Merge one or more SQLite entry databases into a target entries DB.

Given N source databases produced by ``build_sqlite_db.py`` (each containing
an ``entries(entry_id TEXT PRIMARY KEY, data TEXT NOT NULL)`` table) and a
target database path, this script copies rows from every source into the
target using ``ATTACH DATABASE`` + ``INSERT OR IGNORE``/``INSERT OR REPLACE``.

If *target_db_path* does not yet exist, it is created with the schema
produced by ``build_sqlite_db.py``. If it exists, rows are merged in place;
its existing rows are preserved (or overwritten, see ``on_conflict``).

Behavior on entry-id collisions across DBs:
- ``on_conflict: "ignore"`` (default) keeps the row already in the target.
- ``on_conflict: "replace"`` overwrites the target row with the source row.

Pre/post-conditions matching ``build_sqlite_db.py``:
- Sources must be in non-WAL journal mode (no ``-wal`` companion file with
  data); WAL files would be ignored by the readers' ``immutable=1`` open
  path. Run ``migrate_sqlite_journal.py`` on offenders first.
- The target is left in DELETE journal mode with no ``-wal`` / ``-shm``
  companion files, so it is safe to open with ``immutable=1`` afterwards.

Usage:
    PYTHONPATH=src uv run \\
        src/lmlm/index/large_scale_index/merge_entries_dbs.py \\
        --config_path <yaml>
"""

import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Prepend the repo's `src/` to sys.path (4 .parent calls:
# large_scale_index -> index -> lmlm -> src -> repo root).
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import pyrallis
from loguru import logger


@dataclass(kw_only=True)
class MergeEntriesDbsConfig:
    """Config for ``merge_entries_dbs.py``."""

    source_db_paths: list[Path]
    """Databases to merge from. Each must exist and must be in a non-WAL
    journal mode."""

    target_db_path: Path
    """Destination database. Created with the standard schema if it doesn't
    exist; otherwise rows are merged into the existing table."""

    on_conflict: str = "ignore"
    """How to handle ``entry_id`` collisions. Must be one of:
    - ``"ignore"``: keep the row already in the target.
    - ``"replace"``: overwrite the target row with the source row."""

    page_size: int = 8192
    """SQLite page size for a newly created target. Ignored when the target
    DB already exists (SQLite locks the page size at creation time)."""

    def __post_init__(self) -> None:
        if not self.source_db_paths:
            raise ValueError("At least one source_db_paths entry is required")
        for p in self.source_db_paths:
            if not p.is_absolute():
                raise ValueError(f"source_db_paths entry must be absolute; got {p}")
        if not self.target_db_path.is_absolute():
            raise ValueError(f"target_db_path must be absolute; got {self.target_db_path}")
        if self.on_conflict not in ("ignore", "replace"):
            raise ValueError(
                f"on_conflict must be 'ignore' or 'replace'; got {self.on_conflict!r}"
            )


def _check_no_wal(db_path: Path) -> None:
    """Refuse to read a DB that has a non-empty -wal companion.

    Mirrors the guard in ``sharded_search.py``: readers open the DB with
    ``immutable=1`` and would silently skip WAL data.
    """
    wal_path = db_path.with_suffix(db_path.suffix + "-wal")
    if wal_path.exists() and wal_path.stat().st_size > 0:
        raise RuntimeError(
            f"{db_path} has a non-empty WAL file ({wal_path}); refusing to "
            f"merge from an unfinalized DB. Run migrate_sqlite_journal.py on "
            f"it first."
        )


def _validate_entries_schema(conn: sqlite3.Connection, db_label: str) -> None:
    """Validate that *conn* has an ``entries(entry_id TEXT, data TEXT)`` table.

    Catches the common foot-gun of pointing at the wrong DB file (e.g. a
    ``faiss_id_to_entry_id.db`` instead of an entries DB).
    """
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='entries'"
    ).fetchone()
    if row is None:
        raise RuntimeError(f"{db_label}: missing required 'entries' table")
    cols = {r[1] for r in conn.execute("PRAGMA table_info(entries)").fetchall()}
    missing = {"entry_id", "data"} - cols
    if missing:
        raise RuntimeError(
            f"{db_label}: 'entries' table missing column(s): {sorted(missing)}"
        )


def _create_target(target: Path, page_size: int) -> None:
    """Create a fresh target DB with the build_sqlite_db.py schema."""
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    try:
        conn.execute(f"PRAGMA page_size = {page_size}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute(
            "CREATE TABLE entries ("
            "  entry_id TEXT PRIMARY KEY,"
            "  data TEXT NOT NULL"
            ")"
        )
        conn.commit()
    finally:
        conn.close()
    logger.info(f"Created new target DB at {target} (page_size={page_size})")


def merge_entries_dbs(config: MergeEntriesDbsConfig) -> Path:
    """Merge all ``source_db_paths`` into ``target_db_path``.

    Returns the target DB path.
    """
    target = Path(config.target_db_path)
    sources = [Path(p) for p in config.source_db_paths]

    # ---- 1. Validate every source exists, has no WAL, and has the right schema ----
    for src in sources:
        if not src.exists():
            raise FileNotFoundError(f"Source DB not found: {src}")
        _check_no_wal(src)
        ro_conn = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
        try:
            _validate_entries_schema(ro_conn, str(src))
        finally:
            ro_conn.close()

    # ---- 2. Create target if missing; otherwise validate its schema ----
    if not target.exists():
        _create_target(target, config.page_size)
    else:
        _check_no_wal(target)
        ro_conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True)
        try:
            _validate_entries_schema(ro_conn, str(target))
        finally:
            ro_conn.close()

    insert_verb = "INSERT OR REPLACE" if config.on_conflict == "replace" else "INSERT OR IGNORE"
    logger.info(
        f"Merging {len(sources)} source DB(s) into {target} (on_conflict={config.on_conflict})"
    )

    # ---- 3. Open target read-write; merge each source via ATTACH + INSERT ----
    conn = sqlite3.connect(str(target))
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        # Larger page cache speeds up the primary-key index lookups that
        # INSERT OR IGNORE/REPLACE performs per source row.
        conn.execute("PRAGMA cache_size = -262144")  # 256 MB
        conn.execute("PRAGMA temp_store = MEMORY")

        # Chunk each source by entry_id range. SQLite's row-change counters
        # (sqlite3_changes / total_changes) are only updated when a statement
        # *completes*, so a single big INSERT...SELECT shows zero progress
        # until it finishes. Splitting into bounded key ranges lets each
        # chunk's rowcount become visible between chunks.
        chunk_rows = 1_000_000

        for i, src in enumerate(sources):
            logger.info(f"[{i + 1}/{len(sources)}] Merging from {src}")
            # ATTACH doesn't accept positional bind params in all SQLite builds,
            # but it accepts a single literal argument; we sanity-checked that
            # the path exists above, and any control characters in the path
            # would already have tripped the open in _check_no_wal.
            conn.execute("ATTACH DATABASE ? AS src_db", (str(src),))
            attached = True
            try:
                src_start = time.monotonic()
                last_log = src_start
                rows_inserted = 0
                last_key: str | None = None

                while True:
                    # The chunk_rows-th entry_id past last_key; None if fewer
                    # rows than that remain (i.e., this is the tail chunk).
                    if last_key is None:
                        upper_row = conn.execute(
                            "SELECT entry_id FROM src_db.entries "
                            "ORDER BY entry_id LIMIT 1 OFFSET ?",
                            (chunk_rows - 1,),
                        ).fetchone()
                    else:
                        upper_row = conn.execute(
                            "SELECT entry_id FROM src_db.entries "
                            "WHERE entry_id > ? ORDER BY entry_id "
                            "LIMIT 1 OFFSET ?",
                            (last_key, chunk_rows - 1),
                        ).fetchone()
                    tail = upper_row is None
                    upper = None if tail else upper_row[0]

                    if last_key is None and tail:
                        cur = conn.execute(
                            f"{insert_verb} INTO entries (entry_id, data) "
                            f"SELECT entry_id, data FROM src_db.entries"
                        )
                    elif last_key is None:
                        cur = conn.execute(
                            f"{insert_verb} INTO entries (entry_id, data) "
                            f"SELECT entry_id, data FROM src_db.entries "
                            f"WHERE entry_id <= ?",
                            (upper,),
                        )
                    elif tail:
                        cur = conn.execute(
                            f"{insert_verb} INTO entries (entry_id, data) "
                            f"SELECT entry_id, data FROM src_db.entries "
                            f"WHERE entry_id > ?",
                            (last_key,),
                        )
                    else:
                        cur = conn.execute(
                            f"{insert_verb} INTO entries (entry_id, data) "
                            f"SELECT entry_id, data FROM src_db.entries "
                            f"WHERE entry_id > ? AND entry_id <= ?",
                            (last_key, upper),
                        )
                    rows_inserted += cur.rowcount

                    now = time.monotonic()
                    if now - last_log >= 30.0:
                        elapsed = now - src_start
                        rate = rows_inserted / elapsed if elapsed > 0 else 0.0
                        logger.info(
                            f"  ...inserted {rows_inserted:,} rows in "
                            f"{elapsed:.0f}s ({rate:,.0f} rows/s)"
                        )
                        last_log = now

                    if tail:
                        break
                    last_key = upper

                conn.commit()
                logger.info(
                    f"  Inserted/replaced {rows_inserted:,} rows in "
                    f"{time.monotonic() - src_start:.1f}s"
                )
            finally:
                if attached:
                    conn.execute("DETACH DATABASE src_db")

        conn.execute("ANALYZE")
        conn.commit()

        # Switch WAL -> DELETE to checkpoint and remove -wal/-shm, so the
        # target is safe to open with immutable=1 at search time.
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.commit()
    finally:
        conn.close()

    size_mb = target.stat().st_size / (1024 * 1024)
    logger.info(f"Done. Target DB at {target} ({size_mb:.1f} MB)")
    return target


@pyrallis.wrap()
def main(config: MergeEntriesDbsConfig) -> None:
    logger.info("=" * 60)
    logger.info("MERGE ENTRIES DATABASES")
    logger.info("=" * 60)
    logger.info(f"Target DB:    {config.target_db_path}")
    for i, p in enumerate(config.source_db_paths):
        logger.info(f"  Source[{i}]: {p}")
    logger.info(f"on_conflict:  {config.on_conflict}")

    merge_entries_dbs(config)


if __name__ == "__main__":
    main()
