"""Convert a faiss_id_to_entry_id.txt mapping into a SQLite database.

Given an existing ``faiss_id_to_entry_id.txt`` (one entry-id per line; line
``i`` == FAISS integer id ``i``; empty line == no entry), build the
corresponding ``faiss_id_to_entry_id.db`` SQLite database keyed by faiss id.
The resulting DB is a RAM-light drop-in for the in-memory mapping list used by
``LargeScaleIndex`` / ``ShardedIndexSearcher`` on the SQLite resolution path.

The input is streamed line-by-line, so memory stays constant regardless of
file size.

A single-row ``mapping_meta`` table records the number of ``.txt`` lines
consumed (the FAISS id space size).  At search time the reader cross-checks
this value against ``manifest.total_vectors`` and refuses to serve a stale or
mismatched ``.db`` rather than silently dropping valid results.

Usage:
    uv run src/lmlm/index/large_scale_index/build_id_mapping_sqlite_db.py \\
        --config_path config.yaml
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis
from loguru import logger
from tqdm import tqdm

from lmlm.index.large_scale_index.build_index import (
    ENTRY_ID_MAPPING_DB_FILENAME,
    ENTRY_ID_MAPPING_FILENAME,
)


@dataclass
class BuildIdMappingSQLiteConfig:
    """Configuration for building the faiss_id → entry_id SQLite database."""

    input_txt_path: Path
    """Path to an existing ``faiss_id_to_entry_id.txt`` file."""

    output_db_path: Optional[Path] = None
    """Path for the output SQLite database.  Defaults to
    ``faiss_id_to_entry_id.db`` next to ``input_txt_path``."""

    write_batch_size: int = 100_000
    """Number of rows per INSERT batch."""

    page_size: int = 8192
    """SQLite page size (bytes). Larger pages improve sequential scan speed."""


def build_id_mapping_sqlite_db(config: BuildIdMappingSQLiteConfig) -> Path:
    """Build the faiss_id → entry_id SQLite DB.  Returns the DB path."""
    input_path = Path(config.input_txt_path)
    if not input_path.exists():
        raise FileNotFoundError(f"Input mapping file not found: {input_path}")
    if input_path.name != ENTRY_ID_MAPPING_FILENAME:
        logger.warning(
            f"Input file name is {input_path.name!r}, expected "
            f"{ENTRY_ID_MAPPING_FILENAME!r}; proceeding anyway."
        )

    if config.output_db_path is not None:
        db_path = Path(config.output_db_path)
    else:
        db_path = input_path.parent / ENTRY_ID_MAPPING_DB_FILENAME
    db_path.parent.mkdir(parents=True, exist_ok=True)

    if db_path.exists():
        db_path.unlink()
    wal_path = db_path.with_suffix(db_path.suffix + "-wal")
    if wal_path.exists():
        wal_path.unlink()
    # Also drop any stale shared-memory header so the fresh DB does not
    # inherit a -shm file from a previous (possibly interrupted) build.
    shm_path = db_path.with_suffix(db_path.suffix + "-shm")
    if shm_path.exists():
        shm_path.unlink()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(f"PRAGMA page_size = {config.page_size}")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute(
            "CREATE TABLE id_mapping ("
            "  faiss_id INTEGER PRIMARY KEY,"
            "  entry_id TEXT NOT NULL"
            ")"
        )
        # Single-row metadata table recording how many ``.txt`` lines were
        # consumed (== the FAISS id space size).  The reader cross-checks this
        # against ``manifest.total_vectors`` so a stale or mismatched ``.db``
        # cannot silently mis-bound ``valid_mask`` and drop valid results.
        conn.execute("CREATE TABLE mapping_meta (key TEXT PRIMARY KEY, value INTEGER)")
        conn.commit()

        batch: list[tuple[int, str]] = []
        total_lines = 0
        total_inserted = 0

        def _flush() -> None:
            nonlocal total_inserted, batch
            if not batch:
                return
            conn.executemany(
                "INSERT INTO id_mapping (faiss_id, entry_id) VALUES (?, ?)",
                batch,
            )
            conn.commit()
            total_inserted += len(batch)
            batch = []

        logger.info(
            f"Streaming {input_path} (size "
            f"{input_path.stat().st_size / (1024 ** 3):.1f} GB); one line == one "
            f"FAISS id.  Row count is unknown until the file is fully read."
        )
        with open(input_path, "r") as f:
            for faiss_id, line in tqdm(enumerate(f), desc="Rows", unit="row"):
                total_lines += 1
                entry_id = line.rstrip("\n")
                if not entry_id:
                    continue  # empty/missing entry -> omit row
                batch.append((faiss_id, entry_id))
                if len(batch) >= config.write_batch_size:
                    _flush()
        _flush()

        # Record the consumed line count so the reader can verify it matches
        # ``manifest.total_vectors`` and refuse a mismatched mapping DB.
        conn.execute(
            "INSERT INTO mapping_meta (key, value) VALUES ('total_lines', ?)",
            (total_lines,),
        )
        conn.commit()

        logger.info(
            f"Read {total_lines:,} lines, inserted {total_inserted:,} non-empty "
            f"rows into {db_path}"
        )

        conn.execute("ANALYZE")
        conn.commit()
        # Switch WAL → DELETE before closing: forces a checkpoint and removes
        # the -wal file so search-time readers can open the DB with
        # immutable=1.  Only on the success path; a mid-stream failure just
        # closes the connection (leaving the partial DB to be overwritten on
        # the next run) instead of finalizing a truncated mapping.
        conn.execute("PRAGMA journal_mode = DELETE")
        conn.commit()
    finally:
        conn.close()

    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    logger.info(f"Mapping database saved to {db_path} ({db_size_mb:.1f} MB)")
    return db_path


@pyrallis.wrap()
def main(config: BuildIdMappingSQLiteConfig) -> None:
    logger.info("=" * 60)
    logger.info("BUILD faiss_id → entry_id SQLITE MAPPING DATABASE")
    logger.info("=" * 60)
    logger.info(f"Input txt path:   {config.input_txt_path}")
    logger.info(f"Output DB path:   {config.output_db_path or '(auto)'}")
    logger.info(f"Write batch size: {config.write_batch_size}")

    build_id_mapping_sqlite_db(config)

    logger.info("Done.")


if __name__ == "__main__":
    main()
