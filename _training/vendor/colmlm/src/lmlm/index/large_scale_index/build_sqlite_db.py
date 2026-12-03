"""Build a SQLite database from shard entry files for fast search-result resolution.

Given a directory of sharded embeddings (the same ``embeddings_base_dir`` used by
``build_index``), this script reads all ``*_entries.jsonl`` files and inserts them
into a SQLite database indexed by entry ID.  The resulting database can be used by
any ``LargeScaleIndex`` (regardless of how its FAISS index was built) to resolve
search results without loading shard files from disk at query time.

Architecture:
    - Multiple **reader worker processes** load and parse JSONL entry files
      concurrently (bypasses the GIL for CPU-bound JSON parsing).
    - The **main process** collects results as they complete and inserts rows
      into SQLite in batches for maximum write throughput.
    - At most ``max_pending_files`` results are buffered in memory at a time,
      preventing OOM when readers are faster than the writer.

Usage:
    uv run src/lmlm/index/large_scale_index/build_sqlite_db.py \\
        --config_path config.yaml
"""

import json
import multiprocessing as mp
import sqlite3
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
from dataclasses import dataclass
from pathlib import Path

import pyrallis
from loguru import logger
from tqdm import tqdm

from lmlm.index.large_scale_index.embedding_workers.task import ENTRIES_SUFFIX


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BuildSQLiteConfig:
    """Configuration for building the entry SQLite database."""

    embeddings_base_dir: Path
    """Root directory containing sharded embeddings (``*_entries.jsonl`` files).
    Searched recursively."""

    output_db_path: Path
    """Path for the output SQLite database file."""

    num_reader_workers: int = 8
    """Number of processes that read JSONL entry files concurrently."""

    max_pending_files: int = 0
    """Maximum number of file results buffered in memory.  Set to 0
    (default) to use ``2 * num_reader_workers``.  Keeping this low
    prevents memory blow-up when readers are faster than the writer."""

    write_batch_size: int = 10_000
    """Number of rows per INSERT batch."""

    page_size: int = 8192
    """SQLite page size (bytes). Larger pages improve sequential scan speed."""


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_entry_files(base_dir: Path) -> list[Path]:
    """Recursively find all ``*_entries.jsonl`` files under *base_dir*."""
    return sorted(base_dir.rglob(f"*{ENTRIES_SUFFIX}"))


# ---------------------------------------------------------------------------
# Reader worker (runs in a subprocess)
# ---------------------------------------------------------------------------

def _read_entries_file(entries_path: str) -> list[tuple[str, str]]:
    """Read a single JSONL entries file and return ``(entry_id, json_line)`` pairs.

    Runs in a worker process so the JSON parsing is truly parallel.
    """
    rows: list[tuple[str, str]] = []
    with open(entries_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            entry_id = entry.get("id")
            if entry_id is None:
                continue
            rows.append((str(entry_id), line))
    return rows


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_sqlite_db(config: BuildSQLiteConfig) -> Path:
    """Build the SQLite entry database from shard files.

    Returns the path to the created database.
    """
    base_dir = Path(config.embeddings_base_dir)
    db_path = Path(config.output_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Discover entry files
    entry_files = discover_entry_files(base_dir)
    if not entry_files:
        raise RuntimeError(f"No entry files (*{ENTRIES_SUFFIX}) found under {base_dir}")
    logger.info(f"Discovered {len(entry_files)} entry files under {base_dir}")

    # Create database and schema
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    conn.execute(f"PRAGMA page_size = {config.page_size}")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute(
        "CREATE TABLE entries ("
        "  entry_id TEXT PRIMARY KEY,"
        "  data TEXT NOT NULL"
        ")"
    )
    conn.commit()

    # -- Read (processes) → Write (main thread) with bounded buffering --
    total_entries_read = 0
    total_inserted = 0
    batch: list[tuple[str, str]] = []
    batch_size = config.write_batch_size

    num_workers = min(config.num_reader_workers, len(entry_files), mp.cpu_count())
    max_pending = config.max_pending_files if config.max_pending_files > 0 else 2 * num_workers

    read_pbar = tqdm(total=len(entry_files), desc="Read (files)", unit="file", position=0)
    write_pbar = tqdm(total=0, desc="Write (rows)", unit="row", position=1)

    def _flush_batch() -> None:
        nonlocal total_inserted, batch
        while len(batch) >= batch_size:
            chunk = batch[:batch_size]
            batch = batch[batch_size:]
            conn.executemany(
                "INSERT OR IGNORE INTO entries (entry_id, data) VALUES (?, ?)",
                chunk,
            )
            conn.commit()
            total_inserted += len(chunk)
            write_pbar.update(len(chunk))

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        file_iter = iter(enumerate(entry_files))
        pending: set = set()

        # Seed the pool up to max_pending
        for _ in range(min(max_pending, len(entry_files))):
            idx, ef = next(file_iter)
            pending.add(pool.submit(_read_entries_file, str(ef)))

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)

            for future in done:
                rows = future.result()
                total_entries_read += len(rows)
                batch.extend(rows)
                read_pbar.update(1)

                # Submit the next file (if any) to keep the pipeline full
                try:
                    idx, ef = next(file_iter)
                    pending.add(pool.submit(_read_entries_file, str(ef)))
                except StopIteration:
                    pass

            _flush_batch()

    # Flush remaining partial batch
    if batch:
        conn.executemany(
            "INSERT OR IGNORE INTO entries (entry_id, data) VALUES (?, ?)",
            batch,
        )
        conn.commit()
        total_inserted += len(batch)
        write_pbar.update(len(batch))

    read_pbar.close()
    write_pbar.close()

    logger.info(
        f"Read {total_entries_read:,} entries from {len(entry_files)} files, "
        f"inserted {total_inserted:,} unique rows"
    )

    # Analyze for query planner
    conn.execute("ANALYZE")
    conn.commit()

    # Switch from WAL back to DELETE journal mode before closing.  This forces
    # a full WAL checkpoint and removes the WAL file, which is required for
    # readers that open the database with immutable=1 (immutable mode skips
    # WAL processing entirely and would serve stale data if a WAL file lingers).
    conn.execute("PRAGMA journal_mode = DELETE")
    conn.commit()
    conn.close()

    db_size_mb = db_path.stat().st_size / (1024 * 1024)
    logger.info(f"Database saved to {db_path} ({db_size_mb:.1f} MB)")

    return db_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: BuildSQLiteConfig):
    logger.info("=" * 60)
    logger.info("BUILD SQLITE ENTRY DATABASE")
    logger.info("=" * 60)
    logger.info(f"Embeddings base dir: {config.embeddings_base_dir}")
    logger.info(f"Output DB path:      {config.output_db_path}")
    logger.info(f"Reader workers:      {config.num_reader_workers}")
    logger.info(f"Write batch size:    {config.write_batch_size}")

    build_sqlite_db(config)

    logger.info("Done.")


if __name__ == "__main__":
    main()
