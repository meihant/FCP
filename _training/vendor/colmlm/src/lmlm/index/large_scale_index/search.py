"""Search interface for large-scale FAISS indices built by ``build_index``.

Combines a FAISS index with the shard manifest to resolve search results
back to the original entry metadata (fact spans, questions, etc.) stored
in the per-shard ``_entries.jsonl`` files.

When an optional SQLite entry database is provided (built by
``build_sqlite_db``), metadata resolution uses threaded read-only
connections with ``immutable=1``.  Each thread opens one connection and
reuses it across all its batches; connections are closed when the
fetch call completes.

When ``num_resolve_workers > 0``, shard-file resolution reads only the
needed lines from each shard in parallel using a persistent process pool,
avoiding the cost of loading entire shard files.

Usage:
    from lmlm.index.large_scale_index.search import LargeScaleIndex
    index = LargeScaleIndex.load("/path/to/built_index")
    results = index.search(query_vectors, top_k=10)
"""

import json
import multiprocessing as mp
import sqlite3
import threading
import urllib.parse
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from typing import Optional, Union

from lmlm.index.index_loading_config import DbResolutionConfig

_SPAWN_CTX = mp.get_context("spawn")

import numpy as np
from loguru import logger
from tqdm import tqdm

from lmlm.index.core import DenseIndex, SearchResult
from lmlm.index.large_scale_index.build_index import (
    ENTRY_ID_MAPPING_DB_FILENAME,
    ENTRY_ID_MAPPING_FILENAME,
    IndexManifest,
)
from lmlm.index.searchable import SearchableIndex

# Maximum number of SQL placeholders per query (safe for all SQLite builds).
_SQL_BATCH_SIZE = 900

# Memory-mapped I/O size for SQLite read-only connections.
_MMAP_SIZE_BYTES = 1024 * 1024 * 1024


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _open_readonly_db(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database in read-only immutable mode with optimized PRAGMAs.

    The ``immutable=1`` flag tells SQLite the file will never change, which
    skips all locking and journal overhead -- the fastest read path available.

    Precondition: ``immutable=1`` requires the database file to be fully
    checkpointed with no WAL file present.  ``build_sqlite_db.py`` handles
    this by switching from WAL to DELETE journal mode before closing, which
    forces a checkpoint and removes the WAL file.

    Each thread opens one connection via this helper and reuses it for all
    its batches.  With ``immutable=1`` multiple concurrent readers are safe
    and incur no locking overhead.
    """
    # Write-path PRAGMAs (journal_mode, synchronous) are managed by build_sqlite_db.py, not here.
    escaped = urllib.parse.quote(str(db_path), safe="/")
    uri = f"file:{escaped}?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    # 8 MB page cache per connection.
    conn.execute("PRAGMA cache_size = -8192")
    conn.execute(f"PRAGMA mmap_size = {_MMAP_SIZE_BYTES}")  # 256 MB memory-mapped I/O
    conn.execute("PRAGMA temp_store = MEMORY")
    return conn


def _parse_json_batch(batch: list[tuple[str, str]]) -> dict[str, dict]:
    """Parse a batch of ``(entry_id, raw_json_str)`` tuples into dicts.

    Must be a module-level function (not a closure) so it is picklable by
    the multiprocessing machinery.

    Args:
        batch: List of ``(entry_id, raw_json_string)`` pairs.

    Returns:
        Dict mapping ``entry_id -> parsed dict``.
    """
    return {entry_id: json.loads(data) for entry_id, data in batch}



def _read_shard_ids_worker(args: tuple[str, int]) -> tuple[int, list[str]]:
    """Worker: read entry IDs from a shard JSONL file.

    Designed to run in a subprocess to bypass the GIL during JSON parsing.

    Args:
        args: Tuple of ``(shard_entries_path, start_id)``.

    Returns:
        ``(start_id, ids)`` where ``ids`` is the list of entry-ID strings.
    """
    shard_entries_path, start_id = args
    ids: list[str] = []
    with open(shard_entries_path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.append(str(json.loads(line).get("id", "")))
    return start_id, ids


def load_faiss_id_to_entry_id(index_dir: Path) -> Optional[list[str]]:
    """Load a pre-built faiss_id→entry_id mapping from disk.

    Looks for the mapping file (``faiss_id_to_entry_id.txt``) saved by
    ``build_index`` alongside the index.  Returns ``None`` if the file
    does not exist.
    """
    mapping_path = Path(index_dir) / ENTRY_ID_MAPPING_FILENAME
    if not mapping_path.exists():
        return None
    with open(mapping_path, "r") as f:
        return [line.rstrip("\n") for line in f]


def get_faiss_id_to_entry_id(
        index_dir: Optional[Path],
        manifest: IndexManifest,
        num_workers: int = 8,
) -> list[Optional[str]]:
    """Load or build the faiss_id→entry_id mapping.

    Tries to load a pre-built mapping file from *index_dir* first.
    Falls back to building from manifest shard entry files and saves
    the result to *index_dir* for future use when *index_dir* is provided.
    """
    if index_dir is not None:
        loaded = load_faiss_id_to_entry_id(index_dir)
        if loaded is not None:
            logger.info(
                f"Loaded pre-built faiss_id→entry_id mapping "
                f"({len(loaded):,} entries) from {index_dir}"
            )
            return loaded
    logger.info("No pre-built mapping found, building from shard entry files...")
    save_path = Path(index_dir) / ENTRY_ID_MAPPING_FILENAME if index_dir is not None else None
    return build_faiss_id_to_entry_id(manifest, num_workers=num_workers, save_path=save_path)


class SqliteFaissIdMapping:
    """Read-only, RAM-light faiss_id → entry_id mapping backed by SQLite.

    Drop-in replacement for the in-memory ``list[Optional[str]]``: supports
    ``len(mapping)`` (== ``manifest.total_vectors``, computed without scanning
    rows) and ``mapping[faiss_id]`` returning the entry-id ``str`` or ``None``
    when the id is missing/empty or out of range (never raises).

    Built by ``build_id_mapping_sqlite_db.py``.  Schema:
    ``id_mapping(faiss_id INTEGER PRIMARY KEY, entry_id TEXT NOT NULL)``;
    empty/missing entries are simply absent from the table.
    """

    def __init__(self, db_path: Path, total_vectors: int):
        # Set first so the early WAL-guard raise below leaves a well-defined
        # attribute and ``close()``/``__del__`` need not rely on broad
        # exception suppression to tolerate a half-built instance.
        self._conn: Optional[sqlite3.Connection] = None
        self._db_path = Path(db_path)
        self._total = total_vectors
        # Reader-side WAL guard (size-based, search.py style): immutable=1
        # silently ignores uncheckpointed WAL data and would serve stale rows.
        wal_path = self._db_path.with_suffix(self._db_path.suffix + "-wal")
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise RuntimeError(
                f"Mapping database {self._db_path} has an uncheckpointed WAL "
                f"file. Rebuild it with build_id_mapping_sqlite_db.py "
                f"(it finishes in DELETE journal mode)."
            )
        # Single connection, used serially from the main process.  Concurrent
        # search() on a shared index instance is unsupported with the SQLite
        # mapping; check_same_thread=False only avoids spurious errors if the
        # handle is touched from a worker thread, not a concurrency guarantee.
        self._conn = _open_readonly_db(self._db_path)
        # Consistency safeguard: the builder records the number of .txt lines
        # it consumed (the FAISS id space size) in ``mapping_meta``.  If it
        # disagrees with ``manifest.total_vectors`` the .db is stale or built
        # from a different .txt; serving it would silently mis-bound the
        # caller's ``valid_mask`` (faiss_id < len(mapping)) and drop valid
        # results, so we refuse instead.
        meta_row = self._conn.execute(
            "SELECT value FROM mapping_meta WHERE key = 'total_lines'"
        ).fetchone()
        if meta_row is None:
            raise RuntimeError(
                f"Mapping database {self._db_path} has no 'total_lines' "
                f"metadata. Rebuild it with build_id_mapping_sqlite_db.py."
            )
        db_total = int(meta_row[0])
        if db_total != total_vectors:
            raise RuntimeError(
                f"Mapping database {self._db_path} was built from "
                f"{db_total:,} faiss ids but the manifest declares "
                f"{total_vectors:,} vectors. Rebuild it from the "
                f"faiss_id_to_entry_id.txt of this index."
            )

    def __len__(self) -> int:
        """Number of FAISS ids (== ``manifest.total_vectors``)."""
        return self._total

    def __getitem__(self, faiss_id: int) -> Optional[str]:
        """Single-id lookup.  Issues one SQL query per call; prefer the
        batched ``get_many`` on the retrieval hot path."""
        if faiss_id < 0 or faiss_id >= self._total:
            return None
        row = self._conn.execute(
            "SELECT entry_id FROM id_mapping WHERE faiss_id = ?",
            (faiss_id,),
        ).fetchone()
        return row[0] if row is not None else None

    def get_many(self, faiss_ids: list[int]) -> dict[int, str]:
        """Batch point-lookup returning ``{faiss_id: entry_id}``.

        Only present, in-range ids appear in the result.
        Missing/empty ids and out-of-range ids (e.g. ``-1`` padding or
        ``>= len(mapping)``) are simply absent from the returned dict, so a
        caller can keep its existing per-id ``is None`` / falsy guards by
        doing ``result.get(fid)``.  Issues chunked ``WHERE faiss_id IN (...)``
        queries (capped at ``_SQL_BATCH_SIZE`` placeholders) instead of one
        round-trip per id, keeping the retrieval hot path off a per-row
        latency cliff.
        """
        out: dict[int, str] = {}
        in_range = [
            fid for fid in faiss_ids if 0 <= fid < self._total
        ]
        for start in range(0, len(in_range), _SQL_BATCH_SIZE):
            chunk = in_range[start:start + _SQL_BATCH_SIZE]
            placeholders = ",".join("?" * len(chunk))
            rows = self._conn.execute(
                f"SELECT faiss_id, entry_id FROM id_mapping "
                f"WHERE faiss_id IN ({placeholders})",
                chunk,
            ).fetchall()
            for fid, eid in rows:
                out[fid] = eid
        return out

    def close(self) -> None:
        """Close the underlying SQLite connection (idempotent)."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SqliteFaissIdMapping":
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the connection on context-manager exit."""
        self.close()

    def __del__(self) -> None:
        """Best-effort connection close on garbage collection."""
        try:
            self.close()
        except Exception:
            pass


def _resolve_entry_ids(
        mapping: Union[SqliteFaissIdMapping, list[Optional[str]]],
        faiss_ids: list[int],
) -> dict[int, str]:
    """Resolve many faiss ids to entry ids in one shot.

    For ``SqliteFaissIdMapping`` this dispatches to the batched
    ``get_many`` (chunked ``WHERE faiss_id IN (...)``) so the retrieval hot
    path is not a per-row latency cliff; for the in-memory list it does plain
    indexing.  Both yield ``{faiss_id: entry_id}`` containing only present,
    in-range, non-empty ids, so callers keep their ``.get(fid) is None`` /
    falsy guards unchanged.
    """
    if isinstance(mapping, SqliteFaissIdMapping):
        return mapping.get_many(faiss_ids)
    out: dict[int, str] = {}
    n = len(mapping)
    for fid in faiss_ids:
        if 0 <= fid < n:
            eid = mapping[fid]
            if eid:
                out[fid] = eid
    return out


# The .txt-fallback mapping build uses 8 reader processes by default.  Keep that
# when the caller leaves shard-file resolution multiprocessing disabled
# (num_resolve_workers == 0); otherwise honour the caller's worker count
# instead of hardcoding 8.  Public (no leading underscore) because
# ShardedIndexSearcher reuses it for the same .txt-fallback decision.
DEFAULT_TXT_BUILD_WORKERS = 8


def txt_build_workers(num_resolve_workers: int) -> int:
    """Reader-process count for the .txt-fallback mapping build."""
    return num_resolve_workers if num_resolve_workers > 0 else DEFAULT_TXT_BUILD_WORKERS


def resolve_faiss_id_to_entry_id(
        index_dir: Optional[Path],
        manifest: IndexManifest,
        use_sqlite_id_mapping: bool = False,
        num_workers: int = DEFAULT_TXT_BUILD_WORKERS,
) -> Union[SqliteFaissIdMapping, list[Optional[str]]]:
    """Centralized faiss_id → entry_id mapping resolver.

    Returns a ``SqliteFaissIdMapping`` when *use_sqlite_id_mapping* is True and
    a ``faiss_id_to_entry_id.db`` file exists in *index_dir*; otherwise falls
    back to the existing in-memory ``.txt`` path via
    ``get_faiss_id_to_entry_id`` (unchanged behaviour).

    This is the single code path used by all large-scale index constructors
    and both ``set_db_path`` methods so the SQLite-vs-txt choice is made once.
    """
    if use_sqlite_id_mapping and index_dir is not None:
        db_path = Path(index_dir) / ENTRY_ID_MAPPING_DB_FILENAME
        if db_path.exists():
            logger.info(
                f"Using SQLite-backed faiss_id→entry_id mapping from "
                f"{db_path} ({manifest.total_vectors:,} ids; .txt not loaded)"
            )
            return SqliteFaissIdMapping(db_path, manifest.total_vectors)
        logger.info(
            f"use_sqlite_id_mapping=True but {db_path} not found; "
            f"falling back to in-memory .txt mapping"
        )
    return get_faiss_id_to_entry_id(index_dir, manifest, num_workers=num_workers)


def build_faiss_id_to_entry_id(
        manifest: IndexManifest,
        num_workers: int = 8,
        save_path: Optional[Path] = None,
) -> list[Optional[str]]:
    """Build an in-memory mapping from FAISS integer ID → entry ID string.

    Iterates through all shards listed in *manifest*, reads the ``id`` field
    from each entry, and places it at the corresponding FAISS-ID position in
    the returned list.  Uses worker processes for parallel shard reads,
    bypassing the GIL during JSON parsing.

    Args:
        manifest: The index manifest (regular or merged).
        num_workers: Number of reader processes.
        save_path: If provided, write the mapping to this path as a
            plain-text file (one entry ID per line) for future reuse.

    Returns:
        A list of length ``manifest.total_vectors`` where
        ``result[faiss_id]`` is the entry-ID string (or ``None`` if the
        entry could not be read).
    """
    mapping: list[Optional[str]] = [None] * manifest.total_vectors

    worker_args = [(s.shard_entries_path, s.start_id) for s in manifest.shards]
    num_workers = min(num_workers, len(manifest.shards))
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=_SPAWN_CTX) as pool:
        futures = [pool.submit(_read_shard_ids_worker, args) for args in worker_args]
        for future in as_completed(futures):
            start_id, ids = future.result()
            for i, entry_id in enumerate(ids):
                mapping[start_id + i] = entry_id

    n_mapped = sum(1 for v in mapping if v is not None)
    logger.info(
        f"Built faiss_id→entry_id mapping: {n_mapped:,}/{manifest.total_vectors:,} entries"
    )

    if save_path is not None:
        save_path = Path(save_path)
        with open(save_path, "w") as f:
            for eid in mapping:
                f.write(f"{eid or ''}\n")
        logger.info(f"Saved faiss_id→entry_id mapping to {save_path}")

    return mapping


def write_faiss_id_to_entry_id_txt(
        manifest: IndexManifest,
        save_path: Path,
        num_workers: int = 8,
) -> int:
    """Stream a positional faiss_id→entry_id mapping to *save_path* as text.

    Writes one line per FAISS id in id order -- line ``N`` holds the entry id
    of faiss id ``N`` (empty when no entry maps there) -- producing a file
    byte-for-byte identical to ``build_faiss_id_to_entry_id(save_path=...)``.

    Unlike ``build_faiss_id_to_entry_id``, this never allocates the
    ``manifest.total_vectors``-length in-memory list (one Python ``str`` per
    vector).  Shard entry files are read in parallel,
    but at most a bounded window of shard results is resident at once and each
    is flushed to disk as soon as its turn comes up in faiss-id order, so peak
    memory is independent of ``total_vectors``.

    Returns the number of non-empty entry ids written (for logging only).
    """
    save_path = Path(save_path)
    shards = sorted(manifest.shards, key=lambda s: s.start_id)
    total = manifest.total_vectors

    if not shards:
        save_path.write_text("\n" * total)
        logger.info(f"Saved faiss_id→entry_id mapping (no shards) to {save_path}")
        return 0

    num_workers = max(1, min(num_workers, len(shards)))
    # Bound how many shard results may be resident: a future that finishes ahead
    # of its turn keeps its id list alive until consumed in faiss-id order.
    window = max(2 * num_workers, num_workers + 4)

    n_written = 0
    cursor = 0  # next faiss id awaiting a line
    next_submit = 0
    next_write = 0
    pending: dict[int, Future] = {}

    with open(save_path, "w") as out, ProcessPoolExecutor(
            max_workers=num_workers, mp_context=_SPAWN_CTX,
    ) as pool, tqdm(
            total=len(shards), desc="Writing faiss_id→entry_id", unit="shard",
    ) as pbar:
        while next_write < len(shards):
            while len(pending) < window and next_submit < len(shards):
                s = shards[next_submit]
                pending[next_submit] = pool.submit(
                    _read_shard_ids_worker, (s.shard_entries_path, s.start_id),
                )
                next_submit += 1

            # Block on the next shard in id order; the rest of the window keeps
            # reading ahead in the pool meanwhile.
            start_id, ids = pending.pop(next_write).result()
            next_write += 1

            if start_id < cursor:
                raise RuntimeError(
                    f"Shard at faiss id {start_id} overlaps already-written id "
                    f"{cursor} while building {save_path}; manifest shards must be "
                    f"disjoint and ordered by start_id."
                )
            if start_id > cursor:  # positions with no shard -> empty lines
                out.write("\n" * (start_id - cursor))
                cursor = start_id
            if ids:
                # "\n".join(ids) + "\n" yields exactly len(ids) newline-terminated
                # lines for any ids (incl. a trailing empty id), matching the
                # positional ``f"{eid or ''}\n"`` write of build_faiss_id_to_entry_id.
                out.write("\n".join(ids))
                out.write("\n")
                cursor += len(ids)
                n_written += sum(1 for e in ids if e)
            pbar.update(1)

        if cursor > total:
            raise RuntimeError(
                f"Wrote {cursor:,} lines but manifest.total_vectors={total:,} while "
                f"building {save_path}; shard counts exceed the declared id space."
            )
        if cursor < total:  # trailing positions with no shard -> empty lines
            out.write("\n" * (total - cursor))

    logger.info(
        f"Saved faiss_id→entry_id mapping: {n_written:,}/{total:,} non-empty "
        f"entries to {save_path} (streamed, {len(shards)} shards)"
    )
    return n_written


def _fetch_entries_from_db(
        db_path: Path,
        entry_ids: set[str],
        config: DbResolutionConfig,
        json_parse_pool: Optional[ProcessPoolExecutor] = None,
) -> dict[str, dict]:
    """Batch-fetch entries from the SQLite database.

    Uses multiple threads for concurrent SQL I/O.  Each thread opens a single
    read-only connection and reuses it across all its batches, avoiding the
    overhead of reconnecting per batch.  All connections are closed when the
    call completes.

    When a *json_parse_pool* is provided, SQL retrieval and JSON parsing run
    concurrently in a pipeline: as each SQL batch completes, its rows are
    immediately submitted to the process pool for parsing.

    Args:
        db_path: Filesystem path to the SQLite entry database.
        entry_ids: Set of entry IDs to fetch.
        config: Parallelization settings for DB threads.
        json_parse_pool: Optional persistent ``ProcessPoolExecutor`` for
            parallel JSON parsing.  When ``None``, rows are parsed inline.

    Returns:
        Dict mapping ``entry_id -> parsed entry dict``.
    """
    if not entry_ids:
        return {}

    # Sort for B-tree cache locality in SQLite reads
    id_list = sorted(entry_ids)
    batches = [id_list[i:i + _SQL_BATCH_SIZE] for i in range(0, len(id_list), _SQL_BATCH_SIZE)]

    result: dict[str, dict] = {}
    thread_conns: list[sqlite3.Connection] = []
    conn_lock = threading.Lock()
    local = threading.local()

    def query_batch(batch: list[str]) -> list[tuple[str, str]]:
        """Execute one SQL batch, reusing a per-thread connection."""
        if not hasattr(local, "conn"):
            conn = _open_readonly_db(db_path)
            local.conn = conn
            with conn_lock:
                thread_conns.append(conn)
        placeholders = ",".join("?" * len(batch))
        cursor = local.conn.execute(
            f"SELECT entry_id, data FROM entries WHERE entry_id IN ({placeholders})",
            batch,
        )
        return cursor.fetchall()

    try:
        with ThreadPoolExecutor(max_workers=min(config.num_db_threads, len(batches))) as thread_pool:
            if json_parse_pool is not None:
                # Pipeline: as each SQL batch completes, immediately submit for JSON parsing.
                # SQL I/O (threads) and JSON parsing (processes) run concurrently.
                sql_futures = [thread_pool.submit(query_batch, batch) for batch in batches]
                parse_futures = []
                for sql_future in as_completed(sql_futures):
                    raw_rows = sql_future.result()
                    if raw_rows:
                        parse_futures.append(json_parse_pool.submit(_parse_json_batch, raw_rows))
                for parse_future in as_completed(parse_futures):
                    result.update(parse_future.result())
            else:
                # No process pool: collect all rows then parse inline
                raw_rows = []
                for batch_rows in thread_pool.map(query_batch, batches):
                    raw_rows.extend(batch_rows)
                for entry_id, data in raw_rows:
                    result[entry_id] = json.loads(data)
    finally:
        for conn in thread_conns:
            conn.close()

    return result


def _read_jsonl_lines_at_offsets(
        args: tuple[str, list[int]],
) -> dict[tuple[str, int], dict]:
    """Read specific line offsets from a JSONL file without loading the whole file.

    Designed to run in a worker process.

    Args:
        args: Tuple of ``(entries_path, sorted_offsets)``.

    Returns:
        Dict mapping ``(entries_path, offset) → parsed JSON dict``.
    """
    entries_path, offsets = args
    needed = set(offsets)
    max_offset = max(needed)
    result: dict[tuple[str, int], dict] = {}

    with open(entries_path, "r") as f:
        for line_idx, line in enumerate(f):
            if line_idx > max_offset:
                break
            if line_idx in needed:
                result[(entries_path, line_idx)] = json.loads(line.strip())
                if len(result) == len(needed):
                    break

    return result


# ---------------------------------------------------------------------------
# LargeScaleIndex
# ---------------------------------------------------------------------------


class LargeScaleIndex(SearchableIndex):
    """Search interface for a large-scale FAISS index with manifest-based metadata.

    The FAISS index is loaded into memory (optionally on GPU), while entry
    metadata is resolved lazily from the shard files recorded in the manifest.

    Resolution strategy (first match wins):
        1. **SQLite database** — when *db_path* is provided, entries are
           fetched via batched reads using an in-memory ``faiss_id → entry_id``
           mapping.
        2. **Parallel shard reads** — when *num_resolve_workers > 0*, a
           persistent ``ProcessPoolExecutor`` reads only the needed lines from
           each shard file in parallel.
        3. **Sequential shard reads** — entries are read from shard files on
           demand using a per-shard LRU cache (original behaviour).
    """

    def __init__(
            self,
            dense_index: DenseIndex,
            manifest: IndexManifest,
            entry_cache_size: int = 256,
            db_path: Optional[Path] = None,
            index_dir: Optional[Path] = None,
            num_resolve_workers: int = 0,
            db_resolution_config: Optional[DbResolutionConfig] = None,
            use_sqlite_id_mapping: bool = False,
    ):
        self._index = dense_index
        self._manifest = manifest
        self._index_dir = index_dir
        # LRU cache for shard entries — used only by the sequential path
        self._load_entries = lru_cache(maxsize=entry_cache_size)(self._read_entries_file)

        # SQLite resolution config
        self._db_resolution_config = db_resolution_config or DbResolutionConfig()

        # SQLite backend (optional) -- stores path only; connections are
        # opened on demand as ephemeral read-only handles.
        self._db_path: Optional[Path] = None
        self._faiss_id_to_entry_id: Optional[Union[SqliteFaissIdMapping, list[Optional[str]]]] = None
        self._use_sqlite_id_mapping = use_sqlite_id_mapping
        # Set before resolve_faiss_id_to_entry_id so the .txt-fallback build
        # uses the caller's resolve worker count, not a hardcoded default.
        self._num_resolve_workers = num_resolve_workers

        if db_path is not None:
            db_path = Path(db_path)
            if not db_path.exists():
                raise FileNotFoundError(f"Entry database not found: {db_path}")
            wal_path = db_path.with_suffix(db_path.suffix + "-wal")
            if wal_path.exists() and wal_path.stat().st_size > 0:
                raise RuntimeError(
                    f"Database {db_path} has an uncheckpointed WAL file. "
                    f"Run migrate_sqlite_journal.py to checkpoint and switch to DELETE journal mode."
                )
            self._db_path = db_path
            self._faiss_id_to_entry_id = resolve_faiss_id_to_entry_id(
                index_dir, manifest, self._use_sqlite_id_mapping,
                num_workers=txt_build_workers(num_resolve_workers),
            )
            logger.info(f"SQLite entry database loaded from {db_path}")

        # Persistent process pool for JSON parsing (SQLite path only)
        self._json_parse_pool: Optional[ProcessPoolExecutor] = None
        if self._db_path is not None and self._db_resolution_config.num_json_workers > 0:
            self._json_parse_pool = ProcessPoolExecutor(
                max_workers=self._db_resolution_config.num_json_workers,
                mp_context=_SPAWN_CTX,
            )

        # Parallel resolve pool (created lazily on first search;
        # self._num_resolve_workers is set above, before mapping resolution)
        self._resolve_pool: Optional[ProcessPoolExecutor] = None

    @classmethod
    def load(
            cls,
            path: Path,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
            use_float16: bool = False,
            entry_cache_size: int = 256,
            db_path: Optional[Path] = None,
            num_resolve_workers: int = 0,
            db_resolution_config: Optional[DbResolutionConfig] = None,
            use_sqlite_id_mapping: bool = False,
    ) -> "LargeScaleIndex":
        """Load a large-scale index from the output of ``build_index``.

        Args:
            path: Directory containing ``faiss.index``, ``index_config.json``,
                and ``manifest.json``.
            use_gpu: Whether to place the FAISS index on GPU for search.
            gpu_ids: Specific GPU IDs to use.
            entry_cache_size: Max number of shard entry files to cache in memory.
            db_path: Optional path to a SQLite entry database built by
                ``build_sqlite_db``.  When provided, metadata is resolved via
                batched database reads instead of shard-file loading.
            num_resolve_workers: Number of worker processes for parallel
                shard-file resolution.  0 (default) disables multiprocessing.
            db_resolution_config: Parallelization settings for SQLite entry
                resolution.  Uses defaults if not provided.
            use_sqlite_id_mapping: When True and a ``faiss_id_to_entry_id.db``
                exists alongside the index, resolve faiss ids via the
                RAM-light SQLite-backed mapping instead of loading the full
                ``faiss_id_to_entry_id.txt`` into memory.  Falls back to the
                in-memory ``.txt`` path when False or the ``.db`` is absent.
        """
        path = Path(path)
        dense_index = DenseIndex.load_faiss_only(path, use_gpu=use_gpu, gpu_ids=gpu_ids,
                                                 use_float16=use_float16)
        manifest = IndexManifest.load(path / "manifest.json")

        logger.info(
            f"Loaded large-scale index: {manifest.total_vectors:,} vectors, "
            f"{len(manifest.shards)} shards, factory={manifest.factory_string}"
        )

        return cls(
            dense_index, manifest,
            entry_cache_size=entry_cache_size,
            db_path=db_path,
            index_dir=path,
            num_resolve_workers=num_resolve_workers,
            db_resolution_config=db_resolution_config,
            use_sqlite_id_mapping=use_sqlite_id_mapping,
        )

    # -- Pool lifecycle -------------------------------------------------------

    def _get_resolve_pool(self) -> Optional[ProcessPoolExecutor]:
        """Return the resolve worker pool, creating it lazily if needed."""
        if self._num_resolve_workers > 0 and self._resolve_pool is None:
            self._resolve_pool = ProcessPoolExecutor(
                max_workers=self._num_resolve_workers,
            )
        return self._resolve_pool

    def close(self) -> None:
        """Shut down worker pools (if any) and the SQLite mapping handle."""
        if self._json_parse_pool is not None:
            self._json_parse_pool.shutdown(wait=False)
            self._json_parse_pool = None
        if self._resolve_pool is not None:
            self._resolve_pool.shutdown(wait=False)
            self._resolve_pool = None
        # Same module as SqliteFaissIdMapping, so a direct isinstance check is
        # safe here.  ShardedIndexSearcher.close() instead uses a hasattr
        # duck-type check because it would otherwise need a cross-module lazy
        # import that is fragile during interpreter shutdown (__del__).
        if isinstance(self._faiss_id_to_entry_id, SqliteFaissIdMapping):
            self._faiss_id_to_entry_id.close()

    def __del__(self):
        self.close()

    def set_db_path(self, db_path: Path) -> None:
        """Replace (or set) the SQLite entry database path.

        Validates the new path, updates ``self._db_path``, and loads the
        faiss_id-to-entry_id mapping if not already loaded.

        This is used to swap from a network-mounted DB to a local copy
        after the index has already been loaded.  Connections are opened
        ephemerally at search time, so no persistent connection is managed.

        Raises:
            FileNotFoundError: If *db_path* does not exist.
        """
        db_path = Path(db_path)
        if not db_path.exists():
            raise FileNotFoundError(f"Entry database not found: {db_path}")
        wal_path = db_path.with_suffix(db_path.suffix + "-wal")
        if wal_path.exists() and wal_path.stat().st_size > 0:
            raise RuntimeError(
                f"Database {db_path} has an uncheckpointed WAL file. "
                f"Run migrate_sqlite_journal.py to checkpoint and switch to DELETE journal mode."
            )

        self._db_path = db_path

        # Bind the mapping if not already present (SQLite-backed when
        # use_sqlite_id_mapping is active and the .db exists; else .txt).
        if self._faiss_id_to_entry_id is None:
            self._faiss_id_to_entry_id = resolve_faiss_id_to_entry_id(
                self._index_dir, self._manifest, self._use_sqlite_id_mapping,
                num_workers=txt_build_workers(self._num_resolve_workers),
            )

        logger.info(f"SQLite entry database path set to {db_path}")

    # -- Internal helpers -----------------------------------------------------

    @staticmethod
    def _read_entries_file(entries_path: str) -> list[dict]:
        """Read all entries from a shard's JSONL file."""
        entries = []
        with open(entries_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        return entries

    def _resolve_entry(self, faiss_id: int) -> Optional[dict]:
        """Look up the entry metadata for a FAISS integer ID via the manifest."""
        try:
            manifest_entry, offset = self._manifest.lookup_shard(faiss_id)
        except ValueError:
            return None
        entries = self._load_entries(manifest_entry.shard_entries_path)
        if offset >= len(entries):
            return None
        return entries[offset]

    # -- Search ---------------------------------------------------------------

    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        """Search the index and resolve results to full entry metadata.

        Args:
            query_vectors: Query vectors, shape [N, dim] or [dim].
            top_k: Number of results per query.
            similarity_threshold: Minimum score to include.

        Returns:
            List of lists of SearchResult, one per query.
        """
        scores, indices = self._index.search_vectors(query_vectors, top_k)

        if query_vectors.ndim == 1:
            scores = scores.reshape(1, -1)
            indices = indices.reshape(1, -1)

        return self._resolve_results(
            scores, indices, self._manifest, top_k, similarity_threshold,
            db_path=self._db_path,
            faiss_id_to_entry_id=self._faiss_id_to_entry_id,
            worker_pool=self._get_resolve_pool(),
            json_parse_pool=self._json_parse_pool,
            db_resolution_config=self._db_resolution_config,
        )

    # -- Result resolution (static — shared with ShardedIndexSearcher) --------

    @staticmethod
    def _resolve_results(
            scores: np.ndarray,
            indices: np.ndarray,
            manifest: IndexManifest,
            top_k: int,
            similarity_threshold: Optional[float] = None,
            entry_cache_size: int = 256,
            db_path: Optional[Path] = None,
            faiss_id_to_entry_id: Optional[Union[SqliteFaissIdMapping, list[Optional[str]]]] = None,
            worker_pool: Optional[ProcessPoolExecutor] = None,
            json_parse_pool: Optional[ProcessPoolExecutor] = None,
            db_resolution_config: Optional[DbResolutionConfig] = None,
    ) -> list[list[SearchResult]]:
        """Resolve raw FAISS results to SearchResult objects.

        Shared by ``LargeScaleIndex.search`` and ``ShardedIndexSearcher.search``.

        Resolution priority:
            1. SQLite database (when *db_path* + *faiss_id_to_entry_id* given)
            2. Parallel shard reads (when *worker_pool* given)
            3. Sequential shard reads with LRU cache (fallback)
        """
        # ----- SQLite path -----
        if db_path is not None and faiss_id_to_entry_id is not None:
            return LargeScaleIndex._resolve_results_db(
                scores, indices, top_k, similarity_threshold,
                db_path, faiss_id_to_entry_id,
                json_parse_pool=json_parse_pool,
                db_resolution_config=db_resolution_config,
            )

        # ----- Parallel shard-file path -----
        if worker_pool is not None:
            return LargeScaleIndex._resolve_results_parallel(
                scores, indices, manifest, top_k, similarity_threshold,
                worker_pool,
            )

        # ----- Sequential shard-file path (original) -----
        @lru_cache(maxsize=entry_cache_size)
        def _load_entries(entries_path: str) -> list[dict]:
            entries = []
            with open(entries_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
            return entries

        results: list[list[SearchResult]] = []
        for q_idx in range(scores.shape[0]):
            query_results: list[SearchResult] = []
            for rank in range(top_k):
                faiss_id = int(indices[q_idx, rank])
                score = float(scores[q_idx, rank])

                if faiss_id < 0:
                    continue
                if similarity_threshold is not None and score < similarity_threshold:
                    continue

                try:
                    manifest_entry, offset = manifest.lookup_shard(faiss_id)
                except ValueError:
                    continue
                entries = _load_entries(manifest_entry.shard_entries_path)
                if offset >= len(entries):
                    continue
                entry = entries[offset]

                query_results.append(SearchResult(
                    id=entry.get("id", str(faiss_id)),
                    score=score,
                    text_value=entry.get("fact_span", ""),
                    text_key=entry.get("question"),
                    metadata=entry.get("metadata", {}),
                ))
            results.append(query_results)
        return results

    @staticmethod
    def _resolve_results_parallel(
            scores: np.ndarray,
            indices: np.ndarray,
            manifest: IndexManifest,
            top_k: int,
            similarity_threshold: Optional[float],
            worker_pool: ProcessPoolExecutor,
    ) -> list[list[SearchResult]]:
        """Resolve FAISS results by reading only needed shard lines in parallel."""

        # Step 1: collect unique (shard_path, offset) per faiss_id
        id_to_location: dict[int, tuple[str, int]] = {}
        shard_offsets: dict[str, set[int]] = {}

        for q_idx in range(scores.shape[0]):
            for rank in range(top_k):
                faiss_id = int(indices[q_idx, rank])
                if faiss_id < 0:
                    continue
                if similarity_threshold is not None and float(scores[q_idx, rank]) < similarity_threshold:
                    continue
                if faiss_id in id_to_location:
                    continue
                try:
                    manifest_entry, offset = manifest.lookup_shard(faiss_id)
                    id_to_location[faiss_id] = (manifest_entry.shard_entries_path, offset)
                    shard_offsets.setdefault(
                        manifest_entry.shard_entries_path, set(),
                    ).add(offset)
                except ValueError:
                    pass

        # Step 2: dispatch parallel reads — each worker reads specific lines
        entry_lookup: dict[tuple[str, int], dict] = {}
        worker_args = [
            (path, sorted(offsets))
            for path, offsets in shard_offsets.items()
        ]
        if worker_args:
            futures = {
                worker_pool.submit(_read_jsonl_lines_at_offsets, args): args
                for args in worker_args
            }
            for future in as_completed(futures):
                entry_lookup.update(future.result())

        # Step 3: build SearchResult objects
        results: list[list[SearchResult]] = []
        for q_idx in range(scores.shape[0]):
            query_results: list[SearchResult] = []
            for rank in range(top_k):
                faiss_id = int(indices[q_idx, rank])
                score = float(scores[q_idx, rank])

                if faiss_id < 0:
                    continue
                if similarity_threshold is not None and score < similarity_threshold:
                    continue

                location = id_to_location.get(faiss_id)
                if location is None:
                    continue

                entry = entry_lookup.get(location)
                if entry is None:
                    continue

                query_results.append(SearchResult(
                    id=entry.get("id", str(faiss_id)),
                    score=score,
                    text_value=entry.get("fact_span", ""),
                    text_key=entry.get("question"),
                    metadata=entry.get("metadata", {}),
                ))
            results.append(query_results)
        return results

    @staticmethod
    def _resolve_results_db(
            scores: np.ndarray,
            indices: np.ndarray,
            top_k: int,
            similarity_threshold: Optional[float],
            db_path: Path,
            faiss_id_to_entry_id: Union[SqliteFaissIdMapping, list[Optional[str]]],
            json_parse_pool: Optional[ProcessPoolExecutor] = None,
            db_resolution_config: Optional[DbResolutionConfig] = None,
    ) -> list[list[SearchResult]]:
        """Resolve FAISS results via the SQLite entry database."""
        config = db_resolution_config or DbResolutionConfig()
        mapping_len = len(faiss_id_to_entry_id)

        # Step 1: collect all unique entry IDs we need to fetch.
        # Vectorized with NumPy to avoid a slow Python double-loop over
        # (n_queries x top_k) elements.
        flat_indices = indices[:, :top_k].ravel()
        valid_mask = flat_indices >= 0
        if similarity_threshold is not None:
            flat_scores = scores[:, :top_k].ravel()
            valid_mask &= flat_scores >= similarity_threshold
        valid_mask &= flat_indices < mapping_len
        valid_faiss_ids = flat_indices[valid_mask]
        unique_faiss_ids = np.unique(valid_faiss_ids)

        # One batched faiss_id->entry_id resolution reused by step 1 *and*
        # step 3 (SQLite-backed mapping issues chunked IN (...) queries
        # instead of one round-trip per id).
        fid_to_eid = _resolve_entry_ids(
            faiss_id_to_entry_id, unique_faiss_ids.tolist()
        )
        entry_ids_needed: set[str] = set(fid_to_eid.values())

        # Step 2: batch-fetch from database
        entry_lookup = _fetch_entries_from_db(db_path, entry_ids_needed, config, json_parse_pool)

        # Step 3: build SearchResult objects
        results: list[list[SearchResult]] = []
        for q_idx in range(scores.shape[0]):
            query_results: list[SearchResult] = []
            for rank in range(top_k):
                faiss_id = int(indices[q_idx, rank])
                score = float(scores[q_idx, rank])

                if faiss_id < 0:
                    continue
                if similarity_threshold is not None and score < similarity_threshold:
                    continue

                eid = fid_to_eid.get(faiss_id)
                if eid is None:
                    continue

                entry = entry_lookup.get(eid)
                if entry is None:
                    continue

                query_results.append(SearchResult(
                    id=entry.get("id", str(faiss_id)),
                    score=score,
                    text_value=entry.get("fact_span", ""),
                    text_key=entry.get("question"),
                    metadata=entry.get("metadata", {}),
                ))
            results.append(query_results)
        return results

    # -- Raw vector search ----------------------------------------------------

    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return raw FAISS scores and integer IDs.

        Use this when you need maximum speed and will resolve metadata
        yourself, or when you only need the IDs/scores.

        Args:
            query_vectors: Query vectors, shape [N, dim] or [dim].
            top_k: Number of results per query.

        Returns:
            Tuple of (scores, indices) arrays, each shape [N, top_k].
        """
        return self._index.search_vectors(query_vectors, top_k)

    # -- Properties -----------------------------------------------------------

    @property
    def total_vectors(self) -> int:
        return self._manifest.total_vectors

    @property
    def dim(self) -> int:
        return self._index.dim

    @property
    def manifest(self) -> IndexManifest:
        return self._manifest
