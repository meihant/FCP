from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class DbResolutionConfig:
    """Parallelization settings for SQLite-based entry resolution."""
    num_db_threads: int = 4
    """Number of threads for concurrent SQL batch lookups."""
    num_json_workers: int = 4
    """Number of processes for parallel JSON parsing. Set to 0 to disable multiprocessing."""

@dataclass
class IndexLoadConfig:
    """Configuration for loading any index type."""
    use_gpu: bool = False
    gpu_ids: Optional[list[int]] = None
    use_float16: bool = False
    nprobe: Optional[int] = None
    """IVF nprobe override. Only relevant for IVF-based indices."""
    ef_search: Optional[int] = None
    """HNSW efSearch override. Only relevant for HNSW-based indices."""

    # Sharded search options
    num_search_workers: int = 1
    """Number of CPU worker processes for sharded search (multiprocessing mode)."""

    merge_shards: bool = False
    """If True, when loading a sharded index, merge all shards into a single
    in-memory FAISS index and return a ``LargeScaleIndex`` instead of a
    ``ShardedIndexSearcher``.  Global FAISS IDs are preserved, so entry
    resolution still works.  Requires an index type that supports
    ``merge_from`` (IVF/IVF-PQ/Flat); HNSW is not supported.  Ignored for
    non-sharded indices."""

    # AskerIndex-specific
    encoder_device: Optional[str] = None
    """Device for the AskerIndex sentence-transformer encoder."""

    # SQLite entry database
    db_path: Optional[Path] = None
    """Optional path to a SQLite entry database built by ``build_sqlite_db``.
    When provided, large-scale index search results are resolved via batched
    database reads instead of loading shard entry files."""

    # Parallel result resolution
    num_resolve_workers: int = 0
    """Number of worker processes for parallel shard-file resolution.
    Only used when ``db_path`` is not set.  0 (default) disables
    multiprocessing and falls back to sequential reads with LRU caching."""

    # SQLite resolution parallelization
    db_resolution_config: Optional[DbResolutionConfig] = None
    """Parallelization settings for SQLite entry resolution. Uses defaults if not provided."""

    # SQLite-backed faiss_id → entry_id mapping
    use_sqlite_id_mapping: bool = False
    """When True AND a ``faiss_id_to_entry_id.db`` file exists alongside the
    index, resolve faiss ids via the SQLite-backed mapping instead of loading
    the ``faiss_id_to_entry_id.txt`` file fully into RAM.  Falls back to the
    in-memory ``.txt`` path when False or the ``.db`` is absent.  Only relevant
    on the ``db_path`` (SQLite entry database) resolution path."""


