"""Sharded index search for large-scale FAISS indices that don't fit in memory.

When an index is too large to load as a single FAISS index (e.g. an uncompressed
flat index over hundreds of millions of vectors), the vectors are split into
shards, each stored as a separate FAISS index file. At search time, shards are
loaded iteratively and results are merged across all shards to produce the
final top-k.

This sharding mechanism is index-type-agnostic: it works with Flat, IVF, HNSW,
PQ, or any FAISS factory string.

Supports three execution modes:
- **Sequential**: load and search one shard at a time (single device).
- **Multi-GPU**: assign shards to GPUs and search in parallel using threads
  (FAISS releases the GIL during GPU search).
- **CPU multiprocessing**: spawn worker processes that each load and search
  different shards concurrently.

Usage:
    from lmlm.index.large_scale_index.sharded_search import ShardedIndexSearcher
    searcher = ShardedIndexSearcher.load("/path/to/sharded_index")
    results = searcher.search(query_vectors, top_k=100)
"""

import json
import multiprocessing as mp
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TYPE_CHECKING, Union

_SPAWN_CTX = mp.get_context("spawn")

import faiss
import numpy as np
from loguru import logger
from tqdm import tqdm

from lmlm.index.core import DenseIndex, SearchResult
from lmlm.index.large_scale_index.build_index import IndexManifest, _set_ef_search, _set_nprobe
from lmlm.index.searchable import SearchableIndex

if TYPE_CHECKING:
    from lmlm.index.large_scale_index.search import SqliteFaissIdMapping


# ---------------------------------------------------------------------------
# Sharded manifest data structures
# ---------------------------------------------------------------------------

@dataclass
class IndexShardInfo:
    """Metadata for a single index shard within a sharded index."""
    shard_dir: str
    base_offset: int
    num_vectors: int

    def to_dict(self) -> dict:
        return {
            "shard_dir": self.shard_dir,
            "base_offset": self.base_offset,
            "num_vectors": self.num_vectors,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "IndexShardInfo":
        return cls(
            shard_dir=data["shard_dir"],
            base_offset=data["base_offset"],
            num_vectors=data["num_vectors"],
        )


@dataclass
class ShardedManifest:
    """Top-level manifest for a sharded index.

    Each index shard is a separate FAISS index directory containing:
    - ``faiss.index`` — the FAISS index for that shard's vectors
    - ``index_config.json`` — index configuration
    - ``manifest.json`` — per-shard mapping from local FAISS IDs to embedding shards

    The ``base_offset`` in each ``IndexShardInfo`` records how many vectors
    precede this shard globally, so local FAISS IDs can be translated to
    global IDs via ``global_id = local_id + base_offset``.
    """
    total_vectors: int
    dim: int
    factory_string: str
    metric: str
    normalize: bool
    index_shards: list[IndexShardInfo] = field(default_factory=list)

    def save(self, path: Path) -> None:
        data = {
            "total_vectors": self.total_vectors,
            "dim": self.dim,
            "factory_string": self.factory_string,
            "metric": self.metric,
            "normalize": self.normalize,
            "index_shards": [s.to_dict() for s in self.index_shards],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Saved sharded manifest ({len(self.index_shards)} shards) to {path}")

    @classmethod
    def load(cls, path: Path) -> "ShardedManifest":
        with open(path, "r") as f:
            data = json.load(f)
        manifest = cls(
            total_vectors=data["total_vectors"],
            dim=data["dim"],
            factory_string=data["factory_string"],
            metric=data["metric"],
            normalize=data["normalize"],
        )
        for s in data["index_shards"]:
            manifest.index_shards.append(IndexShardInfo.from_dict(s))
        return manifest


# ---------------------------------------------------------------------------
# Top-k merging
# ---------------------------------------------------------------------------

def _merge_topk(
        scores_a: np.ndarray,
        indices_a: np.ndarray,
        scores_b: np.ndarray,
        indices_b: np.ndarray,
        top_k: int,
        higher_is_better: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Merge two sets of per-query top-k results and keep the best ``top_k``.

    Invalid entries (FAISS id == -1, score == -inf / +inf) are naturally
    pushed to the end by the sort and will only appear in the output if
    fewer than ``top_k`` valid results exist.

    Args:
        scores_a: Scores from source A, shape ``[N, K_a]``.
        indices_a: Indices from source A, shape ``[N, K_a]``.
        scores_b: Scores from source B, shape ``[N, K_b]``.
        indices_b: Indices from source B, shape ``[N, K_b]``.
        top_k: Number of results to keep per query.
        higher_is_better: True for inner-product, False for L2.

    Returns:
        ``(scores, indices)`` each of shape ``[N, top_k]``.
    """
    combined_scores = np.concatenate([scores_a, scores_b], axis=1)
    combined_indices = np.concatenate([indices_a, indices_b], axis=1)

    if higher_is_better:
        order = np.argsort(-combined_scores, axis=1)[:, :top_k]
    else:
        order = np.argsort(combined_scores, axis=1)[:, :top_k]

    return (
        np.take_along_axis(combined_scores, order, axis=1),
        np.take_along_axis(combined_indices, order, axis=1),
    )


# ---------------------------------------------------------------------------
# CPU multiprocessing worker (must be top-level for pickling)
# ---------------------------------------------------------------------------

def _search_shard_worker(
        args: tuple[str, str, int, int, Optional[int], Optional[int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Worker function for CPU multiprocessing shard search.

    Loads a single index shard, searches it with the query vectors read from
    a memory-mapped numpy file, offsets the local FAISS IDs to global IDs,
    and returns ``(scores, indices)``.

    Args:
        args: Tuple of ``(shard_dir, query_vectors_path, top_k, base_offset, nprobe, ef_search)``.
    """
    shard_dir, query_vectors_path, top_k, base_offset, nprobe, ef_search = args

    query_vectors = np.load(query_vectors_path, mmap_mode="r")
    query_vectors = np.ascontiguousarray(query_vectors, dtype=np.float32)

    index = DenseIndex.load_faiss_only(Path(shard_dir))
    if nprobe is not None:
        _set_nprobe(index._active_index, nprobe)
    if ef_search is not None:
        _set_ef_search(index._active_index, ef_search)

    scores, indices = index.search_vectors(query_vectors, top_k)

    # Translate local IDs to global IDs
    valid = indices >= 0
    indices[valid] += base_offset

    del index
    return scores, indices


# ---------------------------------------------------------------------------
# Sharded index searcher
# ---------------------------------------------------------------------------

class ShardedIndexSearcher(SearchableIndex):
    """Search across multiple index shards, merging top-k results.

    The searcher iterates over index shards — loading each into memory,
    searching, and merging — so that only a bounded number of shards are
    in memory at any time.

    The returned ``indices`` are global IDs compatible with
    ``self.merged_manifest``, allowing standard metadata resolution
    (e.g. ``compute_recall`` in eval_retrieval) to work unchanged.

    The ``search()`` and ``search_vectors()`` methods use pre-configured
    parameters (GPU, nprobe, worker counts, etc.).  For per-call control
    of these parameters, use ``search_shards()`` directly.
    """

    def __init__(
            self,
            sharded_manifest: ShardedManifest,
            merged_manifest: IndexManifest,
            *,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
            use_float16: bool = False,
            nprobe: Optional[int] = None,
            ef_search: Optional[int] = None,
            num_search_workers: int = 1,
            db_path: Optional[Path] = None,
            index_dir: Optional[Path] = None,
            num_resolve_workers: int = 0,
            db_resolution_config: Optional["DbResolutionConfig"] = None,
            use_sqlite_id_mapping: bool = False,
    ):
        """Construct a sharded searcher.

        Args:
            use_sqlite_id_mapping: When True and a ``faiss_id_to_entry_id.db``
                exists at the sharded-index root, resolve faiss ids via the
                RAM-light SQLite-backed mapping instead of loading the full
                ``faiss_id_to_entry_id.txt`` into memory.  Falls back to the
                in-memory ``.txt`` path when False or the ``.db`` is absent.
                (Other arguments configure GPU placement, search, and the
                optional SQLite *entry* database; see ``load``.)
        """
        from lmlm.index.index_loading_config import DbResolutionConfig

        self.sharded_manifest = sharded_manifest
        self.merged_manifest = merged_manifest

        # Search config
        self._use_gpu = use_gpu
        self._gpu_ids = gpu_ids
        self._use_float16 = use_float16
        self._nprobe = nprobe
        self._ef_search = ef_search
        self._num_search_workers = num_search_workers
        self._index_dir = index_dir

        # SQLite resolution config
        self._db_resolution_config = db_resolution_config or DbResolutionConfig()

        # SQLite entry-resolution backend (optional) -- stores path only;
        # connections are opened on demand as ephemeral read-only handles.
        self._db_path: Optional[Path] = None
        self._faiss_id_to_entry_id: "Optional[Union[SqliteFaissIdMapping, list[Optional[str]]]]" = None
        self._use_sqlite_id_mapping = use_sqlite_id_mapping
        # Set before resolve_faiss_id_to_entry_id so the .txt-fallback build
        # uses the caller's resolve worker count, not a hardcoded default.
        self._num_resolve_workers = num_resolve_workers
        if db_path is not None:
            from lmlm.index.large_scale_index.search import (
                resolve_faiss_id_to_entry_id,
                txt_build_workers,
            )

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
                index_dir, merged_manifest, self._use_sqlite_id_mapping,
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

        # Parallel resolve pool (created lazily;
        # self._num_resolve_workers is set above, before mapping resolution)
        self._resolve_pool: Optional[ProcessPoolExecutor] = None

    @classmethod
    def load(
            cls,
            path: Path,
            *,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
            use_float16: bool = False,
            nprobe: Optional[int] = None,
            ef_search: Optional[int] = None,
            num_search_workers: int = 1,
            db_path: Optional[Path] = None,
            num_resolve_workers: int = 0,
            db_resolution_config: Optional["DbResolutionConfig"] = None,
            use_sqlite_id_mapping: bool = False,
    ) -> "ShardedIndexSearcher":
        """Load a sharded index from the output directory.

        Expects ``sharded_manifest.json`` and ``manifest.json`` in ``path``.

        All keyword arguments are forwarded to the constructor and configure
        how ``search()`` and ``search_vectors()`` behave.

        Args:
            use_sqlite_id_mapping: When True and a ``faiss_id_to_entry_id.db``
                exists at *path*, resolve faiss ids via the RAM-light
                SQLite-backed mapping instead of loading the full
                ``faiss_id_to_entry_id.txt`` into memory.  Falls back to the
                in-memory ``.txt`` path when False or the ``.db`` is absent.
        """
        path = Path(path)
        sharded_manifest = ShardedManifest.load(path / "sharded_manifest.json")
        merged_manifest = IndexManifest.load(path / "manifest.json")
        logger.info(
            f"Loaded sharded index: {sharded_manifest.total_vectors:,} vectors "
            f"across {len(sharded_manifest.index_shards)} shards, "
            f"factory={sharded_manifest.factory_string}"
        )
        return cls(
            sharded_manifest, merged_manifest,
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
            use_float16=use_float16,
            nprobe=nprobe,
            ef_search=ef_search,
            num_search_workers=num_search_workers,
            db_path=db_path,
            index_dir=path,
            num_resolve_workers=num_resolve_workers,
            db_resolution_config=db_resolution_config,
            use_sqlite_id_mapping=use_sqlite_id_mapping,
        )

    @classmethod
    def load_merged(
            cls,
            path: Path,
            *,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
            use_float16: bool = False,
            entry_cache_size: int = 256,
            db_path: Optional[Path] = None,
            num_resolve_workers: int = 0,
            db_resolution_config: Optional["DbResolutionConfig"] = None,
            use_sqlite_id_mapping: bool = False,
    ):
        """Load a sharded index and merge all shards into a single in-memory FAISS index.

        Use this when the combined index fits in memory and the simpler
        non-sharded ``LargeScaleIndex`` interface is preferable.  Each shard's
        vectors are placed at their original ``base_offset``, so global FAISS
        IDs are preserved -- entry resolution via the merged ``manifest.json``
        (and any optional SQLite entry DB) works unchanged.

        Requires that the underlying FAISS index type supports
        ``merge_from(other, add_id)``.  This is true for IndexIVF (incl. IVF-PQ)
        and IndexFlat in modern FAISS; HNSW is not supported.

        Returns:
            A ``LargeScaleIndex`` backed by the merged FAISS index.
        """
        from lmlm.index.large_scale_index.search import LargeScaleIndex

        path = Path(path)
        sharded_manifest = ShardedManifest.load(path / "sharded_manifest.json")
        merged_manifest = IndexManifest.load(path / "manifest.json")

        shards = sorted(sharded_manifest.index_shards, key=lambda s: s.base_offset)
        if not shards:
            raise ValueError(f"No shards found in {path}")
        if shards[0].base_offset != 0:
            raise ValueError(
                f"First shard does not start at base_offset=0 "
                f"(got {shards[0].base_offset}); sharded manifest is malformed."
            )

        logger.info(
            f"Merging {len(shards)} shards from {path} "
            f"({sharded_manifest.total_vectors:,} vectors total) into a single index..."
        )

        # Load the first shard as the merge target on CPU.  Its existing local
        # IDs (0..C0-1) already match the desired global IDs (base_offset == 0).
        target = DenseIndex.load_faiss_only(Path(shards[0].shard_dir))

        # IVF-based indices store IDs explicitly in invlists and need the
        # base_offset as add_id to preserve global IDs.  Flat-codes indices
        # store vectors positionally and reject any non-zero add_id;
        # correctness there comes from merging shards in base_offset order so
        # positions naturally land at [base_offset, base_offset + count).
        # Use ``extract_index_ivf`` to detect IVF *through* wrappers like
        # IndexPreTransform (e.g. ``OPQ...,IVF...,PQ...``).
        try:
            faiss.extract_index_ivf(target._index)
            is_ivf_based = True
        except RuntimeError:
            is_ivf_based = False

        for shard_info in tqdm(shards[1:], desc="Merging shards"):
            other = faiss.read_index(str(Path(shard_info.shard_dir) / "faiss.index"))
            add_id = shard_info.base_offset if is_ivf_based else 0
            target._index.merge_from(other, add_id)
            del other

        if target._index.ntotal != sharded_manifest.total_vectors:
            raise RuntimeError(
                f"Merged index has {target._index.ntotal:,} vectors but the manifest "
                f"declares {sharded_manifest.total_vectors:,}."
            )
        target._next_int_id = sharded_manifest.total_vectors

        if use_gpu:
            target._move_to_gpu(gpu_ids, use_float16=use_float16)

        logger.info(
            f"Merged sharded index: {target._index.ntotal:,} vectors, "
            f"factory={sharded_manifest.factory_string}"
        )

        return LargeScaleIndex(
            target, merged_manifest,
            entry_cache_size=entry_cache_size,
            db_path=db_path,
            index_dir=path,
            num_resolve_workers=num_resolve_workers,
            db_resolution_config=db_resolution_config,
            use_sqlite_id_mapping=use_sqlite_id_mapping,
        )

    # -- Pool lifecycle -------------------------------------------------------

    def _get_resolve_pool(self) -> Optional[ProcessPoolExecutor]:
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
        mapping = self._faiss_id_to_entry_id
        if mapping is not None and hasattr(mapping, "close"):
            # SqliteFaissIdMapping (list mapping has no close()).  Avoids a
            # lazy import in close()/__del__ during interpreter shutdown.
            mapping.close()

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
        from lmlm.index.large_scale_index.search import (
            resolve_faiss_id_to_entry_id,
            txt_build_workers,
        )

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

        if self._faiss_id_to_entry_id is None:
            self._faiss_id_to_entry_id = resolve_faiss_id_to_entry_id(
                self._index_dir, self.merged_manifest, self._use_sqlite_id_mapping,
                num_workers=txt_build_workers(self._num_resolve_workers),
            )

        logger.info(f"SQLite entry database path set to {db_path}")

    # -- Properties -----------------------------------------------------------

    @property
    def higher_is_better(self) -> bool:
        """True for inner-product metric, False for L2."""
        return self.sharded_manifest.metric == "inner_product"

    @property
    def total_vectors(self) -> int:
        return self.sharded_manifest.total_vectors

    @property
    def dim(self) -> int:
        return self.sharded_manifest.dim

    @property
    def num_shards(self) -> int:
        return len(self.sharded_manifest.index_shards)

    @property
    def manifest(self) -> IndexManifest:
        """The merged manifest, exposing the same interface as LargeScaleIndex."""
        return self.merged_manifest

    # -- SearchableIndex interface --------------------------------------------

    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        """Search and return structured results with metadata.

        Uses pre-configured search parameters (GPU, nprobe, etc.).
        For per-call control, use ``search_shards`` directly.
        """
        from lmlm.index.large_scale_index.search import LargeScaleIndex

        scores, indices = self.search_vectors(query_vectors, top_k)
        if query_vectors.ndim == 1:
            scores = scores.reshape(1, -1)
            indices = indices.reshape(1, -1)
        return LargeScaleIndex._resolve_results(
            scores, indices, self.merged_manifest, top_k, similarity_threshold,
            db_path=self._db_path,
            faiss_id_to_entry_id=self._faiss_id_to_entry_id,
            worker_pool=self._get_resolve_pool(),
            json_parse_pool=self._json_parse_pool,
            db_resolution_config=self._db_resolution_config,
        )

    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return raw scores and integer IDs.

        Uses pre-configured search parameters.  For per-call control,
        use ``search_shards`` directly.
        """
        return self.search_shards(
            query_vectors,
            top_k=top_k,
            use_gpu=self._use_gpu,
            gpu_ids=self._gpu_ids,
            num_workers=self._num_search_workers,
            use_float16=self._use_float16,
            nprobe=self._nprobe,
            ef_search=self._ef_search,
        )

    # -- Low-level shard search (advanced) ------------------------------------

    def search_shards(
            self,
            query_vectors: np.ndarray,
            top_k: int,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
            num_workers: int = 1,
            use_float16: bool = False,
            nprobe: Optional[int] = None,
            ef_search: Optional[int] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search all shards and return merged top-k ``(scores, indices)``.

        Execution mode is selected automatically:
        - ``use_gpu=True`` with multiple ``gpu_ids``: multi-GPU parallel search.
        - ``use_gpu=False`` with ``num_workers > 1``: CPU multiprocessing.
        - Otherwise: sequential (single device).

        Args:
            query_vectors: Query vectors, shape ``[N, dim]`` or ``[dim]``.
            top_k: Number of results per query.
            use_gpu: Whether to load index shards onto GPU.
            gpu_ids: GPU IDs for multi-GPU mode. A single-element list uses
                that GPU in sequential mode.
            num_workers: Number of CPU worker processes for multiprocessing mode.
            use_float16: Use float16 lookup tables on GPU.
            nprobe: Override nprobe on each loaded shard (for IVF indices).
            ef_search: Override HNSW efSearch on each loaded shard (for HNSW indices).

        Returns:
            ``(scores, indices)`` arrays each of shape ``[N, top_k]``.
            Indices are global IDs compatible with ``self.merged_manifest``.
        """
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)

        n_shards = len(self.sharded_manifest.index_shards)
        logger.info(
            f"Searching {n_shards} shards, {query_vectors.shape[0]:,} queries, top_k={top_k}"
        )

        if use_gpu and gpu_ids and len(gpu_ids) > 1:
            return self._search_multi_gpu(
                query_vectors, top_k, gpu_ids, use_float16, nprobe, ef_search,
            )
        elif not use_gpu and num_workers > 1:
            return self._search_multiprocess(
                query_vectors, top_k, num_workers, nprobe, ef_search,
            )
        else:
            single_gpu_id = gpu_ids[0] if gpu_ids and len(gpu_ids) == 1 else None
            return self._search_sequential(
                query_vectors, top_k, use_gpu, single_gpu_id, use_float16, nprobe, ef_search,
            )

    # -----------------------------------------------------------------------
    # Sequential search
    # -----------------------------------------------------------------------

    def _search_sequential(
            self,
            query_vectors: np.ndarray,
            top_k: int,
            use_gpu: bool,
            gpu_id: Optional[int],
            use_float16: bool,
            nprobe: Optional[int],
            ef_search: Optional[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        best_scores: Optional[np.ndarray] = None
        best_indices: Optional[np.ndarray] = None

        gpu_ids_arg = [gpu_id] if gpu_id is not None else None

        for shard_info in tqdm(
                self.sharded_manifest.index_shards, desc="Searching shards",
        ):
            index = DenseIndex.load_faiss_only(
                Path(shard_info.shard_dir),
                use_gpu=use_gpu,
                gpu_ids=gpu_ids_arg,
                use_float16=use_float16,
            )
            if nprobe is not None:
                _set_nprobe(index._active_index, nprobe)
            if ef_search is not None:
                _set_ef_search(index._active_index, ef_search)

            scores, indices = index.search_vectors(query_vectors, top_k)

            valid = indices >= 0
            indices[valid] += shard_info.base_offset

            if best_scores is None:
                best_scores = scores
                best_indices = indices
            else:
                best_scores, best_indices = _merge_topk(
                    best_scores, best_indices, scores, indices, top_k,
                    higher_is_better=self.higher_is_better,
                )

            del index
            if use_gpu:
                try:
                    import torch
                    torch.cuda.empty_cache()
                except ImportError:
                    pass

        return best_scores, best_indices

    # -----------------------------------------------------------------------
    # Multi-GPU parallel search
    # -----------------------------------------------------------------------

    def _search_multi_gpu(
            self,
            query_vectors: np.ndarray,
            top_k: int,
            gpu_ids: list[int],
            use_float16: bool,
            nprobe: Optional[int],
            ef_search: Optional[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Process shards in rounds of ``len(gpu_ids)``, one shard per GPU.

        Uses threads: FAISS releases the GIL during GPU search, so threads
        run truly in parallel without Python overhead.
        """
        shards = self.sharded_manifest.index_shards
        n_gpus = len(gpu_ids)

        best_scores: Optional[np.ndarray] = None
        best_indices: Optional[np.ndarray] = None

        def _search_on_gpu(
                shard_info: IndexShardInfo, gpu: int,
        ) -> tuple[np.ndarray, np.ndarray]:
            index = DenseIndex.load_faiss_only(
                Path(shard_info.shard_dir),
                use_gpu=True,
                gpu_ids=[gpu],
                use_float16=use_float16,
            )
            if nprobe is not None:
                _set_nprobe(index._active_index, nprobe)
            if ef_search is not None:
                _set_ef_search(index._active_index, ef_search)
            scores, indices = index.search_vectors(query_vectors, top_k)
            valid = indices >= 0
            indices[valid] += shard_info.base_offset
            del index
            return scores, indices

        pbar = tqdm(total=len(shards), desc="Searching shards (multi-GPU)")

        for round_start in range(0, len(shards), n_gpus):
            round_shards = shards[round_start:round_start + n_gpus]

            with ThreadPoolExecutor(max_workers=len(round_shards)) as pool:
                futures = [
                    pool.submit(_search_on_gpu, shard_info, gpu_ids[i])
                    for i, shard_info in enumerate(round_shards)
                ]
                for future in futures:
                    scores, indices = future.result()
                    if best_scores is None:
                        best_scores = scores
                        best_indices = indices
                    else:
                        best_scores, best_indices = _merge_topk(
                            best_scores, best_indices, scores, indices, top_k,
                            higher_is_better=self.higher_is_better,
                        )
                    pbar.update(1)

            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

        pbar.close()
        return best_scores, best_indices

    # -----------------------------------------------------------------------
    # CPU multiprocessing search
    # -----------------------------------------------------------------------

    def _search_multiprocess(
            self,
            query_vectors: np.ndarray,
            top_k: int,
            num_workers: int,
            nprobe: Optional[int],
            ef_search: Optional[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search shards in parallel using CPU worker processes.

        Query vectors are saved to a temporary numpy file and each worker
        memory-maps them, avoiding expensive per-process copies.
        """
        shards = self.sharded_manifest.index_shards
        num_workers = min(num_workers, len(shards))

        # Save query vectors to a temp file; workers will mmap it
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".npy")
        os.close(tmp_fd)
        np.save(tmp_path, query_vectors)

        try:
            args_list = [
                (s.shard_dir, tmp_path, top_k, s.base_offset, nprobe, ef_search)
                for s in shards
            ]

            best_scores: Optional[np.ndarray] = None
            best_indices: Optional[np.ndarray] = None

            with ProcessPoolExecutor(max_workers=num_workers, mp_context=_SPAWN_CTX) as pool:
                futures = {
                    pool.submit(_search_shard_worker, args): i
                    for i, args in enumerate(args_list)
                }
                for future in tqdm(
                        as_completed(futures), total=len(futures),
                        desc="Searching shards (multiprocess)",
                ):
                    scores, indices = future.result()
                    if best_scores is None:
                        best_scores = scores
                        best_indices = indices
                    else:
                        best_scores, best_indices = _merge_topk(
                            best_scores, best_indices, scores, indices, top_k,
                            higher_is_better=self.higher_is_better,
                        )

            return best_scores, best_indices

        finally:
            os.unlink(tmp_path)
