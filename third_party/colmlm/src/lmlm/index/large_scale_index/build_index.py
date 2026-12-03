"""Build a FAISS index from sharded embedding vectors.

Given a directory of sharded embeddings (produced by the large-scale embedding
workers), this module:

1. Discovers all vector shard files.
2. Selects a random subset of shards for training.
3. Trains the FAISS index (optionally on GPU).
4. Adds all vectors to the trained index using threaded I/O.
5. Saves the index and a shard manifest for metadata lookup at search time.

The FAISS index is created via the index factory, supporting a wide range of
index types (Flat, IVF, PQ, HNSW, OPQ, etc.) through a single string
configuration.

Usage:
    from lmlm.index.large_scale_index.build_index import build_index, IndexBuildConfig
    build_index(config)
"""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from lmlm import _faiss_preload  # noqa: F401  -- must precede `import faiss` when run as a script
import faiss
import numpy as np
import pyrallis
from loguru import logger
from tqdm import tqdm

from lmlm.index.core import DenseIndex, IndexConfig, Metric, _apply_hnsw_settings
from lmlm.index.large_scale_index.shard_discovery import ShardInfo, discover_vector_shards  # noqa: F401  -- re-exported for callers importing from this module

# Filename for the faiss_id → entry_id mapping saved alongside an index.
ENTRY_ID_MAPPING_FILENAME = "faiss_id_to_entry_id.txt"
# Filename for the optional SQLite-backed faiss_id → entry_id mapping
# (same logical contents as ENTRY_ID_MAPPING_FILENAME, indexed by faiss id).
ENTRY_ID_MAPPING_DB_FILENAME = "faiss_id_to_entry_id.db"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(kw_only=True)
class IndexBuildConfig:
    """Configuration for building a FAISS index from sharded embeddings.

    The ``factory_string`` controls the index type via FAISS's index factory
    (see https://github.com/facebookresearch/faiss/wiki/The-index-factory).
    Examples:
        - "Flat"                  — exact search (brute-force)
        - "IVF4096,Flat"          — inverted file with flat storage
        - "IVF16384,PQ64"         — IVF with product quantization
        - "IVF16384,PQ64x4fs"    — IVF with PQ + fast scan
        - "OPQ64,IVF16384,PQ64"  — optimized PQ rotation + IVF+PQ
        - "IVF65536_HNSW32,PQ64" — IVF with HNSW coarse quantizer + PQ

    Note on PQ ``M`` size: the classic GPU IVFPQ implementation only supports
    code sizes in {1, 2, 3, 4, 8, 12, 16, 20, 24, 28, 32, 48, 56, 64, 96}
    bytes. With ``use_cuvs=True`` (default) and the cuVS-enabled FAISS wheel,
    ``M`` can be any value up to ``dim``.
    """
    # --- Input / Output ---
    embeddings_base_dir: Path
    """Root directory containing sharded embeddings (``*_vectors.npy`` files).
    Will be searched recursively."""

    output_dir: Path
    """Directory where the built index and manifest will be saved."""

    # --- Index specification ---
    factory_string: str
    """FAISS index factory string."""

    dim: int
    """Dimensionality of the embedding vectors."""

    metric: str = "inner_product"
    """Distance metric: 'inner_product' or 'l2'."""

    normalize: bool = True
    """Whether to L2-normalize vectors before indexing (for cosine similarity)."""

    # --- Training ---
    num_train_vectors: int
    """Target number of training vectors. Shards will be sampled randomly
    until this number is reached."""

    # --- GPU ---
    train_on_gpu: bool = True
    """Whether to train the index on GPU(s)."""

    add_on_gpu: bool = False
    """Whether to add vectors on GPU(s). Faster but uses more GPU memory."""

    gpu_ids: Optional[list[int]] = None
    """Specific GPU IDs to use. None = use all available GPUs."""

    # --- I/O parallelism ---
    num_loading_threads: int = 8
    """Number of threads for parallel shard loading from disk."""

    min_vectors_per_add: int = 1_000_000
    """Minimum number of vectors to accumulate before adding to the index.
    Shards are loaded in parallel until at least this many vectors are ready,
    then added while the next batch pre-loads. Larger values use more RAM
    but reduce the overhead of repeated add calls."""

    use_float16: bool = False
    """Use float16 lookup tables on GPU. Reduces shared memory usage for
    IVF+PQ indices, allowing larger PQ configurations that would otherwise
    exceed the device's shared memory limit."""

    use_cuvs: bool = True
    """Route GPU index ops through NVIDIA cuVS (requires the
    ``faiss-gpu-cu12-cuvs`` wheel). The classic GPU IVFPQ implementation
    only supports a fixed set of code sizes up to 96 bytes; with cuVS the
    PQ ``M`` parameter can be any value up to ``dim``. Set to ``False`` to
    fall back to the classic GPU kernels (which are still bundled with the
    cuVS wheel and selected by setting ``use_cuvs=False`` on the cloner)."""

    # --- Search parameters (written to the saved index) ---
    nprobe: int = 64
    """IVF nprobe parameter (number of clusters to visit at search time).
    Only relevant for IVF-based indices."""

    # --- HNSW parameters ---
    hnsw_ef_construction: int = 200
    """HNSW efConstruction: size of the dynamic candidate list used while
    building the HNSW graph. Larger values yield a higher-quality graph at
    the cost of slower construction. Applied to every HNSW layer found in
    the index, including HNSW used as an IVF coarse quantizer (e.g.
    ``IVF65536_HNSW32,PQ64``). No effect on non-HNSW indices. The HNSW
    ``M`` parameter is controlled via the factory string."""

    hnsw_ef_search: int = 128
    """HNSW efSearch: size of the dynamic candidate list used at search
    time. Larger values yield higher recall at the cost of slower search.
    Persisted on the saved index so consumers that don't override it pick
    up this default. No effect on non-HNSW indices."""

    # --- Sharding ---
    max_vectors_per_shard: Optional[int] = None
    """When set, build a sharded index instead of a single monolithic one.
    Each index shard will contain at most this many vectors. The sharded
    index can then be searched iteratively shard-by-shard using
    ``ShardedIndexSearcher``, enabling exact search over datasets that
    exceed available memory. Applies to any index type."""

    matryoshka_embeddings: bool = False
    """When True, the stored embeddings have a larger dimensionality than
    ``dim`` (e.g. 1024-d matryoshka embeddings trimmed to 512-d for indexing).
    Only the first ``dim`` dimensions are loaded; the remainder are discarded."""

    # --- Resume ---
    resume_from_trained: bool = False
    """If True and a ``trained_empty/`` directory exists in the output dir,
    load that trained index and skip the training step. If False and one
    exists, the build aborts with an error pointing at the path so a
    previous training run is not silently discarded."""

    train_only: bool = False
    """If True, train the index and save it to ``trained_empty/``, then
    exit before adding vectors. Pairs with ``resume_from_trained`` to split
    the pipeline into a training job and a separate add-and-save job
    (e.g. for the distributed ``index_build_workers`` flow, where one job
    trains and many workers each add a shard of vectors)."""

    # --- Reproducibility ---
    seed: int = 42


# ---------------------------------------------------------------------------
# Shard loading (threaded)
# ---------------------------------------------------------------------------

def _load_shard_vectors(shard: ShardInfo, trim_dim: Optional[int] = None) -> np.ndarray:
    """Load vectors from a single shard file, casting to float32.

    Retries on transient FileNotFoundError/OSError to survive NFS glitches —
    losing hours of add-phase progress to a single stat hiccup is worse than
    a brief backoff here.

    If the file is corrupted (e.g. truncated/empty so the .npy header's shape
    cannot be reshaped), logs an error and returns an empty array of the
    appropriate dim so the build can proceed without that shard's vectors.
    """
    out_dim = trim_dim if trim_dim is not None else shard.vector_dim

    delays = [1, 4, 16, 60]
    for attempt, delay in enumerate(delays):
        try:
            arr = np.load(str(shard.vectors_path)).astype(np.float32)
            break
        except (FileNotFoundError, OSError) as e:
            logger.warning(
                f"Load failed for {shard.vectors_path} "
                f"(attempt {attempt + 1}/{len(delays) + 1}): {e}; retrying in {delay}s"
            )
            time.sleep(delay)
        except ValueError as e:
            logger.error(
                f"Corrupted shard {shard.vectors_path}: {e}; "
                f"skipping (returning empty array of dim {out_dim})"
            )
            return np.empty((0, out_dim), dtype=np.float32)
    else:
        try:
            arr = np.load(str(shard.vectors_path)).astype(np.float32)
        except ValueError as e:
            logger.error(
                f"Corrupted shard {shard.vectors_path}: {e}; "
                f"skipping (returning empty array of dim {out_dim})"
            )
            return np.empty((0, out_dim), dtype=np.float32)
    if trim_dim is not None:
        arr = arr[:, :trim_dim]
    return arr


def load_vectors_from_shards(
        shards: list[ShardInfo],
        num_threads: int,
        max_vectors: Optional[int] = None,
        desc: str = "Loading vectors",
        trim_dim: Optional[int] = None,
) -> np.ndarray:
    """Load and concatenate vectors from multiple shards using threaded I/O.

    Args:
        shards: Shard metadata objects to load.
        num_threads: Number of I/O threads.
        max_vectors: If set, stop after loading this many vectors total.
        desc: Progress bar description.

    Returns:
        Concatenated float32 array of shape [N, dim].
    """
    if not shards:
        raise ValueError("No shards to load")

    all_arrays: list[np.ndarray] = []
    total_loaded = 0

    with ThreadPoolExecutor(max_workers=num_threads) as pool:
        futures = {pool.submit(_load_shard_vectors, s, trim_dim): s for s in shards}
        pbar = tqdm(total=len(shards), desc=desc, unit="shard")

        for future in as_completed(futures):
            arr = future.result()
            if max_vectors is not None and total_loaded + arr.shape[0] > max_vectors:
                arr = arr[: max_vectors - total_loaded]
            all_arrays.append(arr)
            total_loaded += arr.shape[0]
            pbar.update(1)
            if max_vectors is not None and total_loaded >= max_vectors:
                # Cancel remaining futures
                for f in futures:
                    f.cancel()
                break

        pbar.close()

    result = np.concatenate(all_arrays, axis=0)
    logger.info(f"Loaded {result.shape[0]:,} vectors ({result.nbytes / 1e9:.2f} GB)")
    return result


# ---------------------------------------------------------------------------
# Manifest (maps FAISS integer IDs back to shard entries)
# ---------------------------------------------------------------------------

@dataclass
class ManifestEntry:
    """Records the FAISS ID range for vectors from a single shard."""
    shard_vectors_path: str
    shard_entries_path: str
    start_id: int
    count: int

    def to_dict(self) -> dict:
        return {
            "shard_vectors_path": self.shard_vectors_path,
            "shard_entries_path": self.shard_entries_path,
            "start_id": self.start_id,
            "count": self.count,
        }


@dataclass
class IndexManifest:
    """Manifest for a large-scale FAISS index.

    Records the mapping from FAISS integer IDs to the original shard files,
    enabling metadata lookup at search time without storing all metadata
    in memory.
    """
    total_vectors: int
    dim: int
    factory_string: str
    metric: str
    normalize: bool
    shards: list[ManifestEntry] = field(default_factory=list)

    def save(self, path: Path) -> None:
        data = {
            "total_vectors": self.total_vectors,
            "dim": self.dim,
            "factory_string": self.factory_string,
            "metric": self.metric,
            "normalize": self.normalize,
            "shards": [s.to_dict() for s in self.shards],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "IndexManifest":
        with open(path, "r") as f:
            data = json.load(f)
        manifest = cls(
            total_vectors=data["total_vectors"],
            dim=data["dim"],
            factory_string=data["factory_string"],
            metric=data["metric"],
            normalize=data["normalize"],
        )
        for s in data["shards"]:
            manifest.shards.append(ManifestEntry(
                shard_vectors_path=s["shard_vectors_path"],
                shard_entries_path=s["shard_entries_path"],
                start_id=s["start_id"],
                count=s["count"],
            ))
        return manifest

    def lookup_shard(self, faiss_id: int) -> tuple[ManifestEntry, int]:
        """Find which shard a FAISS integer ID belongs to.

        Returns (manifest_entry, offset_within_shard).
        Uses binary search over the sorted shard list.
        """
        lo, hi = 0, len(self.shards) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            entry = self.shards[mid]
            if faiss_id < entry.start_id:
                hi = mid - 1
            elif faiss_id >= entry.start_id + entry.count:
                lo = mid + 1
            else:
                return entry, faiss_id - entry.start_id
        raise ValueError(f"FAISS ID {faiss_id} not found in manifest")


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _set_verbose(index: faiss.Index, verbose: bool = True) -> None:
    """Best-effort enabling of FAISS training verbosity.

    Key points:
    - IVF training logs are controlled by `ClusteringParameters.verbose` (`ivf.cp.verbose`).
      In Python this is commonly exposed *by value*, so you must assign back: `ivf.cp = cp`.
    - GPU index wrappers often do not expose IVF internals via `extract_index_ivf`, so you
      must set verbosity on the *CPU* index *before* cloning/moving to GPU.

    This helper is therefore designed to work on CPU indices and wrapper indices
    (e.g., IndexPreTransform) and will still try best-effort on any object passed.
    """
    # Global verbosity flag (affects some components)
    try:
        faiss.cvar.verbose = 1 if verbose else 0
    except Exception:
        pass

    def _unwrap_pretransform(idx: faiss.Index) -> faiss.Index:
        # Unwrap IndexPreTransform chains (OPQ/PCA/etc.)
        cur = idx
        while True:
            try:
                sub = cur.index
            except Exception:
                sub = None
            if sub is None or sub is cur:
                return cur
            cur = sub

    def _apply_ivf_settings(ivf: faiss.IndexIVF) -> None:
        # Set IVF's own verbose flag if present
        try:
            ivf.verbose = verbose
        except Exception:
            pass

        # Critical: cp is frequently returned by value; assign back
        try:
            cp = ivf.cp
            cp.verbose = verbose
            ivf.cp = cp
        except Exception:
            pass

        # Recurse into coarse quantizer if present
        try:
            q = ivf.quantizer
        except Exception:
            q = None
        if q is not None:
            _apply_one(q)

    def _apply_one(idx: faiss.Index) -> None:
        if idx is None:
            return

        # Best-effort: set `verbose` attribute if it exists
        try:
            idx.verbose = verbose
        except Exception:
            pass

        # Unwrap IndexPreTransform if any
        base = _unwrap_pretransform(idx)

        # If (base) is IVF, configure cp.verbose with assign-back
        try:
            ivf = faiss.extract_index_ivf(base)
        except Exception:
            ivf = None

        if ivf is not None:
            _apply_ivf_settings(ivf)

        # Also try to recurse into known wrapper fields
        for child_attr in ("index", "quantizer"):
            try:
                child = getattr(idx, child_attr)
            except Exception:
                child = None
            if child is not None and child is not idx:
                _apply_one(child)

    _apply_one(index)


def _index_to_gpu(
        index: faiss.Index,
        gpu_ids: Optional[list[int]] = None,
        use_float16: bool = False,
        use_cuvs: bool = True,
) -> faiss.Index:
    """Move a FAISS index to GPU(s) for training.

    With the cuVS-enabled FAISS wheel (``faiss-gpu-cu12-cuvs``) and
    ``use_cuvs=True``, IVFPQ indices on GPU can use ``M`` values beyond the
    classic 96-byte code-size limit (the cloner internally enables
    ``interleavedLayout``). Setting ``use_cuvs=False`` falls back to the
    classic GPU kernels.
    """
    if gpu_ids is not None and len(gpu_ids) == 1:
        co = faiss.GpuClonerOptions()
        co.useFloat16 = use_float16
        co.use_cuvs = use_cuvs
        # Required when the IVF coarse quantizer isn't GPU-implementable
        # (e.g. HNSW in ``IVF*_HNSW32`` factory strings); keeps the coarse
        # quantizer on CPU and only moves the rest of the index to GPU.
        co.allowCpuCoarseQuantizer = True
        res = faiss.StandardGpuResources()
        return faiss.index_cpu_to_gpu(res, gpu_ids[0], index, co)
    else:
        co = faiss.GpuMultipleClonerOptions()
        co.useFloat16 = use_float16
        co.use_cuvs = use_cuvs
        co.allowCpuCoarseQuantizer = True
        return faiss.index_cpu_to_all_gpus(index, co)


# ---------------------------------------------------------------------------
# Index building pipeline
# ---------------------------------------------------------------------------

def _set_nprobe(index: faiss.Index, nprobe: int) -> None:
    """Set nprobe on any FAISS index (handles wrappers, GPU replicas, etc.).

    Uses the FAISS ParameterSpace API which correctly traverses all index
    topologies (IndexPreTransform, IndexReplicas, etc.) and handles SWIG
    type downcasting internally — unlike manual hasattr checks which fail
    when SWIG returns a base ``faiss.Index`` for wrapped sub-indices.

    Silently skips index types that don't support nprobe (e.g. Flat, HNSW).
    """
    ps_cls = getattr(faiss, "GpuParameterSpace", faiss.ParameterSpace)
    ps = ps_cls()
    try:
        ps.set_index_parameter(index, "nprobe", nprobe)
    except RuntimeError:
        pass


def _set_ef_search(index: faiss.Index, ef_search: int) -> None:
    """Set HNSW efSearch on every HNSW level inside ``index``.

    Covers both top-level HNSW indices and HNSW used as an IVF coarse
    quantizer (with or without an OPQ/PCA pretransform wrapper) — mirroring
    the build-time behavior of ``_apply_hnsw_settings``. Silently no-ops
    on non-HNSW indices.
    """
    from lmlm.index.core import _walk_hnsw_levels

    _walk_hnsw_levels(index, lambda hnsw: setattr(hnsw, "efSearch", ef_search))


def _copy_persisted_encoder_config(embeddings_base_dir: Path, output_dir: Path) -> None:
    """Copy ``asker_encoder.json`` (if any) from the embeddings root into the index dir.

    The embedding pipeline writes this file at ``embeddings_base_dir`` so
    downstream consumers can recover the encoder spec from the built index
    without it having to be re-specified.  Silently skips when absent.
    """
    import shutil
    from lmlm.index.encoder_config import ENCODER_CONFIG_FILENAME

    src = Path(embeddings_base_dir) / ENCODER_CONFIG_FILENAME
    if not src.exists():
        return
    dst = output_dir / ENCODER_CONFIG_FILENAME
    shutil.copy2(src, dst)
    logger.info(f"Copied persisted encoder spec {src} -> {dst}")


def _save_entry_id_mapping(
        manifest: IndexManifest,
        output_dir: Path,
        num_threads: int = 8,
) -> Path:
    """Read entry IDs from shard files and save a faiss_id→entry_id mapping.

    The mapping is a plain text file with one entry ID per line, where
    line number ``i`` corresponds to FAISS integer ID ``i``.  This file
    is saved alongside the index so that the SQLite retrieval backend can
    load it directly instead of re-reading all shard entry files at index
    load time.

    Streams the shard files in faiss-id order with bounded memory, so it
    scales to billions of vectors without materializing the full mapping in
    RAM.

    Returns the path to the saved mapping file.
    """
    from lmlm.index.large_scale_index.search import write_faiss_id_to_entry_id_txt

    output_path = output_dir / ENTRY_ID_MAPPING_FILENAME
    write_faiss_id_to_entry_id_txt(manifest, output_path, num_workers=num_threads)
    return output_path


def _build_sharded_index(
        config: IndexBuildConfig,
        shards: list[ShardInfo],
        trained_cpu_index: faiss.Index,
        index_config: IndexConfig,
        output_dir: Path,
        total_vectors: int,
        t0: float,
) -> Path:
    """Build a sharded index: one FAISS index file per shard group.

    Called from ``build_index`` when ``config.shard_max_memory_gb`` is set.
    Each index shard is saved to a subdirectory (``shard_XXXX/``) and a
    top-level ``sharded_manifest.json`` records the shard layout.  A merged
    ``manifest.json`` with global FAISS IDs is also saved so that downstream
    code (e.g. ``compute_recall``) works unchanged.

    Args:
        config: Build configuration.
        shards: Discovered embedding shards.
        trained_cpu_index: The trained (but empty) FAISS index on CPU,
            used as a template for each index shard.
        index_config: ``IndexConfig`` for ``DenseIndex`` wrapper construction.
        output_dir: Root output directory for this build.
        total_vectors: Total number of vectors across all embedding shards.
        t0: Start time of the build (for elapsed-time logging).

    Returns:
        Path to the output directory.
    """
    from lmlm.index.large_scale_index.sharded_search import ShardedManifest, IndexShardInfo

    max_vectors_per_shard = config.max_vectors_per_shard
    logger.info(f"Sharded build: max_vectors_per_shard={max_vectors_per_shard:,}")

    # Group embedding shards into index shard groups
    groups: list[list[ShardInfo]] = []
    current_group: list[ShardInfo] = []
    current_count = 0
    for shard in shards:
        if current_count + shard.num_vectors > max_vectors_per_shard and current_group:
            groups.append(current_group)
            current_group = []
            current_count = 0
        current_group.append(shard)
        current_count += shard.num_vectors
    if current_group:
        groups.append(current_group)

    group_sizes = [sum(s.num_vectors for s in g) for g in groups]
    logger.info(
        f"Split {len(shards)} embedding shards into {len(groups)} index shards "
        f"(vectors per shard: min={min(group_sizes):,}, max={max(group_sizes):,})"
    )

    # Prepare top-level manifests
    sharded_manifest = ShardedManifest(
        total_vectors=0,
        dim=config.dim,
        factory_string=config.factory_string,
        metric=config.metric,
        normalize=config.normalize,
    )
    merged_manifest = IndexManifest(
        total_vectors=0,
        dim=config.dim,
        factory_string=config.factory_string,
        metric=config.metric,
        normalize=config.normalize,
    )

    global_offset = 0

    for group_idx, group in enumerate(groups):
        shard_dir = output_dir / f"shard_{group_idx:04d}"
        shard_dir.mkdir(parents=True, exist_ok=True)

        group_vectors_count = sum(s.num_vectors for s in group)
        logger.info(
            f"Building index shard {group_idx}/{len(groups) - 1} "
            f"({group_vectors_count:,} vectors) -> {shard_dir}"
        )

        # Clone the trained index template (deep copy with learned params but no data),
        # then wrap it via the DenseIndex constructor (CPU-only here -- the GPU move
        # below is conditional on add_on_gpu).
        shard_faiss_index = faiss.clone_index(trained_cpu_index)
        dense = DenseIndex(index_config, _index=shard_faiss_index)

        # Move to GPU for adding if requested
        if config.add_on_gpu:
            gpu_index = _index_to_gpu(dense._index, config.gpu_ids, config.use_float16, config.use_cuvs)
            dense._gpu_index = gpu_index

        # Per-shard manifest (local IDs 0..N-1)
        shard_manifest = IndexManifest(
            total_vectors=0,
            dim=config.dim,
            factory_string=config.factory_string,
            metric=config.metric,
            normalize=config.normalize,
        )

        # Load and add vectors using threaded I/O (same pattern as non-sharded path)
        local_offset = 0

        # Sub-group embedding shards by min_vectors_per_add for batched adding
        sub_groups: list[list[ShardInfo]] = []
        cur_sub: list[ShardInfo] = []
        cur_sub_count = 0
        for s in group:
            cur_sub.append(s)
            cur_sub_count += s.num_vectors
            if cur_sub_count >= config.min_vectors_per_add:
                sub_groups.append(cur_sub)
                cur_sub = []
                cur_sub_count = 0
        if cur_sub:
            sub_groups.append(cur_sub)

        pool = ThreadPoolExecutor(max_workers=config.num_loading_threads)
        _trim_dim = config.dim if config.matryoshka_embeddings else None

        def _submit_sub(sub: list[ShardInfo]) -> list:
            return [pool.submit(_load_shard_vectors, s, _trim_dim) for s in sub]

        vec_pbar = tqdm(
            total=group_vectors_count,
            desc=f"  Shard {group_idx} vectors",
            unit="vec",
        )

        # Pre-load the first sub-group
        pending = _submit_sub(sub_groups[0]) if sub_groups else None

        for sub_idx in range(len(sub_groups)):
            futures = pending
            sub = sub_groups[sub_idx]

            # Kick off loading of the next sub-group while we add this one
            if sub_idx + 1 < len(sub_groups):
                pending = _submit_sub(sub_groups[sub_idx + 1])
            else:
                pending = None

            loaded = [f.result() for f in futures]

            # Concatenate and add in one call for efficiency
            batch_vecs = np.concatenate(loaded, axis=0) if len(loaded) > 1 else loaded[0]
            vec_pbar.set_postfix_str(f"adding {batch_vecs.shape[0]:,} vectors")
            if batch_vecs.shape[0] > 0:
                dense.add_vectors(batch_vecs)
            del batch_vecs

            # Record manifest entries (order preserved by submission order)
            for emb_shard, vectors in zip(sub, loaded):
                shard_manifest.shards.append(ManifestEntry(
                    shard_vectors_path=str(emb_shard.vectors_path),
                    shard_entries_path=str(emb_shard.entries_path),
                    start_id=local_offset,
                    count=vectors.shape[0],
                ))
                merged_manifest.shards.append(ManifestEntry(
                    shard_vectors_path=str(emb_shard.vectors_path),
                    shard_entries_path=str(emb_shard.entries_path),
                    start_id=global_offset,
                    count=vectors.shape[0],
                ))
                local_offset += vectors.shape[0]
                global_offset += vectors.shape[0]

            vec_pbar.update(sum(v.shape[0] for v in loaded))
            vec_pbar.set_postfix_str("loading")
            del loaded

        pool.shutdown(wait=False)
        vec_pbar.close()

        shard_manifest.total_vectors = local_offset

        # Move back to CPU for saving
        if dense._gpu_index is not None:
            dense._index = faiss.index_gpu_to_cpu(dense._gpu_index)
            dense._gpu_index = None

        # Set search parameters
        _set_nprobe(dense._index, config.nprobe)
        _set_ef_search(dense._index, config.hnsw_ef_search)

        # Save this index shard
        dense.save_faiss_only(shard_dir)
        shard_manifest.save(shard_dir / "manifest.json")

        sharded_manifest.index_shards.append(IndexShardInfo(
            shard_dir=str(shard_dir),
            base_offset=global_offset - local_offset,
            num_vectors=local_offset,
        ))

        logger.info(f"  Saved index shard {group_idx}: {local_offset:,} vectors")
        del dense

    # Save top-level manifests
    sharded_manifest.total_vectors = global_offset
    merged_manifest.total_vectors = global_offset

    sharded_manifest.save(output_dir / "sharded_manifest.json")
    merged_manifest.save(output_dir / "manifest.json")
    _save_entry_id_mapping(merged_manifest, output_dir, config.num_loading_threads)
    _copy_persisted_encoder_config(config.embeddings_base_dir, output_dir)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("SHARDED INDEX BUILD COMPLETE")
    logger.info(f"Total vectors: {global_offset:,}")
    logger.info(f"Index type: {config.factory_string}")
    logger.info(f"Index shards: {len(groups)}")
    logger.info(f"Embedding shards: {len(shards):,}")
    logger.info(f"Max vectors per shard: {config.max_vectors_per_shard:,}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Time: {elapsed / 60:.1f} minutes")
    logger.info("=" * 60)

    return output_dir


def build_index(config: IndexBuildConfig) -> Path:
    """Build a FAISS index from sharded embeddings.

    This is the main entry point for the index building pipeline.

    Steps:
        1. Discover all vector shards.
        2. Select random shards for training.
        3. Load training vectors (threaded I/O).
        4. Create and train the FAISS index.
        5. Add all vectors in batches (threaded I/O for loading).
        6. Save the index and manifest.

    Args:
        config: Index build configuration.

    Returns:
        Path to the output directory containing the built index.
    """
    t0 = time.time()
    random.seed(config.seed)

    # Create output subdirectory based on factory string
    factory_dir_name = config.factory_string.replace(",", "__")
    output_dir = Path(config.output_dir) / factory_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the build config for reproducibility
    with open(output_dir / "build_config.json", "w") as f:
        json.dump({
            "embeddings_base_dir": str(config.embeddings_base_dir),
            "factory_string": config.factory_string,
            "dim": config.dim,
            "metric": config.metric,
            "normalize": config.normalize,
            "num_train_vectors": config.num_train_vectors,
            "train_on_gpu": config.train_on_gpu,
            "add_on_gpu": config.add_on_gpu,
            "gpu_ids": config.gpu_ids,
            "use_cuvs": config.use_cuvs,
            "nprobe": config.nprobe,
            "hnsw_ef_construction": config.hnsw_ef_construction,
            "hnsw_ef_search": config.hnsw_ef_search,
            "max_vectors_per_shard": config.max_vectors_per_shard,
            "matryoshka_embeddings": config.matryoshka_embeddings,
            "resume_from_trained": config.resume_from_trained,
            "train_only": config.train_only,
            "seed": config.seed,
        }, f, indent=2)

    # If the embedding pipeline persisted an encoder spec at the embeddings root,
    # copy it next to the built index so downstream consumers can auto-load it.
    _copy_persisted_encoder_config(config.embeddings_base_dir, output_dir)

    # ---- Step 1: Discover shards ----
    logger.info(f"Discovering vector shards under {config.embeddings_base_dir}")
    shards = discover_vector_shards(config.embeddings_base_dir)
    if not shards:
        raise RuntimeError(f"No vector shards found under {config.embeddings_base_dir}")

    total_vectors = sum(s.num_vectors for s in shards)
    total_bytes = sum(s.size_bytes for s in shards)
    dims = {s.vector_dim for s in shards}
    if len(dims) > 1:
        raise RuntimeError(f"Inconsistent vector dimensions across shards: {dims}")
    actual_dim = dims.pop()
    if config.matryoshka_embeddings:
        if actual_dim < config.dim:
            raise RuntimeError(
                f"Config dim={config.dim} but shards have dim={actual_dim}; "
                f"matryoshka mode requires shard dim >= config dim"
            )
        if actual_dim > config.dim:
            logger.info(
                f"Matryoshka trimming enabled: shard dim={actual_dim} -> index dim={config.dim}"
            )
    elif actual_dim != config.dim:
        raise RuntimeError(
            f"Config dim={config.dim} but shards have dim={actual_dim}"
        )

    logger.info(
        f"Found {len(shards):,} shards with {total_vectors:,} vectors "
        f"({total_bytes / 1e9:.1f} GB on disk), dim={actual_dim}"
    )

    # ---- Step 2: Create the DenseIndex (or load a previously trained one) ----
    metric = Metric.INNER_PRODUCT if config.metric == "inner_product" else Metric.L2
    index_config = IndexConfig(
        dim=config.dim,
        factory_string=config.factory_string,
        metric=metric,
        normalize=config.normalize,
        hnsw_ef_construction=config.hnsw_ef_construction,
        hnsw_ef_search=config.hnsw_ef_search,
    )

    trained_index_path = output_dir / "trained_empty"
    if trained_index_path.exists():
        if not config.resume_from_trained:
            raise RuntimeError(
                f"A trained empty index already exists at {trained_index_path}. "
                f"Set `resume_from_trained: true` in the config to skip training "
                f"and reuse it, or delete that directory to retrain from scratch."
            )
        logger.info(f"Resuming from previously trained index at {trained_index_path}")
        dense_index = DenseIndex.load_faiss_only(trained_index_path)
        # The loaded index carries the HNSW ef* values that were active at
        # training time; honor the current build config instead so callers
        # can re-tune efConstruction / efSearch between train and add phases.
        _apply_hnsw_settings(
            dense_index._index, config.hnsw_ef_construction, config.hnsw_ef_search
        )
    else:
        dense_index = DenseIndex(index_config)

    # ---- Step 3: Train the index ----
    if not dense_index.is_trained:
        logger.info("Index requires training")

        # Select training shards by sampling until we reach the target vector count
        shuffled_shards = random.sample(shards, len(shards))
        train_shards: list[ShardInfo] = []
        train_vector_count = 0
        for shard in shuffled_shards:
            train_shards.append(shard)
            train_vector_count += shard.num_vectors
            if train_vector_count >= config.num_train_vectors:
                break
        logger.info(
            f"Selected {len(train_shards)} shards for training "
            f"({train_vector_count:,} vectors, target was {config.num_train_vectors:,})"
        )

        # Load training vectors
        train_vectors = load_vectors_from_shards(
            train_shards,
            num_threads=config.num_loading_threads,
            max_vectors=config.num_train_vectors,
            desc="Loading training vectors",
            trim_dim=config.dim if config.matryoshka_embeddings else None,
        )
        logger.info(f"Training with {train_vectors.shape[0]:,} vectors")

        # Train (on GPU if requested)
        _set_verbose(dense_index._index)
        if config.train_on_gpu:
            logger.info("Moving index to GPU for training...")
            gpu_index = _index_to_gpu(dense_index._index, config.gpu_ids, config.use_float16, config.use_cuvs)

            # Normalize training vectors the same way DenseIndex would
            train_vectors = dense_index._normalize(train_vectors)

            _set_verbose(gpu_index)
            logger.info("Training on GPU...")
            gpu_index.train(train_vectors)

            if config.add_on_gpu:
                # Keep the GPU index for the addition phase
                dense_index._gpu_index = gpu_index
            else:
                dense_index._index = faiss.index_gpu_to_cpu(gpu_index)
                del gpu_index
            logger.info("Training complete")
        else:
            dense_index.train(train_vectors)

        del train_vectors

        # Save the trained (empty) index as a checkpoint. save_faiss_only
        # transparently moves a GPU index to CPU for writing, so we save
        # unconditionally — otherwise an add_on_gpu=True run loses the
        # checkpoint and has to retrain on resume.
        dense_index.save_faiss_only(trained_index_path)
        logger.info(f"Saved trained empty index to {trained_index_path}")
    else:
        logger.info("Index does not require training (e.g. Flat)")

    # ---- Step 3.25: Exit early if train-only mode ----
    if config.train_only:
        # Ensure ``trained_empty/`` exists even when no training was required
        # (e.g. Flat) so downstream workers can always load from there.
        if not trained_index_path.exists():
            dense_index.save_faiss_only(trained_index_path)
            logger.info(
                f"Saved empty index to {trained_index_path} (no training required)"
            )
        elapsed = time.time() - t0
        logger.info("=" * 60)
        logger.info("TRAIN-ONLY BUILD COMPLETE")
        logger.info(f"Trained index: {trained_index_path}")
        logger.info(f"Index type: {config.factory_string}")
        logger.info(f"Time: {elapsed / 60:.1f} minutes")
        logger.info("=" * 60)
        return output_dir

    # ---- Step 3.5: Branch to sharded build if requested ----
    if config.max_vectors_per_shard is not None:
        # Get the trained CPU index (may be on GPU if add_on_gpu was set)
        if dense_index._gpu_index is not None:
            trained_cpu_index = faiss.index_gpu_to_cpu(dense_index._gpu_index)
        else:
            trained_cpu_index = dense_index._index
        return _build_sharded_index(
            config=config,
            shards=shards,
            trained_cpu_index=trained_cpu_index,
            index_config=index_config,
            output_dir=output_dir,
            total_vectors=total_vectors,
            t0=t0,
        )

    # ---- Step 4: Add all vectors ----
    # Move to GPU for addition if not already there
    if config.add_on_gpu and dense_index._gpu_index is None:
        logger.info("Moving index to GPU for vector addition...")
        gpu_index = _index_to_gpu(dense_index._index, config.gpu_ids, config.use_float16, config.use_cuvs)
        dense_index._gpu_index = gpu_index

    logger.info(f"Adding {total_vectors:,} vectors to the index...")

    manifest = IndexManifest(
        total_vectors=0,
        dim=config.dim,
        factory_string=config.factory_string,
        metric=config.metric,
        normalize=config.normalize,
    )

    current_id = 0
    batch_vectors: list[np.ndarray] = []
    batch_count = 0
    batch_shards: list[tuple[ShardInfo, int]] = []  # (shard, count) for manifest

    def _flush_batch() -> None:
        nonlocal current_id, batch_count
        if not batch_vectors:
            return
        n_vecs = sum(v.shape[0] for v in batch_vectors)
        shard_pbar.set_postfix_str(f"adding {n_vecs:,} vectors")
        combined = np.concatenate(batch_vectors, axis=0)
        dense_index.add_vectors(combined)
        # Record manifest entries for the shards in this batch
        for shard, count in batch_shards:
            manifest.shards.append(ManifestEntry(
                shard_vectors_path=str(shard.vectors_path),
                shard_entries_path=str(shard.entries_path),
                start_id=current_id,
                count=count,
            ))
            current_id += count
        shard_pbar.update(n_vecs)
        shard_pbar.set_postfix_str("loading")
        batch_vectors.clear()
        batch_shards.clear()
        batch_count = 0

    # Process shards in load-batches sized by min_vectors_per_add.
    # While the current batch is being added to the index, the next
    # batch of shards is already loading in the thread pool.
    shard_pbar = tqdm(total=total_vectors, desc="Adding vectors", unit="vec")

    def _group_shards_by_min_vectors(
            all_shards: list[ShardInfo],
            min_vectors: int,
    ) -> list[list[ShardInfo]]:
        """Split shards into groups where each group has >= min_vectors
        (except possibly the last)."""
        groups: list[list[ShardInfo]] = []
        current_group: list[ShardInfo] = []
        current_count = 0
        for s in all_shards:
            current_group.append(s)
            current_count += s.num_vectors
            if current_count >= min_vectors:
                groups.append(current_group)
                current_group = []
                current_count = 0
        if current_group:
            groups.append(current_group)
        return groups

    shard_groups = _group_shards_by_min_vectors(shards, config.min_vectors_per_add)

    pool = ThreadPoolExecutor(max_workers=config.num_loading_threads)
    _trim_dim = config.dim if config.matryoshka_embeddings else None

    def _submit_group(group: list[ShardInfo]) -> list:
        return [pool.submit(_load_shard_vectors, s, _trim_dim) for s in group]

    # Pre-load the first group
    pending_futures: list | None = _submit_group(shard_groups[0]) if shard_groups else None

    for group_idx in range(len(shard_groups)):
        # Collect the already-submitted futures for this group
        futures = pending_futures
        group = shard_groups[group_idx]

        # Kick off loading of the next group while we process this one
        if group_idx + 1 < len(shard_groups):
            pending_futures = _submit_group(shard_groups[group_idx + 1])
        else:
            pending_futures = None

        # Collect results in submission order (preserves shard ordering)
        loaded = [f.result() for f in futures]

        for shard, vectors in zip(group, loaded):
            batch_vectors.append(vectors)
            batch_shards.append((shard, vectors.shape[0]))
            batch_count += vectors.shape[0]

        _flush_batch()

    pool.shutdown(wait=False)
    shard_pbar.close()

    manifest.total_vectors = current_id

    # Move index back to CPU for saving
    if dense_index._gpu_index is not None:
        logger.info("Moving index back to CPU...")
        dense_index._index = faiss.index_gpu_to_cpu(dense_index._gpu_index)
        dense_index._gpu_index = None

    # ---- Step 5: Set search parameters ----
    _set_nprobe(dense_index._index, config.nprobe)
    _set_ef_search(dense_index._index, config.hnsw_ef_search)

    # ---- Step 6: Save ----
    logger.info(f"Saving index ({dense_index._active_index.ntotal:,} vectors)...")
    dense_index.save_faiss_only(output_dir)
    manifest.save(output_dir / "manifest.json")
    _save_entry_id_mapping(manifest, output_dir, config.num_loading_threads)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info("INDEX BUILD COMPLETE")
    logger.info(f"Total vectors: {manifest.total_vectors:,}")
    logger.info(f"Index type: {config.factory_string}")
    logger.info(f"Shards: {len(shards):,}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Time: {elapsed / 60:.1f} minutes")
    logger.info("=" * 60)

    return output_dir


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: IndexBuildConfig):
    logger.info("Starting FAISS index build")
    logger.info(f"Embeddings dir: {config.embeddings_base_dir}")
    logger.info(f"Output dir: {config.output_dir}")
    logger.info(f"Factory string: {config.factory_string}")
    logger.info(f"Dim: {config.dim}, Metric: {config.metric}, Normalize: {config.normalize}")
    logger.info(f"Training: num_vectors={config.num_train_vectors}")
    logger.info(f"GPU training: {config.train_on_gpu}, add on GPU: {config.add_on_gpu} (gpu_ids={config.gpu_ids}, use_cuvs={config.use_cuvs})")
    logger.info(f"I/O threads: {config.num_loading_threads}, add batch size: {config.min_vectors_per_add:,}")
    logger.info(f"nprobe: {config.nprobe}")
    logger.info(
        f"HNSW: efConstruction={config.hnsw_ef_construction}, "
        f"efSearch={config.hnsw_ef_search}"
    )
    logger.info(f"Sharded: max_vectors_per_shard={config.max_vectors_per_shard}")
    logger.info(f"train_only: {config.train_only}, resume_from_trained: {config.resume_from_trained}")

    build_index(config)


if __name__ == "__main__":
    main()
