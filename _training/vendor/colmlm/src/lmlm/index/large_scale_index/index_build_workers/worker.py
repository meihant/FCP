# NOTE: This worker MUST NOT carry a PEP-723 (# /// script) header. The
# SLURM script invokes it via `uv run worker.py`, which would build an
# isolated venv from the inline deps and exclude `faiss`/`torch`/`lmlm.*`.
# The worker relies on the project's synced env via `pyproject.toml`.
"""Worker script for distributed FAISS index build.

Each SLURM array element runs this script with a per-task pyrallis YAML
config (written by the manager) listing the super-shards assigned to this
worker. The worker clones the trained-but-empty FAISS index, adds vectors
from its assigned super-shards, and writes a per-shard FAISS index file
(plus a local ``IndexManifest`` with start_ids in ``[0, total_vectors)``)
to ``output_dir``. After all workers finish, ``merge_index_shards.py``
assembles the global sharded-index layout.

This mirrors the inner per-group loop of ``build_index.py::_build_sharded_index``,
scoped to one shard.

Usage:
    uv run src/lmlm/index/large_scale_index/index_build_workers/worker.py \\
        --config_path=<per_task.yaml>
"""

import time
from concurrent.futures import ThreadPoolExecutor

from lmlm import _faiss_preload  # noqa: F401  -- must precede `import faiss` (preloads cuVS/RAFT shared libs)

import faiss
import numpy as np
import pyrallis
from loguru import logger
from tqdm import tqdm

from lmlm.index.core import DenseIndex
from lmlm.index.large_scale_index.build_index import (
    IndexManifest,
    ManifestEntry,
    ShardInfo,
    _index_to_gpu,
    _load_shard_vectors,
    discover_vector_shards,
)
from lmlm.index.large_scale_index.embedding_workers.task import (
    is_task_complete,
    mark_task_complete,
)
from lmlm.index.large_scale_index.index_build_workers.config import IndexBuildWorkerConfig


def _swap_hnsw_coarse_quantizer_to_flat(index: faiss.Index) -> faiss.Index | None:
    """If ``index`` has an IVF level whose coarse quantizer is HNSW-based,
    replace the quantizer with an ``IndexFlat`` carrying the same centroids
    and return the original HNSW quantizer. Otherwise return None.

    The caller must hold a Python reference to the returned quantizer for
    the lifetime of the IVF, and must call ``_restore_coarse_quantizer``
    before saving so the on-disk index keeps the HNSW graph.
    """
    try:
        ivf = faiss.extract_index_ivf(index)
    except Exception:
        ivf = None
    if ivf is None:
        return None
    # ``ivf.quantizer`` is returned as the SWIG base ``faiss.Index``; downcast
    # so attribute checks like ``.hnsw`` see the concrete subclass.
    q = faiss.downcast_index(ivf.quantizer)
    # IndexHNSWFlat (and similar IndexHNSW subclasses) carry the centroids
    # in a backing ``storage`` IndexFlat. The presence of ``.hnsw`` is the
    # cheapest robust check.
    if not hasattr(q, "hnsw"):
        return None
    storage = faiss.downcast_index(q.storage)
    centroids = storage.reconstruct_n(0, storage.ntotal)
    new_q = faiss.IndexFlat(ivf.d, ivf.metric_type)
    new_q.add(centroids)
    ivf.quantizer = new_q
    # FAISS would otherwise delete the original on next assignment; we keep
    # a Python ref alive via the return value, but also flip own_fields so
    # FAISS doesn't try to free the new flat quantizer when we swap back.
    ivf.own_fields = False
    return q


def _restore_coarse_quantizer(index: faiss.Index, original_quantizer: faiss.Index) -> None:
    """Restore the IVF level's original (HNSW) coarse quantizer in place."""
    ivf = faiss.extract_index_ivf(index)
    ivf.quantizer = original_quantizer
    ivf.own_fields = True


@pyrallis.wrap()
def main(config: IndexBuildWorkerConfig) -> None:
    logger.info("=" * 60)
    logger.info("Index-build worker starting")
    logger.info(f"Trained index dir: {config.trained_index_dir}")
    logger.info(f"Output dir:        {config.output_dir}")
    logger.info(f"Super-shards:      {len(config.super_shard_dirs)} assigned")
    logger.info(f"add_on_gpu: {config.add_on_gpu}, gpu_ids: {config.gpu_ids}, use_cuvs: {config.use_cuvs}")
    logger.info(
        f"use_flat_ivf_build: {config.use_flat_ivf_build}, "
        f"min_vectors_per_add: {config.min_vectors_per_add:,}, "
        f"matryoshka_embeddings: {config.matryoshka_embeddings}"
    )
    logger.info("=" * 60)

    if is_task_complete(config.output_dir):
        logger.info(
            f"Task already complete (_COMPLETE marker present in {config.output_dir}); "
            f"skipping."
        )
        return

    config.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- Discover this worker's vector shards (numpy header only) ----
    all_shards: list[ShardInfo] = []
    for ss in config.super_shard_dirs:
        shards = discover_vector_shards(ss)
        logger.info(f"  {ss}: {len(shards)} shards, {sum(s.num_vectors for s in shards):,} vectors")
        all_shards.extend(shards)

    total_vectors = sum(s.num_vectors for s in all_shards)
    logger.info(
        f"Worker has {len(all_shards)} vector shards, "
        f"{total_vectors:,} vectors total across {len(config.super_shard_dirs)} super-shards"
    )
    if not all_shards:
        logger.warning(
            f"No vector shards discovered across {len(config.super_shard_dirs)} "
            f"assigned super-shards; this worker will save a zero-vector index. "
            f"Super-shard dirs: {[str(p) for p in config.super_shard_dirs]}"
        )

    # ---- Load trained-but-empty index template ----
    trained = DenseIndex.load_faiss_only(config.trained_index_dir)
    index_config = trained.config
    metric_str = (
        index_config.metric.value
        if hasattr(index_config.metric, "value")
        else str(index_config.metric)
    )
    logger.info(
        f"Loaded trained index: dim={index_config.dim}, "
        f"factory={index_config.factory_string}, metric={metric_str}, "
        f"normalize={index_config.normalize}"
    )

    # ---- Validate shard dims against the trained index dim ----
    for s in all_shards:
        if config.matryoshka_embeddings:
            if s.vector_dim < index_config.dim:
                raise RuntimeError(
                    f"Shard {s.vectors_path} has dim={s.vector_dim} < "
                    f"index dim={index_config.dim} (matryoshka mode requires "
                    f"shard dim >= index dim)"
                )
        elif s.vector_dim != index_config.dim:
            raise RuntimeError(
                f"Shard {s.vectors_path} has dim={s.vector_dim} != "
                f"index dim={index_config.dim}"
            )

    # ---- Clone trained template; optionally move clone to GPU ----
    shard_faiss_index = faiss.clone_index(trained._index)
    dense = DenseIndex(index_config, _index=shard_faiss_index)
    # Release the loaded template now that we have an independent clone, to
    # halve transient CPU memory before any GPU move.
    del trained

    # ---- Optionally swap HNSW coarse quantizer for Flat (GPU-add friendly) ----
    original_quantizer: faiss.Index | None = None
    if config.use_flat_ivf_build:
        original_quantizer = _swap_hnsw_coarse_quantizer_to_flat(shard_faiss_index)
        if original_quantizer is not None:
            logger.info(
                "Swapped HNSW coarse quantizer for Flat (will restore before save)"
            )
        else:
            logger.info(
                "use_flat_ivf_build=True but trained index has no IVF/HNSW level; "
                "proceeding without swap"
            )

    if config.add_on_gpu:
        logger.info(
            f"Moving cloned index to GPU(s) (gpu_ids={config.gpu_ids}, "
            f"use_float16={config.use_float16}, use_cuvs={config.use_cuvs})"
        )
        dense._gpu_index = _index_to_gpu(
            dense._index, config.gpu_ids, config.use_float16, config.use_cuvs,
        )

    # ---- Build local IndexManifest (start_ids are LOCAL, 0..N-1) ----
    shard_manifest = IndexManifest(
        total_vectors=0,
        dim=index_config.dim,
        factory_string=index_config.factory_string,
        metric=metric_str,
        normalize=index_config.normalize,
    )

    # ---- Sub-group shards by min_vectors_per_add for batched adding ----
    sub_groups: list[list[ShardInfo]] = []
    cur: list[ShardInfo] = []
    cur_count = 0
    for s in all_shards:
        cur.append(s)
        cur_count += s.num_vectors
        if cur_count >= config.min_vectors_per_add:
            sub_groups.append(cur)
            cur = []
            cur_count = 0
    if cur:
        sub_groups.append(cur)

    # ---- Pipelined load + add ----
    pool = ThreadPoolExecutor(max_workers=config.num_loading_threads)
    _trim_dim = index_config.dim if config.matryoshka_embeddings else None

    def _submit_sub(sub: list[ShardInfo]) -> list:
        return [pool.submit(_load_shard_vectors, s, _trim_dim) for s in sub]

    local_offset = 0
    pbar = tqdm(total=total_vectors, desc="Adding vectors", unit="vec")
    pending = _submit_sub(sub_groups[0]) if sub_groups else None

    for idx in range(len(sub_groups)):
        futures = pending
        sub = sub_groups[idx]

        if idx + 1 < len(sub_groups):
            pending = _submit_sub(sub_groups[idx + 1])
        else:
            pending = None

        loaded = [f.result() for f in futures]
        batch = np.concatenate(loaded, axis=0) if len(loaded) > 1 else loaded[0]
        pbar.set_postfix_str(f"adding {batch.shape[0]:,} vectors")
        if batch.shape[0] > 0:
            dense.add_vectors(batch)
        del batch

        for emb_shard, vectors in zip(sub, loaded):
            shard_manifest.shards.append(ManifestEntry(
                shard_vectors_path=str(emb_shard.vectors_path),
                shard_entries_path=str(emb_shard.entries_path),
                start_id=local_offset,
                count=vectors.shape[0],
            ))
            local_offset += vectors.shape[0]

        pbar.update(sum(v.shape[0] for v in loaded))
        pbar.set_postfix_str("loading")
        del loaded

    pool.shutdown(wait=False)
    pbar.close()
    shard_manifest.total_vectors = local_offset

    # ---- Move back to CPU for save ----
    if dense._gpu_index is not None:
        logger.info("Moving index back to CPU for save...")
        dense._index = faiss.index_gpu_to_cpu(dense._gpu_index)
        dense._gpu_index = None

    # ---- Restore the original HNSW coarse quantizer before save ----
    if original_quantizer is not None:
        _restore_coarse_quantizer(dense._index, original_quantizer)
        logger.info("Restored HNSW coarse quantizer on CPU index before save")

    # ---- Save FAISS shard + local manifest ----
    dense.save_faiss_only(config.output_dir)
    shard_manifest.save(config.output_dir / "manifest.json")

    # ---- Mark complete (output_dir/_COMPLETE) ----
    mark_task_complete(config.output_dir)

    elapsed = time.time() - t0
    logger.info("=" * 60)
    logger.info(
        f"Worker complete: {local_offset:,} vectors -> {config.output_dir} "
        f"in {elapsed / 60:.1f} min"
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
