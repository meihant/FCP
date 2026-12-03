#!/usr/bin/env python
"""Assemble per-task worker outputs into a sharded-index directory.

Reads the shard directories produced by ``index_build_workers/worker.py``
(each containing ``faiss.index`` + ``index_config.json`` + ``manifest.json``
+ ``_COMPLETE``) and synthesizes the top-level files needed by
``ShardedIndexSearcher.load_merged`` and ``merge_sharded_index.py``:
``sharded_manifest.json`` (per-shard ``base_offset``s), a global
``manifest.json`` with shifted ``start_id``s, ``faiss_id_to_entry_id.txt``,
``asker_encoder.yaml`` (copied from the embeddings root if present), and
``build_config.json`` for provenance.

NOTE: this script does NOT perform any in-memory FAISS ``merge_from``.
Collapsing the sharded layout into a single non-sharded index remains the
job of ``merge_sharded_index.py``, which consumes the output of this script
directly.

Usage:
    uv run src/lmlm/index/large_scale_index/merge_index_shards.py \\
        --config_path config.yaml
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Prepend the repo's `src/` to sys.path (4 .parent calls:
# large_scale_index -> index -> lmlm -> src -> repo root).
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

# _faiss_preload precedes any transitive `import faiss` (build_index reuses
# faiss helpers we don't call directly but the module-level import is there).
from lmlm import _faiss_preload  # noqa: F401  -- must precede `import faiss`

import pyrallis
from loguru import logger

from lmlm.index.large_scale_index.build_index import (
    IndexManifest,
    ManifestEntry,
    _copy_persisted_encoder_config,
    _save_entry_id_mapping,
)
from lmlm.index.large_scale_index.embedding_workers.task import is_task_complete
from lmlm.index.large_scale_index.sharded_search import IndexShardInfo, ShardedManifest


@dataclass(kw_only=True)
class MergeIndexShardsConfig:
    """Config for ``merge_index_shards.py``."""

    workers_output_dir: Path
    """The ``output_base_dir`` used by the index_build_workers manager. Must
    contain a ``shards/`` subdirectory with one ``task_NNNNN/`` per worker."""

    output_dir: Path
    """Where to write the top-level sharded index files. May be the same as
    ``workers_output_dir`` (then the top-level files live alongside the
    existing ``shards/`` subtree)."""

    embeddings_base_dir: Path
    """The embeddings root used by the manager. Used only to copy
    ``asker_encoder.yaml`` if present."""

    trained_index_dir: Path
    """For provenance: which trained index the build started from."""

    num_threads: int = 8
    """Number of workers for building the faiss_id_to_entry_id mapping."""

    def __post_init__(self) -> None:
        for name in ("workers_output_dir", "output_dir", "embeddings_base_dir", "trained_index_dir"):
            p = getattr(self, name)
            if not p.is_absolute():
                raise ValueError(f"{name} must be an absolute path; got {p}")


@pyrallis.wrap()
def main(config: MergeIndexShardsConfig) -> None:
    logger.info("Starting merge_index_shards")
    logger.info(f"workers_output_dir:  {config.workers_output_dir}")
    logger.info(f"output_dir:          {config.output_dir}")
    logger.info(f"embeddings_base_dir: {config.embeddings_base_dir}")
    logger.info(f"trained_index_dir:   {config.trained_index_dir}")

    # ---- 1. Discover shard dirs ----
    shards_root = config.workers_output_dir / "shards"
    if not shards_root.exists():
        raise FileNotFoundError(f"{shards_root} does not exist")
    shard_dirs = sorted(
        p for p in shards_root.iterdir()
        if p.is_dir() and p.name.startswith("task_")
    )
    if not shard_dirs:
        raise RuntimeError(f"No task_*/ shard directories found under {shards_root}")
    logger.info(f"Found {len(shard_dirs)} shard directories under {shards_root}")

    # ---- 1b. Consistency check vs the manager's super_shard_groups.json ----
    # Catches stale shards left over from a prior run with a different
    # ``max_vectors_per_task`` value (the task_NNNNN ids may shift).
    groups_path = config.workers_output_dir / "manifests" / "super_shard_groups.json"
    if groups_path.exists():
        with groups_path.open("r") as f:
            expected_task_ids = set(json.load(f).keys())
        found_task_ids = {d.name for d in shard_dirs}
        unexpected = sorted(found_task_ids - expected_task_ids)
        missing = sorted(expected_task_ids - found_task_ids)
        if unexpected or missing:
            raise RuntimeError(
                f"Shard directories under {shards_root} do not match "
                f"{groups_path}. Unexpected (likely stale from a prior run): "
                f"{unexpected[:5]}{'...' if len(unexpected) > 5 else ''}; "
                f"missing: {missing[:5]}{'...' if len(missing) > 5 else ''}"
            )
    else:
        logger.warning(
            f"{groups_path} not found; skipping super-shard-groups consistency check"
        )

    # ---- 2. Validate completion ----
    incomplete = [d for d in shard_dirs if not is_task_complete(d)]
    if incomplete:
        preview = [str(d) for d in incomplete[:5]]
        raise RuntimeError(
            f"{len(incomplete)} shard directories are incomplete "
            f"(missing _COMPLETE marker): {preview}"
            + ("..." if len(incomplete) > 5 else "")
        )

    # ---- 3. Load per-shard manifests ----
    per_shard_manifests: list[IndexManifest] = [
        IndexManifest.load(d / "manifest.json") for d in shard_dirs
    ]

    # ---- 4. Validate consistent index metadata across shards ----
    first = per_shard_manifests[0]
    for d, m in zip(shard_dirs[1:], per_shard_manifests[1:]):
        if (m.dim, m.factory_string, m.metric, m.normalize) != (
                first.dim, first.factory_string, first.metric, first.normalize,
        ):
            raise RuntimeError(
                f"Shard {d} has inconsistent index metadata "
                f"(dim/factory/metric/normalize) vs shard {shard_dirs[0]}"
            )

    # ---- 5. Compute running base_offsets + assemble top-level manifests ----
    base_offset = 0
    sharded_manifest = ShardedManifest(
        total_vectors=0,
        dim=first.dim,
        factory_string=first.factory_string,
        metric=first.metric,
        normalize=first.normalize,
    )
    merged_manifest = IndexManifest(
        total_vectors=0,
        dim=first.dim,
        factory_string=first.factory_string,
        metric=first.metric,
        normalize=first.normalize,
    )
    for shard_dir, m in zip(shard_dirs, per_shard_manifests):
        sharded_manifest.index_shards.append(IndexShardInfo(
            shard_dir=str(shard_dir.resolve()),
            base_offset=base_offset,
            num_vectors=m.total_vectors,
        ))
        for e in m.shards:
            merged_manifest.shards.append(ManifestEntry(
                shard_vectors_path=e.shard_vectors_path,
                shard_entries_path=e.shard_entries_path,
                start_id=e.start_id + base_offset,
                count=e.count,
            ))
        base_offset += m.total_vectors
    sharded_manifest.total_vectors = base_offset
    merged_manifest.total_vectors = base_offset

    # ---- 6. Write top-level manifests ----
    config.output_dir.mkdir(parents=True, exist_ok=True)
    sharded_manifest.save(config.output_dir / "sharded_manifest.json")
    merged_manifest.save(config.output_dir / "manifest.json")
    logger.info(
        f"Wrote sharded_manifest.json and manifest.json "
        f"({base_offset:,} vectors across {len(shard_dirs)} shards)"
    )

    # ---- 7. Build faiss_id_to_entry_id.txt ----
    _save_entry_id_mapping(merged_manifest, config.output_dir, num_threads=config.num_threads)

    # ---- 8. Copy encoder config (no-op if not present) ----
    _copy_persisted_encoder_config(config.embeddings_base_dir, config.output_dir)

    # ---- 9. Write build_config.json for provenance ----
    build_config = {
        "workers_output_dir": str(config.workers_output_dir),
        "embeddings_base_dir": str(config.embeddings_base_dir),
        "trained_index_dir": str(config.trained_index_dir),
        "dim": first.dim,
        "factory_string": first.factory_string,
        "metric": first.metric,
        "normalize": first.normalize,
        "total_vectors": base_offset,
        "num_shards": len(shard_dirs),
    }
    with (config.output_dir / "build_config.json").open("w") as f:
        json.dump(build_config, f, indent=2)
    logger.info("Wrote build_config.json")

    # ---- 10. Final log ----
    logger.info("=" * 60)
    logger.info("MERGE INDEX SHARDS COMPLETE")
    logger.info(f"Total vectors: {base_offset:,}")
    logger.info(f"Index shards:  {len(shard_dirs)}")
    logger.info(f"Output:        {config.output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
