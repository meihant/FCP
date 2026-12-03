"""Concatenate multiple index directories into a single combined sharded one.

Given N index directories that share the same trained template -- identical
``dim``, ``factory_string``, ``metric``, and ``normalize`` -- this script
writes a combined sharded-index layout that exposes their union as one
searchable index without copying any FAISS data.

Each input may be either:
- A **sharded layout** (output of ``merge_index_shards.py`` or
  ``build_index.py`` in sharded mode): has ``sharded_manifest.json`` next
  to ``manifest.json`` and ``faiss_id_to_entry_id.txt``.
- A **merged single-file index** (output of ``merge_sharded_index.py``):
  has ``faiss.index`` + ``index_config.json`` at the top level; this script
  synthesizes a one-shard sharded manifest pointing at the dir itself.

For each input, this script:
1. Validates ``manifest.json`` and ``faiss_id_to_entry_id.txt`` exist, plus
   either ``sharded_manifest.json`` (sharded case) or
   ``faiss.index`` + ``index_config.json`` (merged case).
2. Validates that the four metadata fields above match across all inputs.
3. Validates that ``faiss_id_to_entry_id.txt`` has exactly ``total_vectors``
   lines (cross-check against the manifest).

Then it emits to ``output_dir``:
- ``sharded_manifest.json`` -- per-input ``IndexShardInfo`` entries appended
  with running ``base_offset`` shifts (input i's local offsets get shifted
  by the sum of total_vectors of inputs 0..i-1).
- ``manifest.json`` -- per-input ``ManifestEntry`` rows appended with the
  same ``start_id`` shifts.
- ``faiss_id_to_entry_id.txt`` -- byte-level concatenation of the inputs'
  ``.txt`` files in order.
- ``build_config.json`` -- provenance: which inputs went in, in which order.

The per-shard FAISS files referenced by each input are NOT copied: the
combined manifest stores their absolute paths verbatim (per-task ``shards/``
subdirs for sharded inputs, or the merged-index dir itself for merged
inputs), so ``ShardedIndexSearcher.load(combined_dir)`` reads them in
place. Keep the input dirs alive (or copy their FAISS contents yourself
if you need to move things).

The ``faiss_id_to_entry_id.db`` SQLite-backed mapping is NOT combined here:
its layout (one row per non-empty faiss_id) differs from a positional
``.txt`` file. After concatenation, rebuild the ``.db`` with
``build_id_mapping_sqlite_db.py`` against the combined ``.txt`` if you want
the RAM-light SQLite resolution path.

Usage:
    PYTHONPATH=src uv run \\
        src/lmlm/index/large_scale_index/concat_sharded_indices.py \\
        --config_path <yaml>
"""
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

# Prepend the repo's `src/` to sys.path (4 .parent calls:
# large_scale_index -> index -> lmlm -> src -> repo root).
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import pyrallis
from loguru import logger

from lmlm.index.large_scale_index.build_index import (
    ENTRY_ID_MAPPING_FILENAME,
    IndexManifest,
    ManifestEntry,
)
from lmlm.index.large_scale_index.sharded_search import IndexShardInfo, ShardedManifest


@dataclass(kw_only=True)
class ConcatShardedIndicesConfig:
    """Config for ``concat_sharded_indices.py``."""

    input_dirs: list[Path]
    """Sharded-index dirs to concatenate, in the order they should appear in
    the combined faiss-id space. Each must contain ``sharded_manifest.json``,
    ``manifest.json``, and ``faiss_id_to_entry_id.txt``."""

    output_dir: Path
    """Destination directory. Must not already exist."""

    def __post_init__(self) -> None:
        if len(self.input_dirs) < 2:
            raise ValueError(
                f"Need at least 2 input_dirs to concatenate; got {len(self.input_dirs)}"
            )
        for p in self.input_dirs:
            if not p.is_absolute():
                raise ValueError(f"input_dirs entry must be absolute; got {p}")
        if not self.output_dir.is_absolute():
            raise ValueError(f"output_dir must be absolute; got {self.output_dir}")


def _load_input(d: Path) -> tuple[ShardedManifest, IndexManifest]:
    """Interpret *d* as either a sharded layout or a merged single-file index.

    Returns ``(sharded_manifest, merged_manifest)``. For a merged input, the
    returned ``ShardedManifest`` has a single ``IndexShardInfo`` whose
    ``shard_dir`` is *d* itself -- the merged dir's ``faiss.index`` +
    ``index_config.json`` are what ``DenseIndex.load_faiss_only`` (and
    therefore ``ShardedIndexSearcher`` at search time) expects for a shard.
    """
    if not (d / "manifest.json").exists():
        raise FileNotFoundError(f"{d}/manifest.json missing")
    if not (d / ENTRY_ID_MAPPING_FILENAME).exists():
        raise FileNotFoundError(f"{d}/{ENTRY_ID_MAPPING_FILENAME} missing")

    mm = IndexManifest.load(d / "manifest.json")

    sharded_marker = d / "sharded_manifest.json"
    merged_markers = (d / "faiss.index", d / "index_config.json")

    if sharded_marker.exists():
        sm = ShardedManifest.load(sharded_marker)
        logger.info(
            f"  {d}: sharded layout, {sm.total_vectors:,} vectors across "
            f"{len(sm.index_shards)} shard(s)"
        )
        return sm, mm

    if all(p.exists() for p in merged_markers):
        sm = ShardedManifest(
            total_vectors=mm.total_vectors,
            dim=mm.dim,
            factory_string=mm.factory_string,
            metric=mm.metric,
            normalize=mm.normalize,
            index_shards=[IndexShardInfo(
                shard_dir=str(d.resolve()),
                base_offset=0,
                num_vectors=mm.total_vectors,
            )],
        )
        logger.info(
            f"  {d}: merged single-file index, {mm.total_vectors:,} vectors "
            f"(treated as a one-shard sharded layout)"
        )
        return sm, mm

    raise FileNotFoundError(
        f"{d}: not a recognizable index dir -- needs either "
        f"sharded_manifest.json (sharded layout) or "
        f"faiss.index + index_config.json (merged single-file layout)"
    )


def _validate_metadata_match(manifests: list[IndexManifest]) -> None:
    """Fail loudly if dim / factory_string / metric / normalize differ.

    Mixing trained templates would silently produce a non-searchable index
    (different OPQ rotation, IVF centroids, or PQ codebook), so this check
    is mandatory rather than advisory.
    """
    first = manifests[0]
    for i, m in enumerate(manifests[1:], start=1):
        mismatch = []
        if m.dim != first.dim:
            mismatch.append(f"dim {first.dim} vs {m.dim}")
        if m.factory_string != first.factory_string:
            mismatch.append(f"factory {first.factory_string!r} vs {m.factory_string!r}")
        if m.metric != first.metric:
            mismatch.append(f"metric {first.metric!r} vs {m.metric!r}")
        if m.normalize != first.normalize:
            mismatch.append(f"normalize {first.normalize} vs {m.normalize}")
        if mismatch:
            raise RuntimeError(
                f"Input {i} disagrees with input 0 on index metadata: "
                + "; ".join(mismatch)
                + ". Concatenation requires identical trained templates."
            )


def _count_lines(path: Path) -> int:
    """Count newline-terminated lines in *path* without loading it into memory."""
    count = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            count += chunk.count(b"\n")
    return count


@pyrallis.wrap()
def main(config: ConcatShardedIndicesConfig) -> None:
    logger.info("Starting concat_sharded_indices")
    logger.info(f"output_dir: {config.output_dir}")
    for i, d in enumerate(config.input_dirs):
        logger.info(f"  input[{i}]: {d}")

    if config.output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {config.output_dir}")

    # ---- 1. Load each input (sharded layout OR merged single-file index) ----
    loaded = [_load_input(d) for d in config.input_dirs]
    sharded_manifests = [sm for sm, _ in loaded]
    merged_manifests = [mm for _, mm in loaded]

    # Cross-check: each input's two manifests should agree on total_vectors.
    for i, (sm, mm) in enumerate(zip(sharded_manifests, merged_manifests)):
        if sm.total_vectors != mm.total_vectors:
            raise RuntimeError(
                f"Input {i}: sharded_manifest.total_vectors={sm.total_vectors} "
                f"!= manifest.total_vectors={mm.total_vectors}"
            )

    # ---- 2. Validate consistent index metadata across inputs ----
    _validate_metadata_match(merged_manifests)

    # ---- 3. Cross-check that each .txt has exactly total_vectors lines ----
    for d, mm in zip(config.input_dirs, merged_manifests):
        txt = d / ENTRY_ID_MAPPING_FILENAME
        n = _count_lines(txt)
        if n != mm.total_vectors:
            raise RuntimeError(
                f"{txt} has {n:,} lines but manifest.total_vectors={mm.total_vectors:,}. "
                f"Refusing to concatenate: the combined .txt would be misaligned "
                f"with the combined faiss-id space."
            )

    # ---- 4. Build combined manifests with shifted offsets ----
    first = merged_manifests[0]
    sharded_out = ShardedManifest(
        total_vectors=0,
        dim=first.dim,
        factory_string=first.factory_string,
        metric=first.metric,
        normalize=first.normalize,
    )
    merged_out = IndexManifest(
        total_vectors=0,
        dim=first.dim,
        factory_string=first.factory_string,
        metric=first.metric,
        normalize=first.normalize,
    )

    running_offset = 0
    for sm, mm in zip(sharded_manifests, merged_manifests):
        for s in sm.index_shards:
            sharded_out.index_shards.append(IndexShardInfo(
                shard_dir=s.shard_dir,
                base_offset=s.base_offset + running_offset,
                num_vectors=s.num_vectors,
            ))
        for e in mm.shards:
            merged_out.shards.append(ManifestEntry(
                shard_vectors_path=e.shard_vectors_path,
                shard_entries_path=e.shard_entries_path,
                start_id=e.start_id + running_offset,
                count=e.count,
            ))
        running_offset += mm.total_vectors

    sharded_out.total_vectors = running_offset
    merged_out.total_vectors = running_offset

    # ---- 5. Write outputs ----
    config.output_dir.mkdir(parents=True)

    sharded_out.save(config.output_dir / "sharded_manifest.json")
    merged_out.save(config.output_dir / "manifest.json")
    logger.info(
        f"Wrote sharded_manifest.json + manifest.json "
        f"({running_offset:,} vectors across {len(sharded_out.index_shards)} shards "
        f"from {len(config.input_dirs)} inputs)"
    )

    # ---- 6. Concatenate faiss_id_to_entry_id.txt (binary-level) ----
    out_txt = config.output_dir / ENTRY_ID_MAPPING_FILENAME
    with out_txt.open("wb") as wf:
        for d in config.input_dirs:
            src = d / ENTRY_ID_MAPPING_FILENAME
            logger.info(f"Concatenating {src} ({src.stat().st_size:,} bytes)")
            with src.open("rb") as rf:
                shutil.copyfileobj(rf, wf, length=1 << 20)
    logger.info(f"Wrote {out_txt} ({out_txt.stat().st_size:,} bytes)")

    # ---- 7. Provenance ----
    build_config = {
        "input_dirs": [str(d) for d in config.input_dirs],
        "per_input_total_vectors": [m.total_vectors for m in merged_manifests],
        "total_vectors": running_offset,
        "dim": first.dim,
        "factory_string": first.factory_string,
        "metric": first.metric,
        "normalize": first.normalize,
    }
    with (config.output_dir / "build_config.json").open("w") as f:
        json.dump(build_config, f, indent=2)

    # ---- 8. Final log ----
    logger.info("=" * 60)
    logger.info("CONCAT SHARDED INDICES COMPLETE")
    logger.info(f"Total vectors:    {running_offset:,}")
    logger.info(f"Total shards:     {len(sharded_out.index_shards)}")
    logger.info(f"Output:           {config.output_dir}")
    logger.info(
        f"Note: per-shard FAISS files are referenced in place by absolute path; "
        f"do not move/delete the input dirs unless you also rewrite the manifests."
    )
    logger.info(
        f"Note: faiss_id_to_entry_id.db was not combined. Run "
        f"build_id_mapping_sqlite_db.py against the new .txt if you need it."
    )
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
