"""Materialize a sharded FAISS index as a single non-sharded index on disk.

Reads a sharded index directory (with ``sharded_manifest.json``, ``manifest.json``,
optional ``faiss_id_to_entry_id.txt``, and per-shard ``shard_*/faiss.index`` +
``index_config.json``), merges all shards into a single-target FAISS index, and
writes a self-contained non-sharded ``LargeScaleIndex`` directory:

    <output>/
        faiss.index               -- merged FAISS index (single file)
        invlists.ivfdata          -- OnDisk invlists payload (only with --on_disk)
        index_config.json         -- IndexConfig + next_int_id (from shard 0)
        manifest.json             -- copied from <input>/manifest.json
        faiss_id_to_entry_id.txt  -- copied from <input>/ if present
        faiss_id_to_entry_id.db   -- copied from <input>/ if present

Two merge backends are available:

* Default (``on_disk=False``): load every shard fully into RAM via
  ``ShardedIndexSearcher.load_merged``. Simple, but ``IndexIVF::merge_from``
  extends ``std::vector``-backed invlists with libstdc++'s geometric growth
  (``new_cap = max(new_size, 2*old_cap)``). When the first shard is much larger
  than the others, the first merge doubles capacity for ~no actual benefit and
  peak anon RAM jumps to ~2x the final index size.

* On-disk (``on_disk=True``): hold the target's invlists in an
  ``OnDiskInvertedLists`` file (``invlists.ivfdata``) inside the output
  directory. Growth happens via ``ftruncate`` + remap, so peak anon RAM stays
  near the size of shard 0 (the only shard fully resident at any point). The
  produced ``faiss.index`` records the *absolute* path of the invlists file --
  do not move the output directory after creation. Convert to a single-file
  in-memory index later with ``convert_ondisk_to_array.py`` if desired.

Usage:
    PYTHONPATH=src uv run src/lmlm/index/large_scale_index/merge_sharded_index.py \\
        --config_path <yaml>
"""
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from lmlm import _faiss_preload  # noqa: F401  -- must precede `import faiss` when run as a script

import faiss
import pyrallis
from loguru import logger
from tqdm import tqdm

from lmlm.index.large_scale_index.sharded_search import ShardedIndexSearcher


@dataclass
class MergeShardedIndexConfig:
    input_dir: Path
    """Sharded index directory (must contain sharded_manifest.json + manifest.json)."""

    output_dir: Path
    """Destination directory.  Must not already exist."""

    on_disk: bool = False
    """When True, merge using ``OnDiskInvertedLists``: the merged invlists live
    in ``<output_dir>/<invlists_filename>`` and grow on disk rather than as
    anonymous RAM. This avoids the std::vector geometric-growth peak of the
    default in-RAM merge (which can roughly double anon RSS when a much-larger
    shard is merged with much-smaller ones). Caveats: the recorded invlists
    file path is absolute, so the output directory cannot be moved after
    creation; searches page invlists in from disk on demand."""

    invlists_filename: str = "invlists.ivfdata"
    """Filename for the OnDisk invlists payload inside ``output_dir``.
    Only used when ``on_disk=True``."""

    mmap_first_shard: bool = True
    """Only used when ``on_disk=True``. When True (default), shard 0 is read
    with ``IO_FLAG_MMAP`` so its invlists live in the kernel page cache
    (reclaimable, ~few GB anon RSS peak). When False, shard 0 is read fully
    into anonymous RAM (~the shard's serialized size as anon RSS peak). Set
    False only if mmap on shard 0's filesystem is undesirable -- e.g., a
    ``hard``-mounted NFS that
    might stall the merge for tens of minutes during page faults if the
    server hiccups."""


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    shutil.copyfile(src, dst)
    logger.info(f"Copied {src.name} ({src.stat().st_size:,} bytes) -> {dst}")
    return True


def _copy_invlists_into_ondisk(src_il, ondisk, nlist: int, desc: str) -> int:
    """Copy every list from a writable in-RAM invlists into a fresh OnDisk file."""
    n_copied = 0
    for lno in tqdm(range(nlist), desc=desc):
        n = src_il.list_size(lno)
        if n == 0:
            continue
        ids = src_il.get_ids(lno)
        codes = src_il.get_codes(lno)
        ondisk.add_entries(lno, n, ids, codes)
        src_il.release_ids(lno, ids)
        src_il.release_codes(lno, codes)
        n_copied += n
    return n_copied


def _merge_in_memory(input_dir: Path, output_dir: Path) -> int:
    """In-RAM merge via ShardedIndexSearcher.load_merged. Returns ntotal."""
    merged = ShardedIndexSearcher.load_merged(input_dir)
    inner = merged._index._index
    logger.info(
        f"Merged in memory: ntotal={inner.ntotal:,}, "
        f"factory={merged.manifest.factory_string}"
    )

    faiss_out = output_dir / "faiss.index"
    logger.info(f"Writing merged FAISS index to {faiss_out} ...")
    faiss.write_index(inner, str(faiss_out))
    logger.info(f"Wrote {faiss_out} ({faiss_out.stat().st_size:,} bytes)")
    return inner.ntotal


def _merge_on_disk(
        input_dir: Path,
        output_dir: Path,
        invlists_filename: str,
        mmap_first_shard: bool,
) -> int:
    """Merge using OnDiskInvertedLists for memory efficiency. Returns ntotal.

    When ``mmap_first_shard`` is True, shard 0 is loaded with ``IO_FLAG_MMAP``
    so its invlists live as a read-only ``OnDiskInvertedLists`` view backed by
    the shard's file (kernel page cache, reclaimable -- never charged as anon
    RSS). When False, shard 0 is read fully into anonymous RAM as an
    ``ArrayInvertedLists`` (peak anon ~= shard 0's serialized size). Either
    way, each invlist is copied into a fresh writable ``OnDiskInvertedLists``
    at ``<output_dir>/<invlists_filename>``, which is then swapped in as the
    target's invlists.

    Remaining shards are always loaded *without* ``IO_FLAG_MMAP`` --
    ``IndexIVF::merge_from`` mutates the source's invlists post-merge
    (sets ntotal = 0, may resize), which a read-only mmap'd view rejects --
    and merged in via ``Index.merge_from``.

    Peak anon RSS over the whole merge is bounded by the largest single
    non-shard-0 shard (~few GB), plus the coarse quantizer and OPQ chain
    (~few GB constant), plus -- when ``mmap_first_shard`` is False -- shard
    0 itself (~its serialized size).
    """
    sharded_manifest_data = json.loads(
        (input_dir / "sharded_manifest.json").read_text()
    )
    shards = sorted(
        sharded_manifest_data["index_shards"], key=lambda s: s["base_offset"],
    )
    if not shards:
        raise ValueError(f"No shards found in {input_dir}")
    if shards[0]["base_offset"] != 0:
        raise ValueError(
            f"First shard does not start at base_offset=0 "
            f"(got {shards[0]['base_offset']}); sharded manifest is malformed."
        )

    shard0_faiss_path = str(Path(shards[0]["shard_dir"]) / "faiss.index")
    io_flags = faiss.IO_FLAG_MMAP if mmap_first_shard else 0
    logger.info(
        f"{'mmap-loading' if mmap_first_shard else 'reading'} shard 0 from "
        f"{shard0_faiss_path}"
        + (" (invlists stay in page cache, not anon RAM)" if mmap_first_shard
           else " (invlists fully loaded into anonymous RAM)")
    )
    # Bypass DenseIndex.load_faiss_only here: it always passes 0 to
    # faiss.read_index, with no way to opt into IO_FLAG_MMAP.
    target_inner = faiss.read_index(shard0_faiss_path, io_flags)
    target_ivf = faiss.extract_index_ivf(target_inner)
    if target_ivf is None:
        raise ValueError(
            "Target index is not IVF-based; on_disk=True requires an IVF index."
        )

    ivfdata_path = (output_dir / invlists_filename).absolute()
    logger.info(f"Creating OnDiskInvertedLists at {ivfdata_path}")
    ondisk = faiss.OnDiskInvertedLists(
        target_ivf.nlist, target_ivf.code_size, str(ivfdata_path),
    )

    logger.info(
        f"Copying {target_ivf.nlist:,} invlists from mmap'd shard 0 "
        f"({target_inner.ntotal:,} vectors) to OnDisk format..."
    )
    n_copied = _copy_invlists_into_ondisk(
        target_ivf.invlists, ondisk, target_ivf.nlist, desc="Shard 0 -> OnDisk",
    )
    if n_copied != target_inner.ntotal:
        raise RuntimeError(
            f"Copied {n_copied:,} entries from shard 0 but ntotal="
            f"{target_inner.ntotal:,}; mismatch."
        )

    # Hand OnDisk over to the IVF; the old read-only mmap'd view is
    # destroyed (unmapping shard 0's file pages from this process).
    target_ivf.replace_invlists(ondisk, True)
    ondisk.this.disown()  # SWIG: ownership transferred to C++

    logger.info(
        f"Merging remaining {len(shards) - 1} shards into OnDisk target..."
    )
    for shard_info in tqdm(shards[1:], desc="Merging shards on disk"):
        shard_faiss_path = str(Path(shard_info["shard_dir"]) / "faiss.index")
        # Deliberately NOT IO_FLAG_MMAP here: the resulting read-only invlists
        # view rejects the post-merge mutation that IndexIVF::merge_from
        # performs on the source (ntotal = 0, possibly resize).
        other = faiss.read_index(shard_faiss_path)
        target_inner.merge_from(other, shard_info["base_offset"])
        del other

    if target_inner.ntotal != sharded_manifest_data["total_vectors"]:
        raise RuntimeError(
            f"Merged index has {target_inner.ntotal:,} vectors but the manifest "
            f"declares {sharded_manifest_data['total_vectors']:,}."
        )

    faiss_out = output_dir / "faiss.index"
    logger.info(
        f"Writing index metadata to {faiss_out} "
        f"(invlists already on disk at {ivfdata_path})..."
    )
    faiss.write_index(target_inner, str(faiss_out))
    logger.info(
        f"Wrote {faiss_out} ({faiss_out.stat().st_size:,} bytes); "
        f"invlists payload {ivfdata_path.stat().st_size:,} bytes"
    )
    return target_inner.ntotal


@pyrallis.wrap()
def main(config: MergeShardedIndexConfig) -> None:
    input_dir = Path(config.input_dir)
    output_dir = Path(config.output_dir)

    if not (input_dir / "sharded_manifest.json").exists():
        raise FileNotFoundError(
            f"{input_dir} is not a sharded index (no sharded_manifest.json)"
        )
    if not (input_dir / "manifest.json").exists():
        raise FileNotFoundError(f"{input_dir}/manifest.json missing")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    output_dir.mkdir(parents=True)

    logger.info(
        f"Loading + merging sharded index from {input_dir} (on_disk={config.on_disk})"
    )
    if config.on_disk:
        total_vectors = _merge_on_disk(
            input_dir, output_dir, config.invlists_filename,
            mmap_first_shard=config.mmap_first_shard,
        )
    else:
        total_vectors = _merge_in_memory(input_dir, output_dir)

    # Synthesize index_config.json.  The format matches what
    # DenseIndex.load_faiss_only expects (config + next_int_id).  We borrow
    # `config` from the first shard (all shards share the same config) and
    # set next_int_id to the merged total.
    sharded_manifest_data = json.loads(
        (input_dir / "sharded_manifest.json").read_text()
    )
    shards = sorted(
        sharded_manifest_data["index_shards"], key=lambda s: s["base_offset"],
    )
    first_shard_dir = Path(shards[0]["shard_dir"])
    first_cfg = json.loads((first_shard_dir / "index_config.json").read_text())
    out_cfg = {
        "config": first_cfg["config"],
        "next_int_id": total_vectors,
    }
    (output_dir / "index_config.json").write_text(json.dumps(out_cfg))
    logger.info(f"Wrote index_config.json (next_int_id={out_cfg['next_int_id']:,})")

    # Copy the merged manifest.  It already describes the merged global ID
    # space, so it's correct as-is for the non-sharded LargeScaleIndex.
    _copy_if_exists(input_dir / "manifest.json", output_dir / "manifest.json")

    # Copy the pre-built faiss_id->entry_id mapping if present, so SQLite
    # entry resolution doesn't have to rebuild it on first load.
    _copy_if_exists(
        input_dir / "faiss_id_to_entry_id.txt",
        output_dir / "faiss_id_to_entry_id.txt",
    )
    # Copy the optional SQLite-backed mapping DB so a merged sharded
    # index does not lose it.  Deliberately do NOT copy the -wal/-shm
    # companions: build_id_mapping_sqlite_db.py finalizes the DB in
    # DELETE journal mode, so a correctly-built .db has no -wal/-shm.
    # Propagating a stray -wal would let a partially-built DB slip past
    # the reader's WAL guard at the destination and silently serve a
    # truncated mapping.  If a non-empty -wal exists at the source the
    # DB is unfinalized; fail loudly rather than copy a corrupt mapping.
    src_db = input_dir / "faiss_id_to_entry_id.db"
    src_wal = input_dir / "faiss_id_to_entry_id.db-wal"
    if src_db.exists() and src_wal.exists() and src_wal.stat().st_size > 0:
        raise RuntimeError(
            f"{src_db} has a non-empty WAL file ({src_wal}); the mapping DB "
            f"is unfinalized. Rebuild it with build_id_mapping_sqlite_db.py "
            f"(it finishes in DELETE journal mode) before merging."
        )
    _copy_if_exists(src_db, output_dir / "faiss_id_to_entry_id.db")

    # Copy build_config.json for provenance (optional).
    _copy_if_exists(input_dir / "build_config.json", output_dir / "build_config.json")

    # Copy the persisted asker encoder spec (if any), so downstream
    # consumers that need to encode questions against the merged index
    # (e.g. ``vllm_asker_generate``, ``vllm_asker_dynamic_replace``) can recover
    # the encoder without it being re-specified.
    from lmlm.index.encoder_config import ENCODER_CONFIG_FILENAME
    _copy_if_exists(
        input_dir / ENCODER_CONFIG_FILENAME, output_dir / ENCODER_CONFIG_FILENAME,
    )

    logger.info(f"Done.  Standalone merged index: {output_dir}")


if __name__ == "__main__":
    main()
