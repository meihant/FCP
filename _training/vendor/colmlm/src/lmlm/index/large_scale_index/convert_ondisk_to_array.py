"""Convert an OnDiskInvertedLists-backed index to a single-file in-memory index.

Reads an index directory produced by ``merge_sharded_index.py --on_disk=True``
(``faiss.index`` + an OnDisk invlists payload such as ``invlists.ivfdata``),
copies every invlist into a fresh ``ArrayInvertedLists``, and writes a
self-contained single-file ``faiss.index`` that loads with the standard
``faiss.read_index`` / ``DenseIndex.load_faiss_only`` path -- no sibling
``.ivfdata`` file required, and the result can be moved freely.

Why this is memory-safe even though the in-RAM merge wasn't:

Each destination invlist starts at ``size == capacity == 0``. A single
``add_entries(list_no, n_full, ids, codes)`` call performs one
``std::vector::resize`` from 0 to ``n_full``. The libstdc++ growth rule
``new_cap = max(new_size, 2*old_cap)`` evaluates to ``max(n_full, 0) == n_full``
-- exact allocation, no doubling. So peak anonymous RAM during conversion is
approximately the final invlist payload; the OnDisk source stays mmapped
(page-cache, reclaimable).

Usage:
    PYTHONPATH=src uv run src/lmlm/index/large_scale_index/convert_ondisk_to_array.py \\
        --input_dir <path-to-ondisk-merged-index> \\
        --output_dir <where-to-write-single-file-index>
"""
import shutil
from dataclasses import dataclass
from pathlib import Path

from lmlm import _faiss_preload  # noqa: F401  -- must precede `import faiss` when run as a script

import faiss
import pyrallis
from loguru import logger
from tqdm import tqdm


@dataclass
class ConvertOnDiskToArrayConfig:
    input_dir: Path
    """Index directory containing faiss.index + the OnDisk invlists payload."""

    output_dir: Path
    """Destination for the single-file in-memory index.  Must not already exist."""


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    shutil.copyfile(src, dst)
    logger.info(f"Copied {src.name} ({src.stat().st_size:,} bytes) -> {dst}")
    return True


@pyrallis.wrap()
def main(config: ConvertOnDiskToArrayConfig) -> None:
    input_dir = Path(config.input_dir)
    output_dir = Path(config.output_dir)

    src_index_path = input_dir / "faiss.index"
    if not src_index_path.exists():
        raise FileNotFoundError(f"{src_index_path} missing")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    output_dir.mkdir(parents=True)

    logger.info(f"Reading index from {src_index_path}")
    src = faiss.read_index(str(src_index_path))
    src_ivf = faiss.extract_index_ivf(src)
    if src_ivf is None:
        raise ValueError(f"{src_index_path} does not contain an IVF index.")

    src_il = src_ivf.invlists
    src_il_typename = type(faiss.downcast_InvertedLists(src_il)).__name__
    if src_il_typename != "OnDiskInvertedLists":
        logger.warning(
            f"Source invlists are {src_il_typename}, not OnDiskInvertedLists; "
            f"converting anyway (resulting file will still be valid)."
        )

    nlist = src_ivf.nlist
    code_size = src_ivf.code_size
    logger.info(
        f"Converting {nlist:,} invlists (ntotal={src.ntotal:,}, "
        f"code_size={code_size}) to ArrayInvertedLists..."
    )

    dst_il = faiss.ArrayInvertedLists(nlist, code_size)
    n_copied = 0
    for lno in tqdm(range(nlist), desc="OnDisk -> Array"):
        n = src_il.list_size(lno)
        if n == 0:
            continue
        ids = src_il.get_ids(lno)
        codes = src_il.get_codes(lno)
        dst_il.add_entries(lno, n, ids, codes)
        src_il.release_ids(lno, ids)
        src_il.release_codes(lno, codes)
        n_copied += n

    if n_copied != src.ntotal:
        raise RuntimeError(
            f"Copied {n_copied:,} entries but ntotal={src.ntotal:,}; mismatch."
        )

    # Swap OnDisk for the freshly-built in-RAM invlists; the old OnDisk handle
    # is then dropped (the .ivfdata file on disk remains, untouched).
    src_ivf.replace_invlists(dst_il, True)
    dst_il.this.disown()  # SWIG: ownership transferred to C++

    dst_index_path = output_dir / "faiss.index"
    logger.info(f"Writing single-file index to {dst_index_path}...")
    faiss.write_index(src, str(dst_index_path))
    logger.info(f"Wrote {dst_index_path} ({dst_index_path.stat().st_size:,} bytes)")

    # Copy sidecars (same set as merge_sharded_index.py).
    _copy_if_exists(input_dir / "index_config.json", output_dir / "index_config.json")
    _copy_if_exists(input_dir / "manifest.json", output_dir / "manifest.json")
    _copy_if_exists(
        input_dir / "faiss_id_to_entry_id.txt",
        output_dir / "faiss_id_to_entry_id.txt",
    )

    src_db = input_dir / "faiss_id_to_entry_id.db"
    src_wal = input_dir / "faiss_id_to_entry_id.db-wal"
    if src_db.exists() and src_wal.exists() and src_wal.stat().st_size > 0:
        raise RuntimeError(
            f"{src_db} has a non-empty WAL file ({src_wal}); the mapping DB "
            f"is unfinalized. Rebuild it with build_id_mapping_sqlite_db.py "
            f"(it finishes in DELETE journal mode) before converting."
        )
    _copy_if_exists(src_db, output_dir / "faiss_id_to_entry_id.db")

    _copy_if_exists(input_dir / "build_config.json", output_dir / "build_config.json")

    from lmlm.index.encoder_config import ENCODER_CONFIG_FILENAME
    _copy_if_exists(
        input_dir / ENCODER_CONFIG_FILENAME, output_dir / ENCODER_CONFIG_FILENAME,
    )

    logger.info(f"Done.  Single-file in-memory index: {output_dir}")


if __name__ == "__main__":
    main()
