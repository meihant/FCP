"""Vector-shard discovery utilities.

Reads only ``.npy`` headers (via ``np.lib.format``) to enumerate embedding
shards and their vector counts/dims, without loading any array data.

Extracted from ``build_index.py`` so callers that only need to *enumerate*
shards (e.g. the distributed index-build manager) do not pay the faiss
import cost.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger
from tqdm import tqdm

from lmlm.index.large_scale_index.embedding_workers.task import (
    ENTRIES_SUFFIX,
    VECTORS_SUFFIX,
)


@dataclass
class ShardInfo:
    """Metadata about a single embedding shard on disk."""
    vectors_path: Path
    entries_path: Path
    num_vectors: int
    vector_dim: int

    @property
    def size_bytes(self) -> int:
        return self.vectors_path.stat().st_size


def discover_vector_shards(base_dir: Path) -> list[ShardInfo]:
    """Recursively find all embedding shard files under ``base_dir``.

    Each shard consists of a ``*_vectors.npy`` file and a matching
    ``*_entries.jsonl`` file. Only shards where both files exist and
    the vectors file is non-empty are included.
    """
    base_dir = Path(base_dir)
    vector_files = sorted(base_dir.rglob(f"*{VECTORS_SUFFIX}"))

    def _probe_shard(vpath: Path) -> Optional[ShardInfo]:
        stem = vpath.name[: -len(VECTORS_SUFFIX)]
        entries_path = vpath.parent / f"{stem}{ENTRIES_SUFFIX}"
        if not entries_path.exists():
            logger.warning(f"No entries file for {vpath}, skipping")
            return None

        # Read only the numpy header to get shape without loading data.
        # Dispatch on format version: the private ``_read_array_header``
        # was removed in numpy 2.3; the public ``read_array_header_{1,2}_0``
        # functions are the supported way to do this.
        try:
            with open(vpath, "rb") as f:
                version = np.lib.format.read_magic(f)
                if version[0] == 1:
                    shape, _, _ = np.lib.format.read_array_header_1_0(f)
                else:
                    shape, _, _ = np.lib.format.read_array_header_2_0(f)
        except Exception as e:
            logger.warning(f"Could not read header of {vpath}: {e}, skipping")
            return None

        if len(shape) < 2 or shape[0] == 0:
            return None

        return ShardInfo(
            vectors_path=vpath,
            entries_path=entries_path,
            num_vectors=shape[0],
            vector_dim=shape[1],
        )

    shards: list[ShardInfo] = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = {pool.submit(_probe_shard, vp): vp for vp in vector_files}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Discovering shards"):
            result = fut.result()
            if result is not None:
                shards.append(result)

    return shards
