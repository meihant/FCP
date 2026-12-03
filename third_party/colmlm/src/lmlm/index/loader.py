"""Universal index loader with automatic type detection.

Given an index directory, detects the index type from its file structure
and returns a ``SearchableIndex``. Supports all index types:

- **Sharded large-scale** (``sharded_manifest.json`` present)
- **Non-sharded large-scale** (``manifest.json`` + ``faiss.index``, no metadata)
- **AskerIndex** (``asker_metadata.json`` present)
- **RetrieverIndex** (``retriever_metadata.json`` present)
- **DenseIndex** (``metadata.json`` present, no specialization)

Usage:
    from lmlm.index.loader import load_index, IndexLoadConfig
    config = IndexLoadConfig(use_gpu=True, nprobe=128, ef_search=128)
    index = load_index("/path/to/index", config)
    results = index.search(query_vectors, top_k=10)
"""

from pathlib import Path

import pyrallis
from loguru import logger

from lmlm.index.encoder_config import AskerEmbeddingConfig, ENCODER_CONFIG_FILENAME
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.searchable import SearchableIndex


def _attach_persisted_encoder_config(index: SearchableIndex, path: Path) -> None:
    """Read the persisted encoder spec from *path* and attach as ``index.encoder_config``.

    Sets ``index.encoder_config = None`` when the file is absent, so callers
    can rely on the attribute always being defined.
    """
    encoder_config_path = path / ENCODER_CONFIG_FILENAME
    if not encoder_config_path.exists():
        index.encoder_config = None
        return
    with encoder_config_path.open("r") as f:
        index.encoder_config = pyrallis.load(AskerEmbeddingConfig, f)
    logger.info(
        f"Loaded persisted encoder spec from {encoder_config_path} "
        f"(model={index.encoder_config.encoder_model_name})"
    )


def _apply_nprobe(index, nprobe: int) -> None:
    """Set nprobe on a loaded index (handles DenseIndex, LargeScaleIndex, ShardedIndexSearcher)."""
    from lmlm.index.large_scale_index.build_index import _set_nprobe

    # DenseIndex
    if hasattr(index, "_active_index"):
        _set_nprobe(index._active_index, nprobe)
    # LargeScaleIndex wraps a DenseIndex as _index
    elif hasattr(index, "_index") and hasattr(index._index, "_active_index"):
        _set_nprobe(index._index._active_index, nprobe)
    # ShardedIndexSearcher passes nprobe per-call via _nprobe
    elif hasattr(index, "_nprobe"):
        index._nprobe = nprobe


def _apply_ef_search(index, ef_search: int) -> None:
    """Set HNSW efSearch on a loaded index (handles DenseIndex, LargeScaleIndex, ShardedIndexSearcher)."""
    from lmlm.index.large_scale_index.build_index import _set_ef_search

    # DenseIndex
    if hasattr(index, "_active_index"):
        _set_ef_search(index._active_index, ef_search)
    # LargeScaleIndex wraps a DenseIndex as _index
    elif hasattr(index, "_index") and hasattr(index._index, "_active_index"):
        _set_ef_search(index._index._active_index, ef_search)
    # ShardedIndexSearcher passes ef_search per-call via _ef_search
    elif hasattr(index, "_ef_search"):
        index._ef_search = ef_search


def load_index(path: Path, config: IndexLoadConfig) -> SearchableIndex:
    """Load an index from disk, auto-detecting its type.

    Detection order (first match wins):
        1. ``sharded_manifest.json`` → ``ShardedIndexSearcher``
        2. ``manifest.json`` + ``index_config.json`` → ``LargeScaleIndex``
        3. ``asker_metadata.json`` → ``AskerIndex``
        4. ``retriever_metadata.json`` → ``RetrieverIndex``
        5. ``metadata.json`` → ``DenseIndex``

    Args:
        path: Directory containing the index files.
        config: Load-time configuration (GPU, nprobe, etc.).

    Returns:
        A ``SearchableIndex`` subclass instance.

    Raises:
        ValueError: If no recognized index structure is found.
    """
    path = Path(path)

    # --- Sharded large-scale index ---
    if (path / "sharded_manifest.json").exists():
        from lmlm.index.large_scale_index.sharded_search import ShardedIndexSearcher

        if config.merge_shards:
            index = ShardedIndexSearcher.load_merged(
                path,
                use_gpu=config.use_gpu,
                gpu_ids=config.gpu_ids,
                use_float16=config.use_float16,
                db_path=config.db_path,
                num_resolve_workers=config.num_resolve_workers,
                db_resolution_config=config.db_resolution_config,
                use_sqlite_id_mapping=config.use_sqlite_id_mapping,
            )
            if config.nprobe is not None:
                _apply_nprobe(index, config.nprobe)
            if config.ef_search is not None:
                _apply_ef_search(index, config.ef_search)
            _attach_persisted_encoder_config(index, path)
            return index

        index = ShardedIndexSearcher.load(
            path,
            use_gpu=config.use_gpu,
            gpu_ids=config.gpu_ids,
            use_float16=config.use_float16,
            nprobe=config.nprobe,
            ef_search=config.ef_search,
            num_search_workers=config.num_search_workers,
            db_path=config.db_path,
            num_resolve_workers=config.num_resolve_workers,
            db_resolution_config=config.db_resolution_config,
            use_sqlite_id_mapping=config.use_sqlite_id_mapping,
        )
        _attach_persisted_encoder_config(index, path)
        return index

    # --- Non-sharded large-scale index (manifest + faiss-only) ---
    if (path / "manifest.json").exists() and (path / "index_config.json").exists():
        from lmlm.index.large_scale_index.search import LargeScaleIndex

        index = LargeScaleIndex.load(
            path,
            use_gpu=config.use_gpu,
            gpu_ids=config.gpu_ids,
            use_float16=config.use_float16,
            db_path=config.db_path,
            num_resolve_workers=config.num_resolve_workers,
            db_resolution_config=config.db_resolution_config,
            use_sqlite_id_mapping=config.use_sqlite_id_mapping,
        )
        if config.nprobe is not None:
            _apply_nprobe(index, config.nprobe)
        if config.ef_search is not None:
            _apply_ef_search(index, config.ef_search)
        _attach_persisted_encoder_config(index, path)
        return index

    # --- AskerIndex ---
    if (path / "asker_metadata.json").exists():
        from lmlm.index.asker_index import AskerIndex

        index = AskerIndex.load(
            path,
            encoder_device=config.encoder_device,
            use_gpu=config.use_gpu,
            gpu_ids=config.gpu_ids,
        )
        logger.info(f"Loaded AskerIndex: {index.size} entries")
        if config.nprobe is not None:
            _apply_nprobe(index._index, config.nprobe)
        if config.ef_search is not None:
            _apply_ef_search(index._index, config.ef_search)
        return index

    # --- RetrieverIndex ---
    if (path / "retriever_metadata.json").exists():
        from lmlm.index.retriever_index import RetrieverIndex

        index = RetrieverIndex.load(
            path,
            use_gpu=config.use_gpu,
            gpu_ids=config.gpu_ids,
        )
        logger.info(f"Loaded RetrieverIndex: {index.size} entries")
        if config.nprobe is not None:
            _apply_nprobe(index._index, config.nprobe)
        if config.ef_search is not None:
            _apply_ef_search(index._index, config.ef_search)
        return index

    # --- Plain DenseIndex ---
    if (path / "metadata.json").exists():
        from lmlm.index.core import DenseIndex

        index = DenseIndex.load(
            path,
            use_gpu=config.use_gpu,
            gpu_ids=config.gpu_ids,
        )
        logger.info(f"Loaded DenseIndex: {index.total_vectors} vectors")
        if config.nprobe is not None:
            _apply_nprobe(index, config.nprobe)
        if config.ef_search is not None:
            _apply_ef_search(index, config.ef_search)
        return index

    raise ValueError(
        f"Could not detect index type at {path}. "
        f"Expected one of: sharded_manifest.json, manifest.json + index_config.json, "
        f"asker_metadata.json, retriever_metadata.json, or metadata.json"
    )
