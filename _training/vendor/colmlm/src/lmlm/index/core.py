"""Core dense retrieval index built on FAISS.

Provides a shared index implementation used by both LMLM-asker and LMLM-retriever.
Supports:
- Building from a set of entries and incrementally adding more
- Top-k search with optional similarity threshold
- Multiple index types: Flat (exact), IVF (approximate), HNSW (approximate)
- Multi-GPU index placement
- Billion-scale design via IVF + on-disk support
"""

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import faiss
import numpy as np
from loguru import logger

from lmlm.index.searchable import SearchableIndex


def _walk_hnsw_levels(index: faiss.Index, fn) -> None:
    """Call ``fn(hnsw)`` on every HNSW level found inside ``index``.

    Walks IndexPreTransform wrappers (OPQ/PCA/...) and IVF coarse quantizers,
    so factory strings like ``"OPQ240,IVF262144_HNSW32,PQ240"`` reach their
    nested HNSW quantizer, not just top-level HNSW indices. Best effort: if
    a sub-index doesn't expose the expected attributes, it is skipped silently.
    """
    def _unwrap_pretransform(idx: faiss.Index) -> faiss.Index:
        cur = idx
        while True:
            try:
                sub = cur.index
            except Exception:
                sub = None
            if sub is None or sub is cur:
                return cur
            cur = sub

    def _visit(idx: faiss.Index) -> None:
        if idx is None:
            return

        base = _unwrap_pretransform(idx)

        try:
            downcast = faiss.downcast_index(base)
        except Exception:
            downcast = base

        if hasattr(downcast, "hnsw"):
            try:
                fn(downcast.hnsw)
            except Exception:
                pass

        try:
            ivf = faiss.extract_index_ivf(base)
        except Exception:
            ivf = None
        if ivf is not None:
            try:
                q = ivf.quantizer
            except Exception:
                q = None
            if q is not None:
                _visit(q)

    _visit(index)


def _apply_hnsw_settings(index: faiss.Index, ef_construction: int, ef_search: int) -> None:
    """Apply efConstruction/efSearch to every HNSW level found inside ``index``.

    See ``_walk_hnsw_levels`` for traversal semantics.
    """
    def _set(hnsw) -> None:
        hnsw.efConstruction = ef_construction
        hnsw.efSearch = ef_search

    _walk_hnsw_levels(index, _set)


class IndexType(str, Enum):
    """Supported FAISS index types."""
    FLAT = "flat"  # Exact search (IndexFlatIP)
    IVF_FLAT = "ivf_flat"  # Approximate: inverted file with flat quantizer
    HNSW = "hnsw"  # Approximate: hierarchical navigable small world


class Metric(str, Enum):
    """FAISS distance metric."""
    INNER_PRODUCT = "inner_product"
    L2 = "l2"


@dataclass
class IndexEntry:
    """A single entry to be added to the index."""
    id: str
    vector: np.ndarray
    text_value: str
    text_key: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """A single result from an index search."""
    id: str
    score: float
    text_value: str
    text_key: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    vector: Optional[np.ndarray] = None


@dataclass
class IndexConfig:
    """Configuration for building a DenseIndex.

    Two ways to specify the index type:
    1. Use ``index_type`` (enum) for the built-in presets (Flat, IVF, HNSW).
    2. Set ``factory_string`` to use the FAISS index factory
       (see https://github.com/facebookresearch/faiss/wiki/The-index-factory).
       When set, ``factory_string`` takes precedence over ``index_type``.
    """
    dim: int
    index_type: IndexType = IndexType.FLAT
    factory_string: Optional[str] = None
    metric: Metric = Metric.INNER_PRODUCT
    # IVF parameters
    ivf_nlist: int = 4096
    ivf_nprobe: int = 64
    # HNSW parameters
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    # Multi-GPU
    use_gpu: bool = False
    gpu_ids: Optional[list[int]] = None
    normalize: bool = True


@dataclass
class IndexBuildSettings:
    """Index build settings (dim is determined at runtime from the model/encoder)."""
    index_type: IndexType = IndexType.FLAT
    ivf_nlist: int = 4096
    ivf_nprobe: int = 64
    hnsw_m: int = 32
    hnsw_ef_construction: int = 200
    hnsw_ef_search: int = 128
    use_gpu: bool = False
    gpu_ids: Optional[list[int]] = None

    def to_index_config(self, dim: int) -> IndexConfig:
        return IndexConfig(
            dim=dim,
            index_type=self.index_type,
            ivf_nlist=self.ivf_nlist,
            ivf_nprobe=self.ivf_nprobe,
            hnsw_m=self.hnsw_m,
            hnsw_ef_construction=self.hnsw_ef_construction,
            hnsw_ef_search=self.hnsw_ef_search,
            use_gpu=self.use_gpu,
            gpu_ids=self.gpu_ids,
        )


class DenseIndex(SearchableIndex):
    """FAISS-based dense retrieval index with metadata storage.

    Entries are stored with:
    - A unique string ID
    - A dense vector (indexed by FAISS for similarity search)
    - A text value (the fact span)
    - An optional text key (e.g. a question for LMLM-asker)
    - Arbitrary metadata dict

    The FAISS index handles only vectors; metadata is stored in a parallel
    dict keyed by internal integer ID, enabling billion-scale operation
    when combined with IVF indices and memory-mapped storage.
    """

    def __init__(self, config: IndexConfig, *, _index: Optional[faiss.Index] = None):
        self.config = config
        self._dim = config.dim

        # Internal stores: int_id -> entry metadata
        self._id_to_int: dict[str, int] = {}
        self._int_to_id: dict[int, str] = {}
        self._metadata: dict[int, dict[str, Any]] = {}
        self._text_values: dict[int, str] = {}
        self._text_keys: dict[int, Optional[str]] = {}
        self._next_int_id: int = 0

        # Build or accept a pre-built FAISS index
        self._index = _index if _index is not None else self._build_faiss_index(config)
        self._gpu_index: Optional[faiss.Index] = None
        self._gpu_resources = None  # prevent GC of StandardGpuResources

        if config.use_gpu:
            self._move_to_gpu(config.gpu_ids)

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _build_faiss_index(config: IndexConfig) -> faiss.Index:
        """Create the underlying FAISS index based on config."""
        dim = config.dim
        faiss_metric = (
            faiss.METRIC_INNER_PRODUCT
            if config.metric == Metric.INNER_PRODUCT
            else faiss.METRIC_L2
        )

        if config.factory_string is not None:
            index = faiss.index_factory(dim, config.factory_string, faiss_metric)
            _apply_hnsw_settings(index, config.hnsw_ef_construction, config.hnsw_ef_search)
            return index

        if config.index_type == IndexType.FLAT:
            index = faiss.IndexFlatIP(dim) if faiss_metric == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(dim)

        elif config.index_type == IndexType.IVF_FLAT:
            quantizer = faiss.IndexFlatIP(dim) if faiss_metric == faiss.METRIC_INNER_PRODUCT else faiss.IndexFlatL2(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, config.ivf_nlist, faiss_metric)
            index.nprobe = config.ivf_nprobe

        elif config.index_type == IndexType.HNSW:
            index = faiss.IndexHNSWFlat(dim, config.hnsw_m, faiss_metric)
            index.hnsw.efConstruction = config.hnsw_ef_construction
            index.hnsw.efSearch = config.hnsw_ef_search

        else:
            raise ValueError(f"Unknown index type: {config.index_type}")

        return index

    def _move_to_gpu(
            self,
            gpu_ids: Optional[list[int]] = None,
            use_float16: bool = False,
    ) -> None:
        """Move the FAISS index to GPU(s).

        Args:
            gpu_ids: Specific GPU IDs to use. None = all available GPUs.
            use_float16: Use float16 lookup tables on GPU. Reduces shared memory
                usage for IVF+PQ indices.
        """
        if gpu_ids is not None and len(gpu_ids) == 1:
            co = faiss.GpuClonerOptions()
            co.useFloat16 = use_float16
            self._gpu_resources = faiss.StandardGpuResources()
            self._gpu_index = faiss.index_cpu_to_gpu(self._gpu_resources, gpu_ids[0], self._index, co)
        else:
            co = faiss.GpuMultipleClonerOptions()
            co.useFloat16 = use_float16
            self._gpu_index = faiss.index_cpu_to_all_gpus(self._index, co)
        logger.info(f"Moved FAISS index to GPU(s): {gpu_ids or 'all'} (float16={use_float16})")

    @property
    def _active_index(self) -> faiss.Index:
        """Return the GPU index if available, otherwise CPU index."""
        return self._gpu_index if self._gpu_index is not None else self._index

    @property
    def size(self) -> int:
        """Number of entries in the index."""
        return self._next_int_id

    @property
    def total_vectors(self) -> int:
        """Total number of vectors in the index."""
        return self._active_index.ntotal

    @property
    def is_trained(self) -> bool:
        """Whether the FAISS index is trained (relevant for IVF)."""
        return self._active_index.is_trained

    def train(self, vectors: np.ndarray) -> None:
        """Train the index (required for IVF before adding vectors).

        Args:
            vectors: Training vectors, shape [N, dim]. For IVF, N should be
                     significantly larger than ivf_nlist.
        """
        vectors = self._normalize(vectors)
        if self._gpu_index is not None:
            self._gpu_index.train(vectors)
            # Copy trained state back to CPU index
            self._index = faiss.index_gpu_to_cpu(self._gpu_index)
        else:
            self._index.train(vectors)
        logger.info(f"Trained FAISS index with {vectors.shape[0]} vectors")

    def _normalize(self, vectors: np.ndarray) -> np.ndarray:
        """L2-normalize vectors for inner-product (cosine) similarity."""
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self.config.normalize:
            faiss.normalize_L2(vectors)
        return vectors

    def add(self, entries: list[IndexEntry]) -> None:
        """Add entries to the index.

        Args:
            entries: List of IndexEntry objects to add.

        Raises:
            RuntimeError: If the index requires training and is not yet trained.
        """
        if not entries:
            return

        if not self.is_trained:
            raise RuntimeError(
                "Index must be trained before adding entries. "
                "Call index.train(vectors) first."
            )

        vectors = np.stack([e.vector for e in entries], axis=0)
        vectors = self._normalize(vectors)

        start_id = self._next_int_id
        for i, entry in enumerate(entries):
            int_id = start_id + i
            self._id_to_int[entry.id] = int_id
            self._int_to_id[int_id] = entry.id
            self._metadata[int_id] = entry.metadata
            self._text_values[int_id] = entry.text_value
            self._text_keys[int_id] = entry.text_key
        self._next_int_id = start_id + len(entries)

        self._active_index.add(vectors)

    def add_vectors(self, vectors: np.ndarray) -> None:
        """Add raw vectors without metadata tracking.

        Use this for large-scale bulk loading where metadata is managed
        externally (e.g. via a shard manifest). The vectors receive
        sequential FAISS integer IDs starting from the current count.

        Args:
            vectors: Vectors to add, shape [N, dim].

        Raises:
            RuntimeError: If the index requires training and is not yet trained.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Index must be trained before adding vectors. "
                "Call index.train(vectors) first."
            )
        vectors = self._normalize(vectors)
        self._active_index.add(vectors)
        self._next_int_id += vectors.shape[0]

    def build(self, entries: list[IndexEntry], train_vectors: Optional[np.ndarray] = None) -> None:
        """Build the index from scratch with a set of entries.

        For IVF indices, if train_vectors is not provided, the entry vectors
        themselves are used for training.

        Args:
            entries: Full set of entries to index.
            train_vectors: Optional separate training vectors for IVF.
        """
        if not entries:
            logger.warning("build() called with empty entries list")
            return

        vectors = np.stack([e.vector for e in entries], axis=0)

        if not self.is_trained:
            tv = train_vectors if train_vectors is not None else vectors
            self.train(tv)

        self.add(entries)
        logger.info(f"Built index with {len(entries)} entries (dim={self.dim})")

    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
            return_vectors: bool = False,
    ) -> list[list[SearchResult]]:
        """Search for the top-k most similar entries.

        Args:
            query_vectors: Query vectors, shape [N, dim] or [dim].
            top_k: Number of results to return per query.
            similarity_threshold: If set, only return results with score >= threshold.
            return_vectors: If True, include the entry vectors in results.

        Returns:
            List of lists of SearchResult, one per query.
        """
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)

        query_vectors = self._normalize(query_vectors)
        scores, indices = self._active_index.search(query_vectors, top_k)

        results: list[list[SearchResult]] = []
        for q_idx in range(query_vectors.shape[0]):
            query_results: list[SearchResult] = []
            for rank in range(top_k):
                int_id = int(indices[q_idx, rank])
                score = float(scores[q_idx, rank])

                if int_id < 0:
                    continue
                if similarity_threshold is not None and score < similarity_threshold:
                    continue

                entry_id = self._int_to_id[int_id]
                vector = None
                if return_vectors:
                    vector = self._active_index.reconstruct(int_id)

                query_results.append(SearchResult(
                    id=entry_id,
                    score=score,
                    text_value=self._text_values[int_id],
                    text_key=self._text_keys[int_id],
                    metadata=self._metadata[int_id],
                    vector=vector,
                ))
            results.append(query_results)
        return results

    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return raw FAISS results without metadata lookup.

        Useful for large-scale indices where metadata is managed externally.

        Args:
            query_vectors: Query vectors, shape [N, dim] or [dim].
            top_k: Number of results per query.

        Returns:
            Tuple of (scores, indices) arrays, each shape [N, top_k].
        """
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        query_vectors = self._normalize(query_vectors)
        return self._active_index.search(query_vectors, top_k)

    def save(self, path: Path) -> None:
        """Save the index to disk.

        Saves the FAISS index and metadata store as separate files.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Save FAISS index (always save CPU version)
        cpu_index = self._index if self._gpu_index is None else faiss.index_gpu_to_cpu(self._gpu_index)
        faiss.write_index(cpu_index, str(path / "faiss.index"))

        # Save metadata
        metadata = {
            "config": self._config_to_dict(),
            "id_to_int": self._id_to_int,
            "int_to_id": {str(k): v for k, v in self._int_to_id.items()},
            "text_values": {str(k): v for k, v in self._text_values.items()},
            "text_keys": {str(k): v for k, v in self._text_keys.items()},
            "metadata": {str(k): v for k, v in self._metadata.items()},
            "next_int_id": self._next_int_id,
        }
        with open(path / "metadata.json", "w") as f:
            json.dump(metadata, f)

        logger.info(f"Saved index ({self.size} entries) to {path}")

    def save_faiss_only(self, path: Path) -> None:
        """Save only the FAISS index file (no metadata).

        For large-scale indices where metadata is managed externally.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        cpu_index = self._index if self._gpu_index is None else faiss.index_gpu_to_cpu(self._gpu_index)
        faiss.write_index(cpu_index, str(path / "faiss.index"))

        config_meta = {"config": self._config_to_dict(), "next_int_id": self._next_int_id}
        with open(path / "index_config.json", "w") as f:
            json.dump(config_meta, f)

        logger.info(f"Saved FAISS index ({self._active_index.ntotal} vectors) to {path}")

    def _config_to_dict(self) -> dict:
        return {
            "dim": self.config.dim,
            "index_type": self.config.index_type.value,
            "factory_string": self.config.factory_string,
            "metric": self.config.metric.value,
            "ivf_nlist": self.config.ivf_nlist,
            "ivf_nprobe": self.config.ivf_nprobe,
            "hnsw_m": self.config.hnsw_m,
            "hnsw_ef_construction": self.config.hnsw_ef_construction,
            "hnsw_ef_search": self.config.hnsw_ef_search,
            "normalize": self.config.normalize,
        }

    @classmethod
    def _config_from_dict(cls, cfg_data: dict, use_gpu: bool = False,
                          gpu_ids: Optional[list[int]] = None) -> IndexConfig:
        return IndexConfig(
            dim=cfg_data["dim"],
            index_type=IndexType(cfg_data.get("index_type", "flat")),
            factory_string=cfg_data.get("factory_string"),
            metric=Metric(cfg_data.get("metric", "inner_product")),
            ivf_nlist=cfg_data.get("ivf_nlist", 4096),
            ivf_nprobe=cfg_data.get("ivf_nprobe", 64),
            hnsw_m=cfg_data.get("hnsw_m", 32),
            hnsw_ef_construction=cfg_data.get("hnsw_ef_construction", 200),
            hnsw_ef_search=cfg_data.get("hnsw_ef_search", 128),
            normalize=cfg_data.get("normalize", True),
            use_gpu=use_gpu,
            gpu_ids=gpu_ids,
        )

    @classmethod
    def load(cls, path: Path, use_gpu: bool = False, gpu_ids: Optional[list[int]] = None) -> "DenseIndex":
        """Load an index from disk.

        Args:
            path: Directory containing faiss.index and metadata.json.
            use_gpu: Whether to move the loaded index to GPU.
            gpu_ids: Specific GPU IDs to use (None = all GPUs).
        """
        path = Path(path)

        with open(path / "metadata.json", "r") as f:
            meta = json.load(f)

        config = cls._config_from_dict(meta["config"], use_gpu=use_gpu, gpu_ids=gpu_ids)
        faiss_index = faiss.read_index(str(path / "faiss.index"))

        instance = cls(config, _index=faiss_index)

        instance._id_to_int = meta["id_to_int"]
        instance._int_to_id = {int(k): v for k, v in meta["int_to_id"].items()}
        instance._text_values = {int(k): v for k, v in meta["text_values"].items()}
        instance._text_keys = {int(k): v for k, v in meta["text_keys"].items()}
        instance._metadata = {int(k): v for k, v in meta["metadata"].items()}
        instance._next_int_id = meta["next_int_id"]

        logger.info(f"Loaded index ({instance.size} entries, dim={instance.dim}) from {path}")
        return instance

    @classmethod
    def load_faiss_only(
            cls,
            path: Path,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
            use_float16: bool = False,
    ) -> "DenseIndex":
        """Load a FAISS-only index (no in-memory metadata).

        For large-scale indices built by the index builder, where metadata
        is stored externally in a shard manifest.

        Args:
            path: Directory containing faiss.index and index_config.json.
            use_gpu: Whether to move the loaded index to GPU.
            gpu_ids: Specific GPU IDs for FAISS.
            use_float16: Use float16 lookup tables on GPU.
        """
        path = Path(path)

        with open(path / "index_config.json", "r") as f:
            meta = json.load(f)

        # Pass use_gpu=False so __init__ skips GPU; we handle it below to support use_float16
        config = cls._config_from_dict(meta["config"])
        # Load the index fully into RAM (faiss default) — fastest for search. For very large
        # (e.g. 55GB) indices, set LMLM_FAISS_MMAP=1 to mmap instead: pages load on demand from
        # local SSD, trading some search speed for far lower RAM use. Useful when running several
        # concurrent retriever jobs that would otherwise OOM the box.
        if os.environ.get("LMLM_FAISS_MMAP") == "1":
            faiss_index = faiss.read_index(str(path / "faiss.index"), faiss.IO_FLAG_MMAP)
        else:
            faiss_index = faiss.read_index(str(path / "faiss.index"))

        instance = cls(config, _index=faiss_index)
        instance._next_int_id = meta.get("next_int_id", 0)

        if use_gpu:
            instance._move_to_gpu(gpu_ids, use_float16=use_float16)

        logger.info(
            f"Loaded FAISS-only index ({instance._active_index.ntotal} vectors, "
            f"dim={instance.dim}) from {path}"
        )
        return instance
