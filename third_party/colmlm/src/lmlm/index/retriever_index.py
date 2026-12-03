"""LMLM-retriever retrieval index.

Wraps the core DenseIndex with model metadata storage. Unlike the AskerIndex,
the RetrieverIndex does NOT load the LMLM model — it only stores the
ModelingConfig (from colmlm.config) and checkpoint path so that any
user can load the correct model to produce query vectors.

At search time, the caller is responsible for producing the query vector and
passing it to the index. The index keys on ``<FACT>`` hidden states extracted
from annotated document context.

Usage:
    # Build index with pre-computed vectors
    index = RetrieverIndex.create(
        modeling_config=modeling_config,
        checkpoint_path="/path/to/checkpoint",
        index_config=index_config,
    )
    index.build(entries)

    # Search with a pre-computed vector from the LMLM model
    results = index.search(query_vector, top_k=5)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pyrallis
from loguru import logger

from lmlm.index.core import DenseIndex, IndexConfig, IndexEntry, SearchResult
from lmlm.index.searchable import SearchableIndex
from lmlm.colmlm.config import ModelingConfig


@dataclass
class RetrieverIndexEntry:
    """An entry for the LMLM-retriever index.

    The vector is pre-computed by the LMLM-retriever model.
    text_value is the fact span. ``question_text`` (optional) is surfaced as
    ``SearchResult.text_key`` for interpretability when the index is keyed on
    question embeddings; it is ``None`` for the default context-keyed variant.
    """
    id: str
    vector: np.ndarray
    fact_span: str
    question_text: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


class RetrieverIndex(SearchableIndex):
    """LMLM-retriever retrieval index.

    Stores pre-computed fact vectors from the LMLM-retriever model along with
    a ModelingConfig and checkpoint path. Does NOT load any model — the caller
    must produce query vectors externally and pass them to search().

    Keys on ``<FACT>`` hidden states extracted from annotated document context.
    """

    def __init__(
            self,
            dense_index: DenseIndex,
            modeling_config: ModelingConfig,
            checkpoint_path: str,
    ):
        self._index = dense_index
        self.modeling_config = modeling_config
        self.checkpoint_path = checkpoint_path

    @classmethod
    def create(
            cls,
            modeling_config: ModelingConfig,
            checkpoint_path: str,
            index_config: IndexConfig,
    ) -> "RetrieverIndex":
        """Create a new empty RetrieverIndex.

        Args:
            modeling_config: The ModelingConfig used to train the retriever model.
            checkpoint_path: Path to the trained model checkpoint.
            index_config: FAISS index configuration.
        """
        dense_index = DenseIndex(index_config)
        return cls(dense_index, modeling_config, checkpoint_path)

    def add(self, entries: list[RetrieverIndexEntry]) -> None:
        """Add pre-computed entries to the index.

        Args:
            entries: Entries with pre-computed vectors.
        """
        if not entries:
            return

        index_entries = [
            IndexEntry(
                id=e.id,
                vector=e.vector,
                text_value=e.fact_span,
                text_key=e.question_text,
                metadata=e.metadata,
            )
            for e in entries
        ]
        self._index.add(index_entries)

    def build(
            self,
            entries: list[RetrieverIndexEntry],
            train_vectors: Optional[np.ndarray] = None,
    ) -> None:
        """Build the index from a full set of entries.

        Args:
            entries: All entries to index.
            train_vectors: Optional training vectors for IVF indices.
        """
        if not entries:
            return

        index_entries = [
            IndexEntry(
                id=e.id,
                vector=e.vector,
                text_value=e.fact_span,
                text_key=e.question_text,
                metadata=e.metadata,
            )
            for e in entries
        ]
        self._index.build(index_entries, train_vectors=train_vectors)

    def search_single(
            self,
            query_vector: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search using a single pre-computed query vector.

        Args:
            query_vector: A pre-computed hidden-state vector of shape [dim]. The
                index itself is agnostic to the hidden-state source.
            top_k: Number of results.
            similarity_threshold: Minimum similarity score.

        Returns:
            List of SearchResult objects.
        """
        results = self._index.search(
            query_vector,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        return results[0]

    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        """Search with one or more query vectors.

        Conforms to the ``SearchableIndex`` protocol.

        Args:
            query_vectors: Shape [N, dim] or [dim].
            top_k: Number of results per query.
            similarity_threshold: Minimum similarity score.

        Returns:
            List of lists of SearchResult.
        """
        return self._index.search(
            query_vectors,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return raw FAISS scores and integer IDs.

        Args:
            query_vectors: Query vectors, shape [N, dim] or [dim].
            top_k: Number of results per query.

        Returns:
            Tuple of (scores, indices) arrays, each shape [N, top_k].
        """
        return self._index.search_vectors(query_vectors, top_k)

    @property
    def size(self) -> int:
        return self._index.size

    @property
    def total_vectors(self) -> int:
        return self._index.total_vectors

    @property
    def dim(self) -> int:
        return self._index.dim

    def save(self, path: Path) -> None:
        """Save the index and model metadata to disk."""
        path = Path(path)
        self._index.save(path)

        # Save ModelingConfig as YAML via pyrallis
        with open(path / "modeling_config.yaml", "w") as f:
            pyrallis.dump(self.modeling_config, f)

        # Save checkpoint path
        retriever_meta = {
            "checkpoint_path": self.checkpoint_path,
        }
        with open(path / "retriever_metadata.json", "w") as f:
            json.dump(retriever_meta, f)

        logger.info(f"Saved RetrieverIndex to {path}")

    @classmethod
    def load(
            cls,
            path: Path,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
    ) -> "RetrieverIndex":
        """Load a RetrieverIndex from disk.

        Args:
            path: Directory containing saved index files.
            use_gpu: Whether to place FAISS index on GPU.
            gpu_ids: Specific GPU IDs for FAISS.
        """
        path = Path(path)

        with open(path / "modeling_config.yaml", "r") as f:
            modeling_config = pyrallis.load(ModelingConfig, f)

        # Load checkpoint path. Any extra keys in the metadata (e.g. a legacy
        # ``index_type`` field) are ignored by ``json.load``.
        with open(path / "retriever_metadata.json", "r") as f:
            retriever_meta = json.load(f)
        checkpoint_path = retriever_meta["checkpoint_path"]

        dense_index = DenseIndex.load(path, use_gpu=use_gpu, gpu_ids=gpu_ids)

        logger.info(f"Loaded RetrieverIndex from {path} (checkpoint: {checkpoint_path})")
        return cls(dense_index, modeling_config, checkpoint_path)
