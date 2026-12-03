"""Shared abstract base class for all index types.

Any index — whether a small in-memory ``DenseIndex``, an ``AskerIndex``,
a ``RetrieverIndex``, a ``LargeScaleIndex``, or a ``ShardedIndexSearcher`` —
must subclass ``SearchableIndex`` so that downstream code can use them
interchangeably.

Usage:
    from lmlm.index.searchable import SearchableIndex

    def retrieve_facts(index: SearchableIndex, query_vectors, top_k=10):
        return index.search(query_vectors, top_k=top_k)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from lmlm.index.core import SearchResult


class SearchableIndex(ABC):
    """Abstract base class shared by all index implementations.

    Provides two search interfaces:
    - ``search``: returns structured ``SearchResult`` objects with metadata.
    - ``search_vectors``: returns raw FAISS ``(scores, indices)`` arrays
      for maximum performance when metadata is not needed.
    """

    @property
    @abstractmethod
    def dim(self) -> int:
        """Dimensionality of indexed vectors."""
        ...

    @property
    @abstractmethod
    def total_vectors(self) -> int:
        """Total number of vectors in the index."""
        ...

    @abstractmethod
    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        """Search for the top-k most similar entries.

        Args:
            query_vectors: Query vectors, shape ``[N, dim]`` or ``[dim]``.
            top_k: Number of results to return per query.
            similarity_threshold: If set, only return results with
                score >= threshold.

        Returns:
            List of lists of ``SearchResult``, one per query.
        """
        ...

    @abstractmethod
    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return raw scores and integer IDs.

        Args:
            query_vectors: Query vectors, shape ``[N, dim]`` or ``[dim]``.
            top_k: Number of results per query.

        Returns:
            Tuple of ``(scores, indices)`` arrays, each shape ``[N, top_k]``.
        """
        ...

    def close(self) -> None:
        """Release resources (worker pools, DB connections, etc.).

        Default implementation is a no-op.  Subclasses that manage
        long-lived resources should override this.
        """
