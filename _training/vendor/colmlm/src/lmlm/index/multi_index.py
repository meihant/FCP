"""Combine several indexes into one searchable view, merging results by score.

Queries every wrapped :class:`SearchableIndex` with the *same* query vector and
returns the globally top-k results by similarity score. Useful when a single
retrieval should draw from multiple knowledge bases at once — e.g. evaluating a
TOFU-finetuned Co-LMLM checkpoint against both its (small) TOFU-bio index and the
(large) full-Wikipedia index, so out-of-domain questions (real authors, world
facts) can still be answered.

This is sound only when the wrapped indexes share (approximately) the same
embedding space, so their scores are comparable — which holds when they were
built by the same base retriever (or a light finetune of it). No vectors are
copied or merged on disk; each index is searched in place and the result lists
are merged in RAM.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from lmlm.index.core import SearchResult
from lmlm.index.searchable import SearchableIndex


class MultiIndex(SearchableIndex):
    def __init__(self, indexes: list[SearchableIndex]):
        if not indexes:
            raise ValueError("MultiIndex requires at least one index")
        self.indexes = indexes
        dims = {idx.dim for idx in indexes}
        if len(dims) != 1:
            raise ValueError(f"All indexes must share a dimensionality; got {dims}")
        self._dim = next(iter(dims))

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def total_vectors(self) -> int:
        return sum(idx.total_vectors for idx in self.indexes)

    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        # Query every index with top_k, then merge each query's results by score.
        per_index = [
            idx.search(query_vectors, top_k=top_k,
                       similarity_threshold=similarity_threshold)
            for idx in self.indexes
        ]
        n_queries = len(per_index[0])
        merged: list[list[SearchResult]] = []
        for q in range(n_queries):
            combined: list[SearchResult] = []
            for results in per_index:
                combined.extend(results[q])
            # higher score = more similar; stable sort keeps earlier-index ties first
            combined.sort(key=lambda r: r.score, reverse=True)
            merged.append(combined[:top_k])
        return merged

    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        # Merge raw (scores, ids); ids are offset per index so they stay unique.
        # Note: offset ids are not meaningful for entry lookup — prefer ``search``.
        offsets = np.cumsum([0] + [idx.total_vectors for idx in self.indexes[:-1]])
        all_scores, all_ids = [], []
        for idx, off in zip(self.indexes, offsets):
            scores, ids = idx.search_vectors(query_vectors, top_k=top_k)
            all_scores.append(np.atleast_2d(scores))
            all_ids.append(np.atleast_2d(ids) + off)
        scores = np.concatenate(all_scores, axis=1)
        ids = np.concatenate(all_ids, axis=1)
        order = np.argsort(-scores, axis=1)[:, :top_k]
        rows = np.arange(scores.shape[0])[:, None]
        return scores[rows, order], ids[rows, order]

    def close(self) -> None:
        for idx in self.indexes:
            idx.close()
