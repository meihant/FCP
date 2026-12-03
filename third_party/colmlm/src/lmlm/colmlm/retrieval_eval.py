"""FAISS index helpers and metric math for in-loop retrieval evaluation.

Kept separate from ``trainer.py`` so the metric functions are pure-numpy and
unit-testable without instantiating a trainer.

All vectors passed into ``_build_flat_ip_index_with_fallback`` must be
L2-normalized, contiguous float32. Cosine similarity is recovered via
``IndexFlatIP`` on normalized vectors.
"""

from __future__ import annotations

import faiss
import numpy as np
import torch
from loguru import logger


# Cap on the FAISS top-k retrieved per query when computing retrieval metrics.
# Full-DB ranking (k_full == n_db) blows up memory and sort cost at large pool
# sizes; truncating to this depth bounds MRR's reported value at 1/(_MRR_DEPTH_CAP+1)
# for any query whose gold ranks beyond the cap.
_MRR_DEPTH_CAP = 1000


def _build_flat_ip_index_with_fallback(
        vectors: np.ndarray,
        gpu_id: int | None,
) -> tuple[faiss.Index, object | None]:
    """Build a FAISS ``IndexFlatIP`` index, optionally on GPU.

    Args:
        vectors: ``[N, D]`` L2-normalized float32 C-contiguous matrix.
        gpu_id: When ``None``, build a CPU index. Otherwise attempt the GPU
            clone with ``useFloat16=False`` and fall back to CPU on
            ``RuntimeError`` or ``MemoryError`` (logged as a warning).

    Returns:
        ``(index, gpu_resources)``. The caller MUST keep ``gpu_resources``
        alive for the lifetime of a GPU index (``StandardGpuResources``
        otherwise gets garbage-collected and the GPU index becomes invalid).
    """
    if vectors.dtype != np.float32:
        raise ValueError(f"vectors must be float32, got {vectors.dtype}")
    if not vectors.flags["C_CONTIGUOUS"]:
        raise ValueError("vectors must be C-contiguous")
    if vectors.ndim != 2:
        raise ValueError(f"vectors must be 2-D, got shape {vectors.shape}")

    dim = vectors.shape[1]
    cpu_index = faiss.IndexFlatIP(dim)
    cpu_index.add(vectors)

    if gpu_id is None:
        return cpu_index, None

    try:
        res = faiss.StandardGpuResources()
        co = faiss.GpuClonerOptions()
        co.useFloat16 = False
        gpu_index = faiss.index_cpu_to_gpu(res, gpu_id, cpu_index, co)
        return gpu_index, res
    except (RuntimeError, MemoryError) as e:
        logger.warning(
            f"FAISS GPU index build failed ({type(e).__name__}: {e}); "
            f"falling back to CPU IndexFlatIP."
        )
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return cpu_index, None


def compute_retrieval_metrics(
        query_vectors: np.ndarray,
        db_vectors: np.ndarray,
        gold_ids: np.ndarray,
        top_k: int,
        gpu_id: int | None = None,
) -> tuple[float, float, float]:
    """Compute (MRR, AP@k, Recall@1) for one retrieval direction.

    Args:
        query_vectors: ``[N_q, D]`` float32, L2-normalized.
        db_vectors: ``[N_db, D]`` float32, L2-normalized.
        gold_ids: ``[N_q]`` int64 — for each query, the row index in ``db_vectors``
            that is the gold positive. Must be in ``[0, N_db)``.
        top_k: cutoff for AP@k.
        gpu_id: passed through to ``_build_flat_ip_index_with_fallback``.

    Returns:
        ``(mrr, ap_at_k, recall_at_1)`` as plain Python floats. When
        ``N_q == 0`` or ``N_db == 0``, returns ``(0.0, 0.0, 0.0)``.

    Definitions (single-relevant-item-per-query, which holds here):
        - rank_i = 1-based rank of the gold item in the FAISS top-``k_full``
          ranking, where ``k_full = min(n_db, max(top_k, _MRR_DEPTH_CAP))``.
          A gold beyond ``k_full`` is treated as "not found" (rank → sentinel).
        - MRR = mean(1 / rank_i) over all queries, with 0 for not-found.
        - AP@k = mean(1 / rank_i if rank_i <= k else 0) — equivalent to
          Precision@(rank_i) when the single relevant item is in the top-k;
          this is the standard single-relevant-item AP definition.
        - Recall@1 = mean(1 if rank_i == 1 else 0).
    """
    if query_vectors.shape[0] == 0 or db_vectors.shape[0] == 0:
        return 0.0, 0.0, 0.0

    index, _gpu_res = _build_flat_ip_index_with_fallback(db_vectors, gpu_id)
    n_db = db_vectors.shape[0]
    # Cap the ranking depth we ask FAISS for. Asking for the full ranking
    # (k_full == n_db) is O(n_db) memory per query and O(n_db log n_db) sort
    # cost; at pool sizes ~10k+ this dominates runtime. Truncating means a
    # query whose gold lands past _MRR_DEPTH_CAP contributes 0 to MRR/AP/R@1
    # (same path as "not found"). With cap=1000 the bias on MRR is bounded
    # by 1/1001 (< 0.001) per such query — negligible vs. observed scores.
    k_full = min(n_db, max(top_k, _MRR_DEPTH_CAP))

    _scores, ids = index.search(query_vectors, k_full)
    # ids: [N_q, n_db] int64. For each row, find the position of gold_ids[i].
    n_q = query_vectors.shape[0]
    ranks = np.full(n_q, n_db + 1, dtype=np.int64)  # Sentinel: "not found".
    matches = (ids == gold_ids[:, None])  # [N_q, n_db]
    # argmax returns first True per row when there is at least one True.
    has_match = matches.any(axis=1)
    first_match = matches.argmax(axis=1)
    # Convert 0-based position → 1-based rank for rows with a match.
    ranks[has_match] = first_match[has_match] + 1

    # MRR over all queries (queries with no match contribute 0).
    inv_rank = np.where(has_match, 1.0 / ranks, 0.0)
    mrr = float(inv_rank.mean())

    # AP@k for single-relevant-item: 1/rank if rank<=k else 0.
    ap_at_k = float(
        np.where((ranks <= top_k) & has_match, 1.0 / ranks, 0.0).mean()
    )

    # Recall@1
    recall1 = float(((ranks == 1) & has_match).mean())

    return mrr, ap_at_k, recall1
