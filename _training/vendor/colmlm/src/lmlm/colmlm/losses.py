"""Contrastive loss functions for LMLM retriever pretraining.

Provides:
  - ``gather_embeddings``: differentiable gathering across DDP processes.
  - ``gather_embeddings_with_limit``: efficient gathering with Emax limiting.
  - ``ContrastiveLoss`` (base): shared interface for all contrastive losses.
  - ``InfoNCELoss``: bidirectional fact-question contrastive loss.
"""

from abc import ABC, abstractmethod
from typing import NamedTuple, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import torch.distributed.nn

    _has_distributed = True
except ImportError:
    _has_distributed = False


class GatherResult(NamedTuple):
    """Result of embedding gathering with optional limiting."""
    embeddings: torch.Tensor  # [N_total, D] gathered (and possibly trimmed) embeddings
    local_offset: int  # Offset of local embeddings within the gathered tensor
    num_used: int  # Number of embeddings actually used (for logging)
    skipped_gather: bool  # True if gather was skipped (all ranks had enough locally)


class EmbeddingSelectionResult(NamedTuple):
    """Result of selecting embeddings with Emax limiting."""
    embeddings: torch.Tensor  # Selected embeddings
    index_map: torch.Tensor  # Maps old indices to new indices (-1 if removed)
    grad_offset: int  # New offset of grad embeddings in the selected tensor
    num_selected: int  # Number of embeddings selected


# ---------------------------------------------------------------------------
# Distributed embedding gathering
# ---------------------------------------------------------------------------

def gather_embeddings(
        embeds: torch.Tensor,
        world_size: int = 1,
        rank: int = 0,
) -> torch.Tensor:
    """Gather embeddings across all DDP processes with full gradient flow.

    Uses ``torch.distributed.nn.all_gather`` (differentiable) so that
    gradients propagate to all ranks via ``reduce_scatter`` in the backward
    pass.  Handles variable-length inputs by padding to ``max_n`` before
    gathering, then unpadding each rank's contribution.

    Args:
        embeds: [N, D] local embeddings (N may differ across ranks).
        world_size: Total number of processes.
        rank: The current process rank.

    Returns:
        [sum(N_i), D] gathered embeddings from all ranks.
        Gradients flow to all ranks via reduce_scatter.
    """
    if world_size <= 1:
        return embeds

    assert _has_distributed, "torch.distributed is required for multi-GPU gathering"

    device = embeds.device
    local_n = torch.tensor([embeds.size(0)], device=device, dtype=torch.long)
    # Exchange embedding dim across ranks (needed when some ranks have empty tensors)
    local_d = torch.tensor([embeds.size(1) if embeds.ndim >= 2 else 0], device=device, dtype=torch.long)

    all_sizes = [torch.zeros(1, device=device, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_n)
    sizes = [s.item() for s in all_sizes]
    max_n = max(sizes)

    if max_n == 0:
        return embeds

    # Ensure we know D even if local embeddings are empty (1D)
    dist.all_reduce(local_d, op=dist.ReduceOp.MAX)
    D = local_d.item()

    # Ensure embeds is 2D [N, D] even if originally empty/1D
    if embeds.ndim < 2:
        embeds = embeds.new_zeros(0, D)

    if local_n.item() < max_n:
        pad = embeds.new_zeros(max_n - embeds.size(0), D)
        embeds_padded = torch.cat([embeds, pad], dim=0)
    else:
        embeds_padded = embeds

    # Differentiable all_gather — gradients flow back to all ranks via reduce_scatter.
    gathered = torch.distributed.nn.all_gather(embeds_padded)  # list of [max_n, D]

    # Unpad each rank's contribution
    chunks = [gathered[i][:sizes[i]] for i in range(world_size)]
    return torch.cat(chunks, dim=0)


def gather_embeddings_with_limit(
        embeds: torch.Tensor,
        world_size: int,
        rank: int,
        grad_start: int,
        grad_end: int,
        max_total_embeddings: Optional[int] = None,
) -> GatherResult:
    """Gather embeddings across ranks with optional limiting of the remote (gathered) portion.

    Local embeddings are NEVER trimmed — the caller is responsible for pre-selecting
    them (e.g. via ``select_embeddings_with_limit``). ``max_total_embeddings`` controls
    the total size of the returned tensor, but only the remote portion is trimmed.

    Trimming priority (highest → lowest):
      1. All local embeddings (always kept).
      2. Grad embeddings from every other rank (same microbatch, different device).
      3. Remaining remote embeddings chosen closest to the local rank first,
         until ``max_total_embeddings`` is reached.

    Args:
        embeds: [N_local, D] pre-selected local embeddings.
        world_size: Total number of processes.
        rank: The current process rank.
        grad_start: Start index of the grad slice within ``embeds``.
        grad_end: End index of the grad slice within ``embeds``.
        max_total_embeddings: Target total size after combining local + remote.
            ``None`` keeps everything gathered (original behaviour).

    Returns:
        GatherResult(embeddings, local_offset, num_used, skipped_gather).
        ``local_offset`` is the position of local embeddings in the returned tensor.
    """
    device = embeds.device
    local_n = embeds.size(0)

    if world_size <= 1:
        return GatherResult(
            embeddings=embeds,
            local_offset=0,
            num_used=local_n,
            skipped_gather=True,
        )

    # If every rank already has enough embeddings locally, skip the gather entirely.
    # Local embeddings are never trimmed, so there is nothing to gain from gathering.
    if max_total_embeddings is not None:
        min_local = torch.tensor([local_n], device=device, dtype=torch.long)
        dist.all_reduce(min_local, op=dist.ReduceOp.MIN)
        if min_local.item() >= max_total_embeddings:
            return GatherResult(
                embeddings=embeds,
                local_offset=0,
                num_used=local_n,
                skipped_gather=True,
            )

    # Exchange (local_n, grad_start, grad_end) with every other rank so we know
    # which slices of the gathered tensor carry gradients on their origin rank.
    rank_info = torch.tensor([local_n, grad_start, grad_end], device=device, dtype=torch.long)
    all_rank_infos = [torch.zeros(3, device=device, dtype=torch.long) for _ in range(world_size)]
    dist.all_gather(all_rank_infos, rank_info)

    all_sizes = [int(all_rank_infos[r][0].item()) for r in range(world_size)]
    local_offset = int(sum(all_sizes[:rank]))

    # Gradient flows through the local slice thanks to gather_embeddings' splice.
    gathered = gather_embeddings(embeds, world_size, rank)
    total_gathered = gathered.size(0)

    if max_total_embeddings is None or total_gathered <= max_total_embeddings:
        return GatherResult(
            embeddings=gathered,
            local_offset=local_offset,
            num_used=total_gathered,
            skipped_gather=False,
        )

    # --- Build keep mask ---------------------------------------------------
    keep_mask = torch.zeros(total_gathered, dtype=torch.bool, device=device)

    # 1. Always keep all local embeddings.
    keep_mask[local_offset: local_offset + local_n] = True

    # 2. Keep grad embeddings from every other rank.
    offset = 0
    for r in range(world_size):
        n_r = all_sizes[r]
        if r != rank:
            g_start = int(all_rank_infos[r][1].item())
            g_end = int(all_rank_infos[r][2].item())
            if g_end > g_start:
                keep_mask[offset + g_start: offset + g_end] = True
        offset += n_r

    # 3. Fill remaining slots with remote non-grad embeddings closest to local center.
    slots_remaining = max_total_embeddings - int(keep_mask.sum().item())
    if slots_remaining > 0:
        non_grad_idx = (~keep_mask).nonzero(as_tuple=True)[0]
        if non_grad_idx.numel() > 0:
            local_center = float(local_offset + local_n // 2)
            distances = (non_grad_idx.float() - local_center).abs()
            _, sorted_order = distances.sort()
            selected = non_grad_idx[sorted_order[:slots_remaining]]
            keep_mask[selected] = True

    trimmed = gathered[keep_mask]
    new_local_offset = int(keep_mask[:local_offset].sum().item())

    return GatherResult(
        embeddings=trimmed,
        local_offset=new_local_offset,
        num_used=trimmed.size(0),
        skipped_gather=False,
    )


def _select_random_around_grad(
        embeds: torch.Tensor,
        grad_start: int,
        grad_end: int,
        max_embeddings: int,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Select ``max_embeddings`` embeddings: the full grad slice plus a uniform
    random sample of the remaining (non-grad) embeddings.

    The grad slice (current microbatch) is always preserved in full. The extra
    negative slots are filled with embeddings drawn uniformly at random from the
    other microbatches, rather than a contiguous window around the grad slice.
    Embeddings from the same document are adjacent in the buffer, so a
    contiguous window yields highly correlated negatives; random sampling
    decorrelates them, which is better for learning rich representations.

    The grad slice is kept contiguous in the output (sampled negatives that
    originate before it are placed before it, those after it are placed after),
    so the returned grad offset still indexes a single contiguous slice.

    Returns:
        (selected_embeddings, selected_indices, new_grad_start) where
        ``selected_indices`` are the original indices of the selected
        embeddings (in output order) and ``new_grad_start`` is the offset of
        the grad slice within the selected tensor.
    """
    n = embeds.size(0)
    device = embeds.device
    grad_count = grad_end - grad_start

    if n <= max_embeddings:
        return embeds, torch.arange(n, device=device, dtype=torch.long), grad_start

    if grad_count >= max_embeddings:
        # Grad slice is larger than max - just return it.
        grad_idx = torch.arange(grad_start, grad_end, device=device, dtype=torch.long)
        return embeds[grad_start:grad_end], grad_idx, 0

    extra = max_embeddings - grad_count

    # Indices of all non-grad embeddings (from other microbatches).
    non_grad_idx = torch.cat([
        torch.arange(0, grad_start, device=device, dtype=torch.long),
        torch.arange(grad_end, n, device=device, dtype=torch.long),
    ])

    # Uniform random sample (without replacement) of `extra` non-grad indices.
    perm = torch.randperm(non_grad_idx.size(0), device=device)
    sampled = non_grad_idx[perm[:extra]]
    # Keep the grad slice contiguous: order sampled negatives by their original
    # position and split around the grad slice.
    sampled, _ = torch.sort(sampled)
    n_before = int((sampled < grad_start).sum())
    grad_idx = torch.arange(grad_start, grad_end, device=device, dtype=torch.long)

    selected_indices = torch.cat([sampled[:n_before], grad_idx, sampled[n_before:]])
    return embeds[selected_indices], selected_indices, n_before


def select_embeddings_with_limit(
        embeds: torch.Tensor,
        max_embeddings: Optional[int],
        grad_start: int,
        grad_end: int,
) -> EmbeddingSelectionResult:
    """Select a subset of embeddings around the grad slice, respecting max_embeddings.

    The grad slice (current microbatch) is always preserved in full; the
    remaining slots are filled with a uniform random sample of the other
    microbatches' embeddings (see ``_select_random_around_grad``).

    Args:
        embeds: [N, D] all local embeddings.
        max_embeddings: Maximum embeddings to select. None = no limit.
        grad_start: Start index of embeddings with gradients (current microbatch).
        grad_end: End index of embeddings with gradients.

    Returns:
        EmbeddingSelectionResult with selected embeddings, index mapping, and new grad offset.
    """
    n = embeds.size(0)
    device = embeds.device

    # No limit case
    if max_embeddings is None or n <= max_embeddings:
        index_map = torch.arange(n, device=device, dtype=torch.long)
        return EmbeddingSelectionResult(
            embeddings=embeds,
            index_map=index_map,
            grad_offset=grad_start,
            num_selected=n,
        )

    # Select the grad slice plus a uniform random sample of the other
    # microbatches' embeddings as negatives.
    selected, selected_indices, new_grad_start = _select_random_around_grad(
        embeds, grad_start, grad_end, max_embeddings
    )

    # Build index map: old_idx -> new_idx, -1 if removed
    index_map = torch.full((n,), -1, device=device, dtype=torch.long)
    index_map[selected_indices] = torch.arange(selected.size(0), device=device, dtype=torch.long)

    return EmbeddingSelectionResult(
        embeddings=selected,
        index_map=index_map,
        grad_offset=new_grad_start,
        num_selected=selected.size(0),
    )


# ---------------------------------------------------------------------------
# Base contrastive loss
# ---------------------------------------------------------------------------

class ContrastiveLoss(nn.Module, ABC):
    """Abstract base class for contrastive losses.

    Subclasses implement the similarity + loss computation. The base class
    provides shared utilities for distributed gathering and label caching.
    """

    def __init__(
            self,
            temperature: float = 0.07,
            rank: int = 0,
            world_size: int = 1,
            cache_labels: bool = True,
            max_total_embeddings: Optional[int] = None,
            use_post_sim_masking: bool = False,
    ):
        super().__init__()
        self.temperature = temperature
        self.rank = rank
        self.world_size = world_size
        self.cache_labels = cache_labels
        # Maximum total embeddings (local + remote) per loss call. Local embeddings are
        # never trimmed; only the gathered remote portion is subject to this limit.
        self.max_total_embeddings = max_total_embeddings
        # When True, ``forward`` applies a per-row post-similarity mask that caps the
        # number of candidates per query at ``max_total_embeddings``. Locals are always
        # kept; the positive column is always kept; remaining slots are filled with a
        # uniform-random sample of remote non-positive columns.
        self.use_post_sim_masking = use_post_sim_masking
        # Logged effective candidate count per query after masking (set in forward()).
        self.last_num_effective_candidates_per_query = 0.0

        # Label cache
        self._prev_num_logits = 0
        self._labels: dict[torch.device, torch.Tensor] = {}

    def _apply_post_sim_mask(
            self,
            sim: torch.Tensor,
            labels: torch.Tensor,
            local_offset: int,
            local_n: int,
            cap: int,
    ) -> torch.Tensor:
        """Per-row mask: keep all local columns + positive + random sample of remote-non-pos up to ``cap`` total.

        Sets non-kept cells of ``sim`` to ``-inf`` and returns the result. Soft cap:
        if the local-rank slice alone exceeds ``cap`` the function still keeps every
        local column (per-row count exceeds the cap; by design). The positive column
        for each row is always kept regardless of ``cap``.

        Args:
            sim: [V, N_gathered] similarity matrix.
            labels: [V] positive column indices; must lie in ``[0, N_gathered)``.
            local_offset: Start of this rank's local slice in the gathered tensor.
            local_n: Length of the local slice (``[local_offset, local_offset+local_n)``).
            cap: Target number of kept columns per row (soft cap; see above).

        Returns:
            ``sim`` with non-kept cells masked to ``-inf``.
        """
        V, N_gathered = sim.shape
        device = sim.device

        # If cap is non-positive or already exceeds the column count, nothing to mask.
        if cap <= 0 or N_gathered <= cap:
            return sim

        # 1. Build the "always-keep" mask: locals + positive column per row.
        keep = torch.zeros(V, N_gathered, dtype=torch.bool, device=device)
        if local_n > 0:
            keep[:, local_offset: local_offset + local_n] = True
        keep[torch.arange(V, device=device), labels] = True

        # Short-circuit: if every row already has >= cap kept columns from the
        # always-keep set, skip the random-sample step entirely.
        always_keep_counts = keep.sum(dim=1)  # [V]
        if (always_keep_counts >= cap).all():
            return sim.masked_fill(~keep, float("-inf"))

        # In this code path the short-circuit above did not fire, so at least
        # one row has always_keep_counts[i] < cap. Combined with the bound
        # always_keep_counts[i] <= local_n + 1, that forces local_n + 1 <= cap,
        # which in turn forces K_per_row[i] = max(cap, always_keep_counts[i]) = cap
        # for *every* row. So we just need the top ``cap`` cells per row.
        # Already-kept cells get +inf scores so they always rank inside the top
        # ``cap``; remaining slots are filled by uniform-random non-kept cells.
        # ``sorted=False`` is safe because K_per_row is constant -- we mark every
        # returned index uniformly, so order within the top-K does not matter.
        scores = torch.rand(V, N_gathered, device=device)
        scores = scores.masked_fill(keep, float("inf"))
        _, top_idx = torch.topk(scores, cap, dim=1, sorted=False)  # [V, cap]
        final_keep = torch.zeros_like(keep)
        final_keep.scatter_(1, top_idx, torch.ones_like(top_idx, dtype=torch.bool))

        return sim.masked_fill(~final_keep, float("-inf"))

    def _get_arange_labels(self, device: torch.device, num_logits: int, offset: int = 0) -> torch.Tensor:
        """Return arange labels with optional offset, using cache when possible."""
        cache_key_logits = num_logits * 10000 + offset
        if cache_key_logits != self._prev_num_logits or device not in self._labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long) + offset
            if self.cache_labels:
                self._labels[device] = labels
                self._prev_num_logits = cache_key_logits
        else:
            labels = self._labels[device]
        return labels

    def _gather(self, embeds: torch.Tensor) -> torch.Tensor:
        """Gather embeddings across DDP processes."""
        return gather_embeddings(embeds, world_size=self.world_size, rank=self.rank)

    def _gather_with_limit(
            self,
            embeds: torch.Tensor,
            grad_start: int,
            grad_end: int,
    ) -> GatherResult:
        """Gather embeddings with optional remote-portion limiting."""
        return gather_embeddings_with_limit(
            embeds,
            world_size=self.world_size,
            rank=self.rank,
            grad_start=grad_start,
            grad_end=grad_end,
            max_total_embeddings=self.max_total_embeddings,
        )

    def _get_rank_offset(self, local_size: int, device: torch.device) -> int:
        """Compute the global offset for the current rank's embeddings.

        Since different ranks may have different numbers of embeddings,
        we gather sizes from all ranks and sum sizes from ranks 0 to (rank-1).

        Args:
            local_size: Number of embeddings on this rank.
            device: Device to use for tensor operations.

        Returns:
            The offset (sum of sizes from all ranks before this one).
        """
        if self.world_size <= 1:
            return 0

        local_n = torch.tensor([local_size], device=device, dtype=torch.long)
        all_sizes = [torch.zeros(1, device=device, dtype=torch.long) for _ in range(self.world_size)]
        dist.all_gather(all_sizes, local_n)

        # Sum sizes from ranks 0 to (rank-1)
        offset = sum(all_sizes[i].item() for i in range(self.rank))
        return int(offset)

    @abstractmethod
    def forward(self, **kwargs) -> torch.Tensor:
        ...


# ---------------------------------------------------------------------------
# InfoNCE Loss
# ---------------------------------------------------------------------------

class InfoNCELoss(ContrastiveLoss):
    """Bidirectional InfoNCE contrastive loss for fact-question retrieval.

    Computes two losses and averages them:
      - Forward: facts @ questions.T (each fact retrieves its question)
      - Inverse: questions @ facts.T (each question retrieves its fact)

    Left side of similarity matrices: current microbatch embeddings (with grad).
    Right side: all accumulated embeddings gathered across GPUs.
    """

    def forward(
            self,
            mb_fact_embeds: torch.Tensor,
            mb_question_embeds: torch.Tensor,
            mb_fact_to_question_idx: torch.Tensor,
            all_fact_embeds: torch.Tensor,
            all_question_embeds: torch.Tensor,
            fact_grad_start: int,
            fact_grad_end: int,
            q_grad_start: int,
            q_grad_end: int,
    ) -> torch.Tensor:
        """Compute bidirectional InfoNCE loss.

        ``mb_fact_embeds`` and ``mb_question_embeds`` may span the full local
        GradCache pool — rows outside ``[fact_grad_start, fact_grad_end)`` /
        ``[q_grad_start, q_grad_end)`` are detached (no grad) and act as
        constant LHS rows in the similarity matmul. Detached LHS values still
        appear in the matmul backward: gradient flows to *live* RHS entries
        through the sum ``Σ_i LHS_i · residual_ik`` over the full pool, which
        is exactly the cross-microbatch interaction GradCache needs.

        Cross-entropy is **summed** over the full pool and divided by the
        grad-slice size (``fact_grad_end - fact_grad_start`` for the forward
        direction, ``q_grad_end - q_grad_start`` for the inverse direction).
        Combined with the trainer's per-microbatch
        ``fact_weight_frac = n_mb_facts / total_facts_global`` and
        ``× world_size`` scaling, this makes the per-step contrastive gradient
        (summed over N microbatch calls, DDP-averaged across ranks)
        mathematically identical to a single-batch contrastive loss over the
        full effective batch — including cross-microbatch inverse-direction
        contributions to fact gradients that mean-reduction or LHS-slicing
        would lose.

        Args:
            mb_fact_embeds: [N_all_facts, D] fact embeddings; rows outside the
                fact grad slice are detached.
            mb_question_embeds: [N_all_questions, D] question embeddings; rows
                outside the question grad slice are detached.
            mb_fact_to_question_idx: [N_all_facts] index into all_question_embeds; -1 = no positive.
            all_fact_embeds: [N_all_facts, D] all locally-selected fact embeddings.
            all_question_embeds: [N_all_questions, D] all locally-selected question embeddings.
            fact_grad_start: Start of the grad (current microbatch) slice in all_fact_embeds.
            fact_grad_end: End of the grad slice in all_fact_embeds.
            q_grad_start: Start of the grad slice in all_question_embeds.
            q_grad_end: End of the grad slice in all_question_embeds.

        Returns:
            Scalar loss (average of forward and inverse).
        """
        device = mb_fact_embeds.device

        # Normalize then gather (with optional remote limiting) to keep DDP collectives
        # in sync across ranks.
        all_facts_normed = F.normalize(all_fact_embeds, dim=-1)
        all_questions_normed = F.normalize(all_question_embeds, dim=-1)

        facts_result = self._gather_with_limit(all_facts_normed, fact_grad_start, fact_grad_end)
        q_result = self._gather_with_limit(all_questions_normed, q_grad_start, q_grad_end)

        all_facts_gathered = facts_result.embeddings
        all_questions_gathered = q_result.embeddings
        # local_offset is the position of this rank's embeddings in the gathered tensor.
        q_rank_offset = q_result.local_offset
        fact_rank_offset = facts_result.local_offset

        # Record key-set sizes: how many embeddings each query is compared against.
        self.last_num_gathered_questions = all_questions_gathered.size(0)
        self.last_num_gathered_facts = all_facts_gathered.size(0)

        # Now check if we have valid facts to compute loss
        valid_mask = mb_fact_to_question_idx >= 0
        if not valid_mask.any():
            # Return a zero that is still connected to the gathered tensors so that
            # reduce_scatter fires during backward on ALL ranks (not just those with
            # valid data), preventing a cross-rank deadlock.
            return (all_facts_gathered.sum() + all_questions_gathered.sum()) * 0.0

        mb_valid_facts = mb_fact_embeds[valid_mask]
        mb_valid_pos_indices = mb_fact_to_question_idx[valid_mask]
        V = mb_valid_facts.size(0)
        valid_local_indices = valid_mask.nonzero(as_tuple=True)[0]  # [V]; positions within all_fact_embeds

        mb_valid_facts_normed = F.normalize(mb_valid_facts, dim=-1)

        # Forward loss: facts @ questions.T
        sim_facts_to_questions = torch.mm(mb_valid_facts_normed, all_questions_gathered.t()) / self.temperature
        forward_labels = mb_valid_pos_indices + q_rank_offset

        # Optional post-similarity masking: per-row cap on the question key set.
        # Locals are always kept, positive is always kept, remote-non-pos columns are
        # uniformly sampled.
        if self.use_post_sim_masking and self.max_total_embeddings is not None:
            sim_facts_to_questions = self._apply_post_sim_mask(
                sim=sim_facts_to_questions,
                labels=forward_labels,
                local_offset=q_rank_offset,
                local_n=all_question_embeds.size(0),
                cap=self.max_total_embeddings,
            )
            with torch.no_grad():
                self.last_num_effective_candidates_per_query = (
                    torch.isfinite(sim_facts_to_questions).sum(dim=1).float().mean().item()
                )
        else:
            self.last_num_effective_candidates_per_query = float(sim_facts_to_questions.size(1))

        forward_logits = sim_facts_to_questions
        # Sum reduction + grad-slice divisor (see method docstring). Mean reduction
        # would divide by the full-pool valid count, which includes detached rows
        # from prior microbatches and would shrink the live-row gradient by
        # 1/gradient_accumulation_steps.
        forward_loss_sum = F.cross_entropy(forward_logits, forward_labels, reduction='sum')
        n_facts_grad = max(fact_grad_end - fact_grad_start, 1)
        forward_loss = forward_loss_sum / n_facts_grad

        # Inverse loss: questions @ facts.T
        if mb_question_embeds.size(0) == 0:
            # all_facts_gathered must stay in the backward graph so reduce_scatter fires
            # symmetrically on all ranks (not just those that have local questions).
            return forward_loss + all_facts_gathered.sum() * 0.0

        mb_questions_normed = F.normalize(mb_question_embeds, dim=-1)
        N_mb_q = mb_question_embeds.size(0)

        sim_questions_to_facts = torch.mm(mb_questions_normed, all_facts_gathered.t()) / self.temperature

        # Build question->fact mapping from fact->question mapping (vectorized).
        in_range = (mb_valid_pos_indices >= 0) & (mb_valid_pos_indices < N_mb_q)
        mb_question_to_fact_idx = torch.full((N_mb_q,), -1, dtype=torch.long, device=device)
        mb_question_to_fact_idx[mb_valid_pos_indices[in_range]] = fact_rank_offset + valid_local_indices[in_range]

        q_valid_mask = mb_question_to_fact_idx >= 0
        if q_valid_mask.any():
            inverse_logits_valid = sim_questions_to_facts[q_valid_mask]
            inverse_labels = mb_question_to_fact_idx[q_valid_mask]
            # Optional post-similarity masking on the inverse direction's fact key set.
            if self.use_post_sim_masking and self.max_total_embeddings is not None:
                inverse_logits_valid = self._apply_post_sim_mask(
                    sim=inverse_logits_valid,
                    labels=inverse_labels,
                    local_offset=fact_rank_offset,
                    local_n=all_fact_embeds.size(0),
                    cap=self.max_total_embeddings,
                )
            # Sum reduction + grad-slice divisor; see forward block above.
            inverse_loss_sum = F.cross_entropy(inverse_logits_valid, inverse_labels, reduction='sum')
            n_q_grad = max(q_grad_end - q_grad_start, 1)
            inverse_loss = inverse_loss_sum / n_q_grad
        else:
            assert not valid_mask.any(), (
                f"Inverse label mapping produced 0 labels but {V} valid facts exist. "
                f"This indicates a coordinate-system bug in the question→fact mapping."
            )
            # all_facts_gathered must stay in the backward graph so reduce_scatter fires
            # symmetrically on all ranks (not just those that have local questions).
            inverse_loss = sim_questions_to_facts.sum() * 0.0

        self.last_forward_loss = forward_loss.item()
        self.last_inverse_loss = inverse_loss.item()
        return (forward_loss + inverse_loss) / 2
