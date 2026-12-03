"""Custom trainer for LMLM pretraining.

Implements a two-phase training loop per gradient accumulation window:
  Phase 1 (no_grad): Forward all micro-batches, collect fact/question embeddings.
  Phase 2 (with grad): For each micro-batch, re-forward, compute the enabled
                        losses (NTP is optional via ``modeling.ntp_loss_enabled``;
                        the contrastive loss is gated by
                        ``modeling.contrastive.enabled``) and backward with
                        accumulated gradients.

Supports multi-GPU via accelerate, gradient clipping, checkpointing, and wandb logging.
"""

import gc
import math
import shutil
import time
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed
from loguru import logger
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
    get_scheduler, AutoModelForCausalLM,
)

from lmlm.dataset_base import SyncedDataLoader, BaseStreamingDataset
from lmlm.colmlm.config import LMLMConfig
from lmlm.colmlm.losses import InfoNCELoss, select_embeddings_with_limit
from lmlm.colmlm.retrieval_eval import compute_retrieval_metrics
from lmlm.training_common import (
    CheckpointMeta, ResumeMode,
    create_cooldown_scheduler,
    require_dataset_len,
    on_data_epoch_bump,
)


class RoleLoss(NamedTuple):
    """Detached per-role loss sum and the corresponding token count for later averaging."""
    loss_sum: float
    count: int


def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_str]


def _install_embeddings_only_forward(model: torch.nn.Module) -> None:
    """Patch a HF CausalLM's forward so it accepts ``embeddings_only=True``.

    When set, the wrapped forward calls ``self.model(...)`` (the transformer
    body, e.g. ``LlamaModel``) directly and returns its output, skipping the
    lm_head matmul and any loss / fused-CE branch installed on the head class
    (e.g. Liger's ``lce_forward``).

    The patch is applied **before** ``accelerator.prepare`` so that Accelerate
    wraps OUR forward with autocast + ConvertOutputsToFp32, and DDP wraps the
    whole thing. ``DDP.forward`` then calls our patched forward like normal --
    ``prepare_for_backward`` still fires, mixed precision is preserved, and no
    instance-level model unwrapping is needed at the call site.

    Idempotent: if already installed (marker attribute set), returns silently.
    """
    cls = type(model)
    if getattr(cls.forward, "_embeddings_only_installed", False):
        return
    original_forward = cls.forward

    def wrapped_forward(self, *args, embeddings_only: bool = False, **kwargs):
        if embeddings_only:
            # Strip kwargs that only make sense for the lm_head / loss branch
            # so the body call (e.g. LlamaModel.forward) doesn't see them.
            for k in (
                "labels",
                "shift_labels",
                "return_token_accuracy",
                "skip_logits",
                "logits_to_keep",
                "num_logits_to_keep",
            ):
                kwargs.pop(k, None)
            return self.model(*args, **kwargs)
        return original_forward(self, *args, **kwargs)

    wrapped_forward._embeddings_only_installed = True
    cls.forward = wrapped_forward


def _extract_embeddings_at_positions(
        hidden_states: torch.Tensor,
        batch_indices: torch.Tensor,
        seq_positions: torch.Tensor,
) -> torch.Tensor:
    """Extract hidden states at specific (batch, seq) positions.

    Args:
        hidden_states: [B, L, D]
        batch_indices: [N] which batch element
        seq_positions: [N] which sequence position

    Returns: [N, D] embeddings
    """
    if batch_indices.numel() == 0:
        return hidden_states.new_empty(0, hidden_states.size(-1))
    return hidden_states[batch_indices, seq_positions]


def _forward_text(
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        fact_batch_indices: torch.Tensor,
        fact_seq_positions: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
        return_token_accuracy: bool = False,
        embeddings_only: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
    """Forward pass on text.

    Supports both padded mode (attention_mask) and padding-free mode (position_ids).

    When ``embeddings_only`` is True, the LlamaModel body is called directly
    (DDP-unwrapped) and the lm_head + Liger lce branch are bypassed entirely.
    No logits, no loss; only the fact embeddings extracted from the post-norm
    last_hidden_state are returned. Callers must wrap this in
    ``accelerator.autocast()`` for bf16/fp16 mixed precision -- bypassing
    LlamaForCausalLM.forward also bypasses Accelerate's autocast wrapper that
    `prepare_model` installs there.

    When ``labels`` is provided AND ``embeddings_only`` is False AND the model
    has Liger's ``lce_forward`` patch installed AND ``model.training`` is True,
    the patched forward auto-routes through the fused linear+CE kernel:
    ``outputs.loss`` is the scalar NTP loss, ``outputs.logits`` is None, and
    the [B, L, V] logits tensor is never materialized.

    Otherwise the legacy path runs and ``outputs.logits`` is the full
    [B, L, V] tensor.

    Returns:
        (loss, token_accuracy, logits, fact_embeddings)
    """
    if embeddings_only:
        # SAFETY: the patched forward (installed by
        # ``_install_embeddings_only_forward``) routes this through DDP.forward
        # normally, so prepare_for_backward fires correctly. BUT under
        # ``find_unused_parameters=False`` (the default), DDP expects every
        # trainable param to receive a gradient in every backward -- if this
        # call is inside a graph that gets backpropped and lm_head is therefore
        # never touched, DDP will raise. Callers must EITHER wrap in
        # torch.no_grad() OR ensure DDP is configured with
        # find_unused_parameters=True.
        assert labels is None and not return_token_accuracy, (
            "embeddings_only=True is incompatible with labels/return_token_accuracy "
            "(those would require lm_head, which embeddings_only skips)."
        )
        forward_kwargs: dict = dict(
            input_ids=input_ids,
            embeddings_only=True,
        )
        if position_ids is not None:
            forward_kwargs["position_ids"] = position_ids
        if attention_mask is not None:
            forward_kwargs["attention_mask"] = attention_mask
        outputs = model(**forward_kwargs)
        last_hidden = outputs.last_hidden_state
        del outputs
        fact_embeds = _extract_embeddings_at_positions(
            last_hidden, fact_batch_indices, fact_seq_positions
        )
        return None, None, None, fact_embeds

    forward_kwargs: dict = dict(
        input_ids=input_ids,
        output_hidden_states=True,
    )
    if position_ids is not None:
        forward_kwargs["position_ids"] = position_ids
    if attention_mask is not None:
        forward_kwargs["attention_mask"] = attention_mask
    if labels is not None:
        forward_kwargs["labels"] = labels
    if return_token_accuracy:
        # Propagates through lce_forward's **kwargs into LigerForCausalLMLoss.
        forward_kwargs["return_token_accuracy"] = True

    outputs = model(**forward_kwargs)
    loss = getattr(outputs, "loss", None)
    logits = getattr(outputs, "logits", None)
    token_accuracy = getattr(outputs, "token_accuracy", None)
    last_hidden = outputs.hidden_states[-1]  # [B, L, D]
    del outputs  # Free all intermediate layer hidden states immediately

    fact_embeds = _extract_embeddings_at_positions(
        last_hidden, fact_batch_indices, fact_seq_positions
    )
    return loss, token_accuracy, logits, fact_embeds


def _forward_questions(
        model: torch.nn.Module,
        question_input_ids: torch.Tensor,
        question_fact_q_positions: torch.Tensor,
        question_attention_mask: torch.Tensor | None = None,
        question_position_ids: torch.Tensor | None = None,
        embeddings_only: bool = False,
) -> torch.Tensor:
    """Forward pass on questions, returning embeddings at <FACT-q> positions.

    Supports both padded mode (attention_mask, shape [N_q, L_q]) and
    padding-free mode (position_ids, shape [1, total_q_tokens]).

    When ``embeddings_only`` is True the LlamaModel body is called directly
    and the lm_head matmul + [B, L, V] logits tensor are skipped entirely.
    Callers must use this only under torch.no_grad() when running under DDP
    (see _forward_text docstring for the DDP-bypass rationale).

    Returns: [N_q, D] question embeddings
    """
    if question_input_ids.numel() == 0:
        return question_input_ids.new_empty(0, 0).float()

    if embeddings_only:
        forward_kwargs: dict = dict(
            input_ids=question_input_ids,
            embeddings_only=True,
        )
        if question_position_ids is not None:
            forward_kwargs["position_ids"] = question_position_ids
        if question_attention_mask is not None:
            forward_kwargs["attention_mask"] = question_attention_mask
        outputs = model(**forward_kwargs)
        last_hidden = outputs.last_hidden_state
        del outputs
    else:
        forward_kwargs: dict = dict(
            input_ids=question_input_ids,
            output_hidden_states=True,
        )
        if question_position_ids is not None:
            forward_kwargs["position_ids"] = question_position_ids
        if question_attention_mask is not None:
            forward_kwargs["attention_mask"] = question_attention_mask

        outputs = model(**forward_kwargs)
        last_hidden = outputs.hidden_states[-1]
        del outputs  # Free all intermediate layer hidden states immediately

    if question_position_ids is not None:
        # Padding-free: last_hidden is [1, total_q_tokens, D], positions are flat indices
        batch_indices = torch.zeros_like(question_fact_q_positions)
    else:
        # Padded: last_hidden is [N_q, L_q, D], positions are per-row
        batch_indices = torch.arange(question_input_ids.size(0), device=question_input_ids.device)

    return _extract_embeddings_at_positions(last_hidden, batch_indices, question_fact_q_positions)


def _compute_ntp_losses_and_metrics(
        logits: torch.Tensor,
        labels: torch.Tensor,
        input_ids: torch.Tensor,
        pad_token_id: int,
        fact_start_label_mask: torch.Tensor,
        answer_content_mask: torch.Tensor,
        rest_mask: torch.Tensor,
) -> dict:
    """Compute NTP loss and per-role metrics in a single pass.

    Computes per-token cross entropy once with reduction='none', then uses
    masks to extract role-specific losses.  For untrained positions
    (answer_content), input_ids are used as the targets instead of labels.

    Returned dict keys:
        ntp_loss          – mean CE over trained tokens (differentiable)
        token_accuracy    – float
        num_trainable_tokens – int  (tokens with labels != -100, i.e. trained)
        num_context_tokens   – int  (trainable + answer tokens, i.e. non-padding)
        Per-role keys (RoleLoss with raw loss_sum and count):
            fact_start, answer_content, rest,
            static_ppl, normalized_ppl
    """
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    shift_input_ids = input_ids[..., 1:].contiguous()

    flat_logits = shift_logits.view(-1, shift_logits.size(-1))
    flat_labels = shift_labels.view(-1)
    flat_input_ids = shift_input_ids.view(-1)

    valid_mask = flat_labels != -100
    num_trainable_tokens = int(valid_mask.sum().item())  # 1 sync — needed for early-exit branch

    zero = torch.tensor(0.0, device=logits.device)

    if num_trainable_tokens == 0:
        padding_mask_0 = (flat_input_ids == pad_token_id) & (flat_labels == -100)
        empty = RoleLoss(0.0, 0)
        return {
            "ntp_loss": zero,
            "token_accuracy": 0.0,
            "num_trainable_tokens": 0,
            "num_context_tokens": int((~padding_mask_0).sum().item()),
            "fact_start": empty,
            "answer_content": empty,
            "rest": empty,
            "static_ppl": empty,
            "normalized_ppl": empty,
        }

    # Compute per-token CE once against input_ids (covers both trained and
    # untrained positions).  For trained positions labels == input_ids, so
    # this is identical to using labels as the target.
    all_per_token_ce = F.cross_entropy(flat_logits, flat_input_ids, reduction="none")

    with torch.no_grad():
        preds = flat_logits.argmax(dim=-1)
        # accuracy measured against labels; on trained positions labels==input_ids.
        per_token_correct = (preds == flat_labels).to(all_per_token_ce.dtype)

    return _aggregate_role_metrics_from_ce(
        all_per_token_ce, per_token_correct,
        flat_labels, flat_input_ids, valid_mask, num_trainable_tokens, pad_token_id,
        fact_start_label_mask, answer_content_mask, rest_mask,
    )


def _aggregate_role_metrics_from_ce(
        all_per_token_ce: torch.Tensor,
        per_token_correct: torch.Tensor,
        flat_labels: torch.Tensor,
        flat_input_ids: torch.Tensor,
        valid_mask: torch.Tensor,
        num_trainable_tokens: int,
        pad_token_id: int,
        fact_start_label_mask: torch.Tensor,
        answer_content_mask: torch.Tensor,
        rest_mask: torch.Tensor,
) -> dict:
    """Shared per-role aggregation from a precomputed per-token CE vector.

    ``all_per_token_ce`` is CE vs ``input_ids`` at every (shifted) position;
    ``per_token_correct`` is a 0/1 vector of (argmax == labels). Both are
    ``[N]`` flat over the shifted sequence — never an ``[N, V]`` matrix. This
    is the single source of truth for the role decomposition used by the
    materialized-logits path AND the Liger fused-CE path.
    """
    # ntp_loss: mean over trained positions — retains grad for backprop.
    ntp_loss = all_per_token_ce[valid_mask].mean()

    cd = all_per_token_ce.detach()

    # Pre-compute flat masks on GPU (no sync yet)
    padding_mask = (flat_input_ids == pad_token_id) & (flat_labels == -100)
    fstart_m = fact_start_label_mask[..., :-1].contiguous().view(-1).bool()
    ac_m = answer_content_mask[..., 1:].contiguous().view(-1).bool()
    rest_m = rest_mask[..., 1:].contiguous().view(-1).bool()

    # n_correct over trained positions (mask the per-token correctness vector).
    n_correct = (per_token_correct * valid_mask.to(per_token_correct.dtype)).sum()

    # Pack all remaining metrics into one tensor — single sync via tolist()
    # Order: n_context, n_correct, [cnt, loss] x3 roles, norm_ppl_sum
    metrics_t = torch.stack([
        (~padding_mask).long().sum(),
        n_correct.float(),
        fstart_m.long().sum(), (cd * fstart_m).sum(),
        ac_m.long().sum(), (cd * ac_m).sum(),
        rest_m.long().sum(), (cd * rest_m).sum(),
        (cd * valid_mask).sum(),
    ])
    (num_context_tokens, n_correct_f,
     fs_cnt, fs_loss, ac_cnt, ac_loss,
     rest_cnt, rest_loss,
     norm_ppl_sum) = metrics_t.tolist()  # ONE sync for all metrics

    token_accuracy = n_correct_f / num_trainable_tokens
    static_num = int(rest_cnt)

    return {
        "ntp_loss": ntp_loss,
        "token_accuracy": token_accuracy,
        "num_trainable_tokens": num_trainable_tokens,
        "num_context_tokens": int(num_context_tokens),
        "fact_start": RoleLoss(fs_loss, int(fs_cnt)),
        "answer_content": RoleLoss(ac_loss, int(ac_cnt)),
        "rest": RoleLoss(rest_loss, int(rest_cnt)),
        "static_ppl": RoleLoss(rest_loss, static_num),
        "normalized_ppl": RoleLoss(norm_ppl_sum, static_num),
    }


def _compute_ntp_losses_and_metrics_fused(
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        labels: torch.Tensor,
        input_ids: torch.Tensor,
        pad_token_id: int,
        fact_start_label_mask: torch.Tensor,
        answer_content_mask: torch.Tensor,
        rest_mask: torch.Tensor,
        lm_head_bias: torch.Tensor | None = None,
) -> dict:
    """Per-role NTP metrics WITHOUT materializing the [N, V] logits matrix.

    Same contract as ``_compute_ntp_losses_and_metrics`` but takes the post-norm
    ``hidden_states`` + ``lm_head`` weight and uses Liger's fused linear+CE kernel
    with ``reduction='none'`` to get the per-token CE vector directly (the kernel
    chunks over the vocab internally, so the full logits tensor never exists).
    A single fused call with ``return_token_accuracy=True`` also yields the
    per-token argmax-correctness vector (accuracy is measured against
    ``input_ids``; on trained positions labels == input_ids, and we mask to the
    valid set afterward, so this matches the materialized path exactly).
    """
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    shift_labels = labels[..., 1:].contiguous()
    shift_input_ids = input_ids[..., 1:].contiguous()
    # hidden_states aligns with logits positions; drop the last like shift_logits.
    shift_hidden = hidden_states[..., :-1, :].contiguous()

    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_labels = shift_labels.view(-1)
    flat_input_ids = shift_input_ids.view(-1)

    valid_mask = flat_labels != -100
    num_trainable_tokens = int(valid_mask.sum().item())  # 1 sync — early-exit branch

    if num_trainable_tokens == 0:
        padding_mask_0 = (flat_input_ids == pad_token_id) & (flat_labels == -100)
        empty = RoleLoss(0.0, 0)
        return {
            "ntp_loss": torch.zeros((), device=hidden_states.device),
            "token_accuracy": 0.0,
            "num_trainable_tokens": 0,
            "num_context_tokens": int((~padding_mask_0).sum().item()),
            "fact_start": empty, "answer_content": empty, "rest": empty,
            "static_ppl": empty, "normalized_ppl": empty,
        }

    # CE vs input_ids over ALL positions (ignore_index=-1 never matches), plus
    # the per-token correctness vector — one fused call, no [N, V] tensor.
    out = liger_fused_linear_cross_entropy(
        flat_hidden, lm_head_weight, flat_input_ids,
        bias=lm_head_bias, ignore_index=-1, reduction="none",
        return_token_accuracy=True,
    )
    all_per_token_ce = out.loss                # [N] fp32
    per_token_correct = out.token_accuracy     # [N] 0/1 (argmax == input_ids)

    return _aggregate_role_metrics_from_ce(
        all_per_token_ce, per_token_correct,
        flat_labels, flat_input_ids, valid_mask, num_trainable_tokens, pad_token_id,
        fact_start_label_mask, answer_content_mask, rest_mask,
    )


def _empty_ntp_result(
        device: torch.device,
        num_trainable_tokens: int,
        num_context_tokens: int,
) -> dict[str, object]:
    """Return an empty NTP-result payload with a fresh zero tensor.

    Used by the NTP-disabled branch of ``_train_accumulation_window`` so the
    downstream aggregation loop is unchanged. Returns a fresh zero tensor on
    each call so in-place scaling (``ntp_loss *= ...``) does not alias a
    shared tensor across microbatches.

    The key set matches the ``num_trainable_tokens == 0`` branch of
    ``_compute_ntp_losses_and_metrics``.
    """
    empty = RoleLoss(0.0, 0)
    return {
        "ntp_loss": torch.zeros((), device=device),
        "token_accuracy": 0.0,
        "num_trainable_tokens": num_trainable_tokens,
        "num_context_tokens": num_context_tokens,
        "fact_start": empty,
        "answer_content": empty,
        "rest": empty,
        "static_ppl": empty,
        "normalized_ppl": empty,
    }


def _all_gather_object_lists(
        local_list: list,
        world_size: int,
) -> list[list]:
    """All-gather a per-rank Python list of picklable objects.

    Returns a list of length ``world_size`` where index ``r`` is the list
    contributed by rank ``r``. When ``world_size == 1`` (or distributed is
    not initialized) returns ``[local_list]`` unchanged.
    """
    if world_size <= 1 or not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
    ):
        return [local_list]
    gathered: list[list] = [None] * world_size  # type: ignore[list-item]
    torch.distributed.all_gather_object(gathered, local_list)
    return gathered


class LMLMTrainer:
    """Custom training loop for LMLM pretraining."""

    def __init__(
            self,
            config: LMLMConfig,
            model: AutoModelForCausalLM,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            train_dataloader: DataLoader,
            eval_dataloader: Optional[DataLoader],
            accelerator: Accelerator,
            fact_start_id: int,
            fact_end_id: int,
            fact_q_id: int,
            resume_meta: CheckpointMeta | None = None,
            train_dataset: BaseStreamingDataset | None = None,
            data_resume_result: dict | None = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self._train_dataset = train_dataset
        self.fact_start_id = fact_start_id
        self.fact_end_id = fact_end_id
        self.fact_q_id = fact_q_id
        self.accelerator = accelerator
        self.padding_free = config.training.padding_free_packing
        self.eval_padding_free = config.training.eval_padding_free_packing

        set_seed(config.training.seed)

        # Contrastive loss module (persistent, with distributed settings)
        self.contrastive_loss_fn: Optional[InfoNCELoss] = None
        self.contrastive_max_embeddings: Optional[int] = None
        self.contrastive_use_post_sim_masking: bool = False
        if config.modeling.contrastive.enabled:
            self.contrastive_max_embeddings = config.modeling.contrastive.max_embeddings
            self.contrastive_use_post_sim_masking = config.modeling.contrastive.use_post_sim_masking
            self.contrastive_loss_fn = InfoNCELoss(
                temperature=config.modeling.contrastive.temperature,
                rank=accelerator.process_index,
                world_size=accelerator.num_processes,
                max_total_embeddings=self.contrastive_max_embeddings,
                use_post_sim_masking=self.contrastive_use_post_sim_masking,
            )

        # Optimizer
        optimizer = self._create_optimizer(model)

        # LR scheduler
        num_update_steps = self._estimate_num_update_steps(train_dataloader)

        # For cooldown, use the cooldown scheduler instead.
        # Config values are already resolved by apply_cooldown_config in main().
        # The cooldown scheduler is a fresh scheduler that spans exactly
        # cooldown.steps steps (starting from its own step 0), independent
        # of the restored ``global_step`` from the base checkpoint.
        if config.resume.mode == ResumeMode.COOLDOWN and config.cooldown is not None:
            lr_scheduler = create_cooldown_scheduler(
                optimizer=optimizer,
                cooldown=config.cooldown,
                num_training_steps=config.cooldown.steps,
                initial_lr=config.cooldown.learning_rate,
                final_lr=config.cooldown.final_learning_rate,
            )
        else:
            lr_scheduler = get_scheduler(
                name=config.optimizer.lr_scheduler_type,
                optimizer=optimizer,
                num_warmup_steps=self._get_warmup_steps(num_update_steps),
                num_training_steps=num_update_steps,
                scheduler_specific_kwargs=config.optimizer.lr_scheduler_kwargs,
            )

        # Install the embeddings_only forward patch BEFORE accelerator.prepare
        # so the autocast + DDP wrappers see our patched forward. Lets us pass
        # ``embeddings_only=True`` at call sites to skip lm_head + lce while
        # keeping DDP, autocast, and ConvertOutputsToFp32 intact.
        _install_embeddings_only_forward(model)

        # Prepare with accelerator
        self.model, self.optimizer, self.train_dataloader = (
            self.accelerator.prepare(model, optimizer, train_dataloader)
        )

        # Optionally undo Accelerate's `convert_outputs_to_fp32` wrapper that
        # `prepare_model` installs around `forward` under bf16/fp16 mixed
        # precision (accelerate/accelerator.py:1807-1818). The wrapper calls
        # `.float()` on every output tensor (e.g. logits) before returning --
        # for this trainer that allocates a `[B, S, V]` fp32 buffer (~24 GiB at
        # bs=32, seq=4096, V≈49k) that we never use: Liger's fused CE
        # accumulates in fp32 internally, and `_compute_ntp_losses_and_metrics`
        # is numerically fine running `F.cross_entropy` on bf16 logits. The
        # underlying `autocast_context(forward)` is preserved -- we only strip
        # the outer `ConvertOutputsToFp32` shell.
        if config.training.disable_accelerate_output_upcast:
            self._disable_accelerate_output_upcast(self.model)
            if self.accelerator.is_main_process:
                logger.info("Disabled Accelerate output fp32 upcast: True")
        # Don't pass lr_scheduler to accelerator.prepare(): AcceleratedScheduler
        # steps the underlying scheduler num_processes times per .step() call
        # (when split_batches=False), which breaks our manual stepping logic.
        self.lr_scheduler = lr_scheduler
        self.eval_dataloader = (
            self.accelerator.prepare(eval_dataloader) if eval_dataloader is not None else None
        )

        if self._freeze_base_model:
            # Backbone is frozen; keep it in eval() mode so dropout is disabled and
            # activations are deterministic across the phase-1 no-grad collection
            # forward and the phase-2 grad forward. `.eval()` propagates through the
            # DDP wrapper correctly (nn.Module.eval() recurses into submodules,
            # including DistributedDataParallel.module). This is never undone —
            # subsequent .train() calls are guarded by self._freeze_base_model.
            self.model.eval()

        # Wrap dataloaders with SyncedDataLoader for multi-GPU to prevent deadlocks
        if self.accelerator.num_processes > 1:
            self.train_dataloader = SyncedDataLoader(self.train_dataloader, self.accelerator)
        if self.accelerator.num_processes > 1 and self.eval_dataloader is not None:
            self.eval_dataloader = SyncedDataLoader(self.eval_dataloader, self.accelerator)

        self.global_step = 0
        self.num_update_steps = num_update_steps
        self._total_samples_consumed = 0
        self._epoch_samples_consumed = 0
        self._current_epoch = 0

        # Per-rank epoch length (threshold for count-based epoch bump).
        # Requires count_num_samples=True on the training dataset.
        self._samples_per_epoch_per_rank: int | None = None
        if self._train_dataset is not None:
            total = require_dataset_len(self._train_dataset)
            self._samples_per_epoch_per_rank = max(
                1, total // max(1, self.accelerator.num_processes),
            )
            logger.info(
                f"Count-based epoch tracking: threshold = "
                f"{self._samples_per_epoch_per_rank} samples/rank/epoch "
                f"(total={total}, world_size={self.accelerator.num_processes})"
            )

        # Restore training state if resuming.
        # COOLDOWN behaves like CONTINUE (optimizer state and global_step are
        # preserved from the base checkpoint) except that the LR scheduler has
        # already been replaced above with the cooldown scheduler, so we skip
        # loading scheduler state from disk.
        self._resume_meta = resume_meta
        if resume_meta is not None and config.resume.mode in (
                ResumeMode.CONTINUE, ResumeMode.COOLDOWN,
        ):
            self._restore_training_state(
                resume_meta, data_resume_result,
                load_lr_scheduler=config.resume.mode == ResumeMode.CONTINUE,
            )

    @property
    def _freeze_base_model(self) -> bool:
        return self.config.modeling.model.freeze_base_model

    def _restore_training_state(
        self,
        meta: "CheckpointMeta",
        data_resume_result: dict | None = None,
            load_lr_scheduler: bool = True,
    ) -> None:
        """Restore optimizer, scheduler, and step from checkpoint.

        ``data_resume_result`` is the return value of
        ``apply_data_resume_state`` (called in ``train.py`` before the
        trainer is constructed).  When provided, its ``epoch`` and
        ``epoch_samples`` reflect the effective starting state -- in
        particular the all-shards-exhausted branch, which advances to a
        fresh epoch and resets ``epoch_samples`` to 0.  Using it avoids
        a desync where ``_current_epoch`` would lead
        ``dataset._gen_epoch`` by 1 for the rest of the run.

        When ``load_lr_scheduler`` is False (cooldown mode), the optimizer
        and ``global_step`` are still restored, but the LR scheduler state
        is left at its freshly-initialised cooldown schedule.
        """
        ckpt_path = self.config.resume.checkpoint_path
        state_path = ckpt_path / "training_state.pt"
        if not state_path.exists():
            raise FileNotFoundError(
                f"training_state.pt not found in {ckpt_path}. "
                f"Cannot resume training without optimizer/scheduler state."
            )

        state = torch.load(state_path, map_location="cpu")
        self.optimizer.load_state_dict(state["optimizer"])
        if load_lr_scheduler:
            self.lr_scheduler.load_state_dict(state["lr_scheduler"])
        else:
            # Cooldown path: the freshly-constructed cooldown scheduler must
            # start at step 0 so that its internal decay is indexed from 0 to
            # ``cooldown.steps``, independent of the restored ``global_step``.
            assert self.lr_scheduler._step_count <= 1, (
                f"Cooldown scheduler should start at step 0 (got "
                f"_step_count={self.lr_scheduler._step_count}). The base "
                f"checkpoint's scheduler state must not be loaded in cooldown."
            )
        self.global_step = state["global_step"]

        # Restore sample counters from data state if available
        if meta.data_state is not None:
            total = meta.data_state.get("total_samples_consumed", 0)
            self._total_samples_consumed = total // self.accelerator.num_processes
            # Prefer the effective epoch_samples returned by
            # apply_data_resume_state (0 when the full epoch was consumed)
            # over the raw checkpoint value.
            if data_resume_result is not None:
                epoch_total = data_resume_result["epoch_samples"]
            else:
                epoch_total = meta.data_state.get(
                    "epoch_samples_consumed", total
                )
            self._epoch_samples_consumed = epoch_total // max(
                1, self.accelerator.num_processes
            )
            # Source of truth: the dataset's _gen_epoch, which
            # apply_data_resume_state (in train.py, pre-__init__) may have
            # advanced past meta.data_state["epoch"] in the all-shards-
            # exhausted branch. Falls back to the saved value when the
            # dataset is not available.
            if self._train_dataset is not None:
                self._current_epoch = self._train_dataset._gen_epoch
            else:
                self._current_epoch = meta.data_state.get("epoch", 0)

        logger.info(
            f"Restored training state from {ckpt_path}: "
            f"global_step={self.global_step}"
        )

    @staticmethod
    def _disable_accelerate_output_upcast(model: torch.nn.Module) -> None:
        """Strip Accelerate's `ConvertOutputsToFp32` shell from `model.forward`.

        After `Accelerator.prepare_model` runs under bf16/fp16 mixed precision,
        `model.forward` is the function returned by
        `accelerate.utils.operations.convert_outputs_to_fp32(autocast_context(orig_forward))`.
        That function has a `__wrapped__` attribute set to a
        `ConvertOutputsToFp32` instance whose `.model_forward` is the
        autocast-only callable. Reinstall that callable as `model.forward`
        (preserving `MethodType` binding if the original was bound) so the
        autocast wrapper still runs but `.float()` is no longer applied to
        outputs.

        Multi-GPU: under DDP, `prepare_model` wraps the BASE model's forward
        (accelerator.py:1807-1818) BEFORE wrapping the whole thing in
        `DistributedDataParallel` (accelerator.py:1881). So on a DDP-wrapped
        model, `model.forward` is `DDP.forward` (no `__wrapped__`), while the
        `ConvertOutputsToFp32` shell lives on `model.module.forward`. We unwrap
        to `.module` first so the strip lands on the right object; `DDP.forward`
        keeps calling `self.module(...)` so autocast/`prepare_for_backward` are
        unaffected -- only the redundant `.float()` of outputs is removed.

        Validated against accelerate==1.13.0
        (accelerator.py:1807-1818, operations.py:794-828).
        """
        from types import MethodType

        # On a DDP-wrapped model the fp32-upcast shell is on `.module.forward`,
        # not on the DDP wrapper's own forward. Operate on the inner module.
        if isinstance(model, torch.nn.parallel.DistributedDataParallel):
            model = model.module

        forward = model.forward
        if isinstance(forward, MethodType):
            # `__func__` path in accelerator.py:1815-1818.
            underlying = forward.__func__
            wrapped = getattr(underlying, "__wrapped__", None)
            if wrapped is None or not hasattr(wrapped, "model_forward"):
                raise RuntimeError(
                    "Expected `model.forward.__func__.__wrapped__` to be a "
                    "`ConvertOutputsToFp32` instance installed by "
                    "Accelerator.prepare_model; got "
                    f"{type(wrapped).__name__}. The Accelerate internals may "
                    "have changed; re-verify against the installed version."
                )
            model.forward = MethodType(wrapped.model_forward, model)
        else:
            # Non-`__func__` path in accelerator.py:1811-1813.
            wrapped = getattr(forward, "__wrapped__", None)
            if wrapped is None or not hasattr(wrapped, "model_forward"):
                raise RuntimeError(
                    "Expected `model.forward.__wrapped__` to be a "
                    "`ConvertOutputsToFp32` instance installed by "
                    "Accelerator.prepare_model; got "
                    f"{type(wrapped).__name__}. The Accelerate internals may "
                    "have changed; re-verify against the installed version."
                )
            model.forward = wrapped.model_forward

    def _create_optimizer(self, model: torch.nn.Module) -> AdamW:
        cfg = self.config.optimizer
        no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
        all_named_params = list(model.named_parameters())
        # Filter out frozen parameters so AdamW does not allocate state for them.
        trainable_named_params = [(n, p) for n, p in all_named_params if p.requires_grad]
        param_groups = [
            {
                "params": [p for n, p in trainable_named_params if not any(nd in n for nd in no_decay)],
                "weight_decay": cfg.weight_decay,
            },
            {
                "params": [p for n, p in trainable_named_params if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        # Honor cfg.optim: ADAMW_TORCH_FUSED -> pass fused=True to PyTorch's AdamW
        # (uses a single fused CUDA kernel for the parameter update step).
        from transformers.training_args import OptimizerNames
        use_fused = cfg.optim == OptimizerNames.ADAMW_TORCH_FUSED
        return AdamW(
            param_groups,
            lr=cfg.learning_rate,
            betas=(cfg.adam_beta1, cfg.adam_beta2),
            eps=cfg.adam_epsilon,
            fused=use_fused,
        )

    def _estimate_num_update_steps(self, train_dataloader: DataLoader) -> int:
        cfg = self.config.training
        if cfg.max_steps > 0:
            return cfg.max_steps
        if cfg.num_train_epochs is not None:
            try:
                num_samples = len(train_dataloader.dataset)  # type: ignore[arg-type]
                steps_per_epoch = math.ceil(
                    num_samples / (cfg.per_device_train_batch_size * cfg.gradient_accumulation_steps)
                )
                return steps_per_epoch * cfg.num_train_epochs
            except TypeError:
                raise ValueError(
                    "Cannot determine dataset size for streaming dataset. "
                    "Please set max_steps > 0 in training config."
                )
        raise ValueError(
            "Cannot determine number of training steps. "
            "Please set max_steps > 0 or num_train_epochs in training config."
        )

    def _get_warmup_steps(self, num_update_steps: int) -> int:
        cfg = self.config.optimizer
        if cfg.warmup_steps is not None:
            return cfg.warmup_steps
        return int(num_update_steps * cfg.warmup_ratio)

    def train(self) -> None:
        """Main training loop."""
        logger.info(f"Starting LMLM training for {self.num_update_steps} update steps")
        if self.global_step > 0:
            logger.info(f"  Resuming from step {self.global_step}")
        logger.info(f"  Gradient accumulation steps: {self.config.training.gradient_accumulation_steps}")
        logger.info(f"  NTP loss enabled: {self.config.modeling.ntp_loss_enabled}")
        logger.info(f"  Liger fused CE: {self.config.training.use_liger_fused_ce}")
        logger.info(f"  Per-role metrics interval: {self.config.training.per_role_metrics_interval}")
        logger.info(f"  Contrastive loss enabled: {self.config.modeling.contrastive.enabled}")
        if self.config.modeling.contrastive.enabled:
            logger.info(f"  Contrastive questions_no_grad: {self.config.modeling.contrastive.questions_no_grad}")
        logger.info(f"  Freeze base model: {self.config.modeling.model.freeze_base_model}")

        if not self._freeze_base_model:
            self.model.train()
        cfg = self.config
        grad_accum_steps = cfg.training.gradient_accumulation_steps
        max_steps = cfg.training.max_steps if cfg.training.max_steps > 0 else float("inf")
        if cfg.training.max_train_documents is not None and cfg.training.max_train_documents <= 0:
            raise ValueError("max_train_documents must be positive")

        accumulated_metrics = self._empty_metrics()
        micro_step_in_accum = 0
        total_samples_seen = 0
        total_trainable_tokens_seen = 0
        total_context_tokens_seen = 0
        total_facts_seen = 0
        interval_start_time = time.time()
        interval_context_tokens = 0
        _just_evaluated = False

        # Collect micro-batch data for two-phase contrastive computation
        microbatch_buffer: list[dict] = []

        # DataLoader timing instrumentation
        total_dataloader_wait_time = 0.0
        total_compute_time = 0.0
        batch_wait_start = time.time()

        train_pbar = tqdm(
            total=self.num_update_steps,
            initial=self.global_step,
            desc="Training",
            disable=not self.accelerator.is_main_process,
            dynamic_ncols=True,
        )

        # Eval on start if requested
        if cfg.training.eval_on_start and self.eval_dataloader is not None:
            self._evaluate()
            self._dispatch_extra_evals()
            if not self._freeze_base_model:
                self.model.train()
            _just_evaluated = True

        while self.global_step < max_steps:
            for batch in self.train_dataloader:
                # Measure DataLoader wait time
                batch_wait_end = time.time()
                total_dataloader_wait_time += (batch_wait_end - batch_wait_start)
                compute_start = time.time()
                if self.global_step >= max_steps:
                    break

                if _just_evaluated:
                    gc.collect()
                    torch.cuda.empty_cache()
                    _just_evaluated = False

                microbatch_buffer.append(batch)
                micro_step_in_accum += 1
                if self.padding_free and "position_ids" in batch:
                    batch_samples = int((batch["position_ids"] == 0).sum().item())
                else:
                    batch_samples = batch["input_ids"].size(0)
                total_samples_seen += batch_samples
                self._total_samples_consumed += batch_samples
                self._epoch_samples_consumed += batch_samples

                # Count-based epoch boundary.  Atomic bump-and-reset so
                # ``_epoch_samples_consumed`` always represents samples
                # consumed within ``_current_epoch`` -- required for
                # shuffle-seed-correct exhausted-shard computation.
                threshold = self._samples_per_epoch_per_rank
                if threshold is not None:
                    bumped = False
                    while self._epoch_samples_consumed >= threshold:
                        self._current_epoch += 1
                        self._epoch_samples_consumed -= threshold
                        bumped = True
                    if bumped:
                        on_data_epoch_bump(
                            self._train_dataset, self._current_epoch,
                        )

                if micro_step_in_accum < grad_accum_steps:
                    continue

                # === Full gradient accumulation window ===
                step_metrics = self._train_accumulation_window(microbatch_buffer)
                self._accumulate_metrics(accumulated_metrics, step_metrics)
                total_trainable_tokens_seen += step_metrics["num_trainable_tokens"]
                total_context_tokens_seen += step_metrics["num_context_tokens"]
                total_facts_seen += step_metrics["num_facts"]
                interval_context_tokens += step_metrics["num_context_tokens"]

                microbatch_buffer = []
                micro_step_in_accum = 0
                self.global_step += 1
                train_pbar.update(1)

                # Measure compute time for this step
                compute_end = time.time()
                total_compute_time += (compute_end - compute_start)

                # Logging
                should_log = (self.global_step % cfg.training.logging_steps == 0) or (
                        cfg.training.logging_first_step and self.global_step == 1
                )
                if should_log:
                    interval_elapsed = time.time() - interval_start_time
                    # Compute DataLoader efficiency metrics
                    total_time = total_dataloader_wait_time + total_compute_time
                    dataloader_wait_pct = (total_dataloader_wait_time / total_time * 100) if total_time > 0 else 0.0
                    compute_pct = (total_compute_time / total_time * 100) if total_time > 0 else 0.0
                    
                    self._log_metrics(
                        accumulated_metrics.copy(), interval_elapsed, interval_context_tokens,
                        total_trainable_tokens_seen, total_context_tokens_seen, total_facts_seen,
                        dataloader_wait_pct, compute_pct,
                    )
                    accumulated_metrics = self._empty_metrics()
                    interval_start_time = time.time()
                    interval_context_tokens = 0
                    # Reset timing counters
                    total_dataloader_wait_time = 0.0
                    total_compute_time = 0.0


                # Eval
                if (
                        cfg.training.eval_strategy == "steps"
                        and cfg.training.eval_steps is not None
                        and self.global_step % cfg.training.eval_steps == 0
                        and self.eval_dataloader is not None
                ):
                    gc.collect()
                    torch.cuda.empty_cache()
                    self._evaluate()
                    self._dispatch_extra_evals()
                    if not self._freeze_base_model:
                        self.model.train()
                    _just_evaluated = True

                # Checkpointing
                if (
                        cfg.training.save_strategy == "steps"
                        and self.global_step % cfg.training.save_steps == 0
                ):
                    self._save_checkpoint()

                # Permanent checkpointing
                perm_cfg = cfg.permanent_checkpoints
                if (
                        perm_cfg.save_steps > 0
                        and self.global_step > 0
                        and self.global_step % perm_cfg.save_steps == 0
                ):
                    self._save_permanent_checkpoint()

                # Start timing next DataLoader wait
                if cfg.training.max_train_documents is not None:
                    consumed = torch.tensor(
                        self._total_samples_consumed, device=self.accelerator.device,
                        dtype=torch.long,
                    )
                    consumed = self.accelerator.reduce(consumed, reduction="sum")
                    if consumed.item() >= cfg.training.max_train_documents:
                        logger.info(
                            f"Source-document budget reached: {consumed.item()} / "
                            f"{cfg.training.max_train_documents}; stopping at step {self.global_step}"
                        )
                        max_steps = self.global_step
                batch_wait_start = time.time()

        train_pbar.close()

        # Final save
        self._save_checkpoint()
        logger.info(f"Training complete. Global step: {self.global_step}")

    def _forward_text_from_mb(
            self,
            mb: dict,
            with_labels: bool = False,
            return_token_accuracy: bool = False,
            embeddings_only: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Forward pass on context text from a microbatch dict.

        When ``with_labels=True``, passes ``mb["labels"]`` to the model so the
        Liger lce_forward patch (when installed and the model is training) takes
        its fused linear+CE branch and returns ``loss`` directly without
        materializing the [B, L, V] logits tensor.

        When ``embeddings_only=True``, bypasses the lm_head + lce_forward entirely
        by calling the LlamaModel body directly. Saves the [B, L, V] tensor and
        the lm_head matmul. Must be called under ``torch.no_grad()`` when running
        under DDP (caller's responsibility). Wraps the call in
        ``self.accelerator.autocast()`` so bf16/fp16 mixed precision is preserved
        (bypassing the outer ``model.forward`` also bypasses Accelerate's
        autocast wrapper).

        Returns:
            (loss, token_accuracy, logits, fact_embeddings).
        """
        fwd_kwargs: dict = {}
        if self.padding_free and "position_ids" in mb:
            fwd_kwargs["position_ids"] = mb["position_ids"]
        else:
            fwd_kwargs["attention_mask"] = mb["attention_mask"]
        if with_labels:
            fwd_kwargs["labels"] = mb["labels"]
        if return_token_accuracy:
            fwd_kwargs["return_token_accuracy"] = True
        if embeddings_only:
            fwd_kwargs["embeddings_only"] = True
            autocast_ctx = self.accelerator.autocast()
        else:
            autocast_ctx = nullcontext()

        with autocast_ctx:
            loss, token_acc, logits, fact_embeds = _forward_text(
                self.model, mb["input_ids"],
                mb["fact_batch_indices"], mb["fact_seq_positions"],
                **fwd_kwargs,
            )
        return loss, token_acc, logits, fact_embeds

    def _lm_head_params(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (lm_head.weight, lm_head.bias|None) from the unwrapped model."""
        head = self.accelerator.unwrap_model(self.model).get_output_embeddings()
        return head.weight, getattr(head, "bias", None)

    def _body_hidden_from_mb(self, mb: dict, padding_free: bool | None = None) -> torch.Tensor:
        """Body-only forward returning the FULL post-norm hidden state [B, L, D].

        Calls the LlamaModel body via ``embeddings_only=True`` (skips lm_head +
        lce), wrapped in autocast like the other body-only paths. Must be called
        under ``torch.no_grad()`` by the caller. Used by the no-grad per-role /
        eval metric paths, which then run Liger fused CE on this hidden state so
        the [B, L, V] logits matrix never materializes. ``padding_free`` selects
        position_ids vs attention_mask (defaults to the training setting; eval
        passes ``self.eval_padding_free``).
        """
        if padding_free is None:
            padding_free = self.padding_free
        unwrapped = self.accelerator.unwrap_model(self.model)
        fwd_kwargs: dict = dict(input_ids=mb["input_ids"], embeddings_only=True)
        if padding_free and "position_ids" in mb:
            fwd_kwargs["position_ids"] = mb["position_ids"]
        elif "attention_mask" in mb:
            fwd_kwargs["attention_mask"] = mb["attention_mask"]
        with self.accelerator.autocast():
            outputs = unwrapped(**fwd_kwargs)
        return outputs.last_hidden_state

    def _forward_questions_from_mb(
            self,
            mb: dict,
            prefix: str,
            embeddings_only: bool = False,
    ) -> torch.Tensor | None:
        """Forward pass on questions from a microbatch dict.

        When ``embeddings_only=True``, bypasses the lm_head + lce_forward entirely
        by calling the LlamaModel body directly. Saves the [B, L, V] tensor and
        the lm_head matmul. Must be called under ``torch.no_grad()`` when running
        under DDP (caller's responsibility -- see ``_forward_text`` docstring).
        Wraps the call in ``self.accelerator.autocast()`` so mixed precision is
        preserved.

        Args:
            mb: Microbatch dict.
            prefix: ``"question"``.

        Returns:
            [N_q, D] embeddings, or None if no questions of this type.
        """
        input_ids = mb[f"{prefix}_input_ids"]
        if input_ids.numel() == 0:
            return None

        fwd_kwargs: dict = {}
        if self.padding_free and f"{prefix}_position_ids" in mb:
            fwd_kwargs["question_position_ids"] = mb[f"{prefix}_position_ids"]
        elif f"{prefix}_attention_mask" in mb:
            fwd_kwargs["question_attention_mask"] = mb[f"{prefix}_attention_mask"]
        if embeddings_only:
            fwd_kwargs["embeddings_only"] = True
            autocast_ctx = self.accelerator.autocast()
        else:
            autocast_ctx = nullcontext()

        with autocast_ctx:
            embeds = _forward_questions(
                self.model, input_ids,
                mb[f"{prefix}_fact_q_positions"], **fwd_kwargs,
            )
        return embeds

    def _count_mb_stats(self, mb: dict) -> tuple[int, int, int, int]:
        """Count facts, questions, trainable tokens, and context tokens in a microbatch.

        Returns:
            (n_facts, n_questions, n_trainable_tokens, n_context_tokens)
        """
        n_facts = mb["fact_batch_indices"].size(0)
        n_questions = len(mb["question_fact_q_positions"]) if mb["question_input_ids"].numel() > 0 else 0
        flat_labels = mb["labels"].view(-1)
        flat_input_ids = mb["input_ids"].view(-1)
        n_trainable_tokens = int((flat_labels != -100).sum().item())
        # Context tokens = all non-padding tokens
        padding_mask = (flat_input_ids == self.tokenizer.pad_token_id) & (flat_labels == -100)
        n_context_tokens = int((~padding_mask).sum().item())
        return n_facts, n_questions, n_trainable_tokens, n_context_tokens

    def _no_sync_context(self, is_last_mb: bool):
        """Return a no_sync context for the model.

        Syncs gradients only on the last micro-batch of the accumulation window.

        When ``freeze_base_model=True``, accelerate does not wrap ``self.model`` in
        DDP (see accelerator.py:1871 — DDP wrap is gated on
        ``any(p.requires_grad for p in model.parameters())``). The unwrapped module
        does not expose ``no_sync``; we fall back to ``nullcontext()`` for it.
        """
        if is_last_mb:
            return nullcontext()

        stack = ExitStack()
        # Backbone: fall back to nullcontext if frozen/unwrapped.
        if hasattr(self.model, "no_sync"):
            stack.enter_context(self.accelerator.no_sync(self.model))
        # If the backbone is frozen (unwrapped), ``stack`` is empty — that is
        # intentional and behaves exactly like ``nullcontext()``.
        return stack

    def _train_accumulation_window(self, microbatches: list[dict]) -> dict[str, float]:
        """Execute one full gradient accumulation window (GradCache style).

        Two-phase approach for contrastive learning with gradient accumulation:
          Phase 1 (no_grad): Forward all micro-batches, collect fact/question
                              embeddings. Both forwards are skipped when
                              ``contrastive.enabled`` is False.
          Phase 2 (with grad): For each micro-batch, re-forward and compute
                                the enabled losses (NTP is gated by
                                ``modeling.ntp_loss_enabled``; the contrastive
                                loss by ``modeling.contrastive.enabled``), then
                                backward with accumulated gradients.

        Gradient synchronization uses ``accelerator.no_sync`` for all
        micro-batches except the last, following the accelerate documentation.

        Loss scaling: each micro-batch's combined loss is scaled by its
        relative weight (tokens for NTP, facts for contrastive) so
        that each token/fact contributes equally to the accumulated gradients.
        """
        cfg = self.config
        device = self.accelerator.device
        N = len(microbatches)

        # ====== Phase 1: Collect embeddings (no grad) ======
        all_fact_embeds: list[torch.Tensor] = []
        all_question_embeds: list[torch.Tensor] = []

        fact_counts_per_mb: list[int] = []
        question_counts_per_mb: list[int] = []
        trainable_token_counts_per_mb: list[int] = []
        context_token_counts_per_mb: list[int] = []

        for mb in microbatches:
            n_facts, n_questions, n_trainable, n_context = self._count_mb_stats(mb)
            fact_counts_per_mb.append(n_facts)
            question_counts_per_mb.append(n_questions)
            trainable_token_counts_per_mb.append(n_trainable)
            context_token_counts_per_mb.append(n_context)

        if N > 1:
            collect = cfg.modeling.contrastive.enabled
            with torch.no_grad():
                for mb in microbatches:
                    if collect:
                        _, _, _, fact_emb = self._forward_text_from_mb(mb, embeddings_only=True)
                        all_fact_embeds.append(fact_emb)

                        q_emb = self._forward_questions_from_mb(mb, "question", embeddings_only=True)
                        if q_emb is not None:
                            all_question_embeds.append(q_emb)

        # Concatenate all collected embeddings (detached from phase 1)
        all_fact_cat = torch.cat(all_fact_embeds, dim=0) if all_fact_embeds else torch.empty(0, device=device)
        all_q_cat = torch.cat(all_question_embeds, dim=0) if all_question_embeds else torch.empty(0, device=device)
        # Free per-microbatch embedding lists now that they are concatenated
        del all_fact_embeds, all_question_embeds

        # Build global fact-to-question mapping
        global_fact_to_q = self._build_global_mappings(
            microbatches, fact_counts_per_mb, question_counts_per_mb,
        )

        # Compute total counts for proper loss weighting across microbatches
        # For multi-node correctness, we need to gather these globally
        # Use trainable tokens for loss weighting (these are the tokens that contribute to the loss)
        total_trainable_tokens_local = sum(trainable_token_counts_per_mb)
        total_facts_local = sum(fact_counts_per_mb)
        world_size = self.accelerator.num_processes

        if world_size > 1:
            tokens_tensor = torch.tensor([total_trainable_tokens_local], device=device, dtype=torch.long)
            facts_tensor = torch.tensor([total_facts_local], device=device, dtype=torch.long)
            dist.all_reduce(tokens_tensor, op=dist.ReduceOp.SUM)
            dist.all_reduce(facts_tensor, op=dist.ReduceOp.SUM)
            total_trainable_tokens_global = tokens_tensor.item()
            total_facts_global = facts_tensor.item()
        else:
            total_trainable_tokens_global = total_trainable_tokens_local
            total_facts_global = total_facts_local

        # ====== Phase 2: Re-forward with grad, compute losses ======
        _ROLE_NAMES = ("fact_start", "answer_content", "rest")
        sum_combined_loss = torch.zeros((), device=device)
        sum_ntp_loss = torch.zeros((), device=device)
        sum_contrastive_loss = torch.zeros((), device=device)
        sum_role_loss = {r: 0.0 for r in _ROLE_NAMES}
        total_role = {r: 0 for r in _ROLE_NAMES}
        sum_token_correct = 0
        total_trainable_tokens = 0
        total_context_tokens = 0
        total_facts = 0
        total_questions = 0
        sum_static_ppl_loss = 0.0
        total_static_ppl_num = 0
        sum_normalized_ppl_loss = 0.0
        total_normalized_ppl_num = 0
        # Track gathered key-set sizes (how many embeddings each query is compared against)
        total_cl_gathered_facts = 0
        total_cl_gathered_questions = 0
        # Track post-mask effective candidate count per query (= gathered size when masking disabled)
        sum_cl_effective_candidates = 0.0
        sum_forward_cl_loss = 0.0
        sum_inverse_cl_loss = 0.0

        fact_offset = 0
        q_offset = 0

        for mb_idx, mb in enumerate(microbatches):
            n_facts = fact_counts_per_mb[mb_idx]
            n_questions = question_counts_per_mb[mb_idx]
            mb_trainable_tokens = trainable_token_counts_per_mb[mb_idx]
            mb_context_tokens = context_token_counts_per_mb[mb_idx]
            is_last_mb = (mb_idx == N - 1)

            with self._no_sync_context(is_last_mb):
                # --- Text forward (with grad) ---
                # When use_liger_fused_ce is on, Liger's lce_forward auto-takes
                # the skip_logits branch (model.training and labels!=None) and
                # returns scalar loss + token_accuracy with logits=None — the
                # [B, L, V] logits tensor is never materialized.
                fused_ce = cfg.training.use_liger_fused_ce and cfg.modeling.ntp_loss_enabled
                loss_out, token_acc_out, logits, fact_emb_grad = self._forward_text_from_mb(
                    mb,
                    with_labels=fused_ce,
                    return_token_accuracy=fused_ce,
                )

                # --- NTP loss + metrics ---
                if cfg.modeling.ntp_loss_enabled:
                    if fused_ce:
                        # Fused path: outputs.loss is the scalar mean NTP loss;
                        # per-role decomposition is skipped (see per_role_metrics
                        # cadence pass below). token_accuracy comes back as a
                        # scalar fraction over non-ignored tokens.
                        ntp_loss = loss_out
                        token_acc_val = token_acc_out.item() if token_acc_out is not None else 0.0
                        ntp_result = _empty_ntp_result(
                            device, mb_trainable_tokens, mb_context_tokens
                        )
                        ntp_result["ntp_loss"] = ntp_loss
                        ntp_result["token_accuracy"] = token_acc_val
                    else:
                        ntp_result = _compute_ntp_losses_and_metrics(
                            logits, mb["labels"], mb["input_ids"], self.tokenizer.pad_token_id,
                            mb["fact_start_label_mask"], mb["answer_content_mask"],
                            mb["rest_mask"],
                        )
                        ntp_loss = ntp_result["ntp_loss"]  # mean per-token
                else:
                    # NTP disabled: skip the O(V) cross-entropy and produce an
                    # empty-metrics payload via ``_empty_ntp_result``.
                    ntp_result = _empty_ntp_result(
                        device, mb_trainable_tokens, mb_context_tokens
                    )
                    ntp_loss = ntp_result["ntp_loss"]
                del logits  # Free [B, L, V] logits before contrastive forwards (no-op on fused path)

                # --- Question forward (with grad by default — GradCache style) ---
                # When ``contrastive.questions_no_grad`` is set, the contrastive
                # loss trains only the context side (no autograd graph through
                # the question forward). With N>1, phase 1 already populated
                # ``all_q_cat`` with question embeddings from the same LM
                # weights, so we can skip the phase-2 question forward entirely.
                # With N=1, phase 1 doesn't run, so we still forward — under
                # ``torch.no_grad()`` to avoid saving activations.
                if n_questions > 0 and cfg.modeling.contrastive.enabled:
                    if cfg.modeling.contrastive.questions_no_grad:
                        if N > 1:
                            q_emb_grad = None  # phase-1 embedding already in all_q_cat
                        else:
                            with torch.no_grad():
                                q_emb_grad = self._forward_questions_from_mb(
                                    mb, "question", embeddings_only=True,
                                )
                            assert q_emb_grad is None or not q_emb_grad.requires_grad, (
                                "questions_no_grad=True but q_emb_grad has requires_grad=True"
                            )
                    else:
                        # Q-grad ON: when `use_q_grad_on_embeddings_only` is set,
                        # the with-grad Q forward also skips lm_head. Single-GPU
                        # is always fine; multi-GPU additionally requires DDP
                        # `find_unused_parameters=True` (lm_head doesn't get
                        # gradients on this path, so the reducer would otherwise
                        # hang waiting for it). The naive path -- full forward
                        # through lce -- remains the default for byte-equivalence
                        # with pre-embeddings_only training runs.
                        q_emb_grad = self._forward_questions_from_mb(
                            mb, "question",
                            embeddings_only=cfg.training.use_q_grad_on_embeddings_only,
                        )
                else:
                    q_emb_grad = None

                # --- Assemble full embedding matrices (GradCache in-place splice) ---
                # Splice grad embeddings into the detached phase-1 tensor.
                # After backward we detach the slice back (see end of loop body).
                if N > 1:
                    if n_facts > 0:
                        all_fact_cat[fact_offset: fact_offset + n_facts] = fact_emb_grad
                    if q_emb_grad is not None and n_questions > 0:
                        all_q_cat[q_offset: q_offset + n_questions] = q_emb_grad
                    full_fact_embeds = all_fact_cat
                    full_q_embeds = all_q_cat
                else:
                    # N=1: no phase-1 detached tensor to splice into; use grad
                    # embeddings directly as the full set.
                    full_fact_embeds = fact_emb_grad if n_facts > 0 else all_fact_cat
                    full_q_embeds = q_emb_grad if (q_emb_grad is not None and n_questions > 0) else all_q_cat

                # --- Apply Emax limiting for contrastive loss ---
                # Keep the current microbatch plus a random sample of the other
                # microbatches' embeddings to limit the similarity matrix size
                # while preserving gradients.
                cl_loss = torch.tensor(0.0, device=device)
                if self.contrastive_loss_fn is not None:
                    total_facts_local = sum(fact_counts_per_mb)

                    # Select fact embeddings with Emax limiting
                    fact_selection = select_embeddings_with_limit(
                        full_fact_embeds,
                        max_embeddings=self.contrastive_max_embeddings,
                        grad_start=fact_offset,
                        grad_end=fact_offset + n_facts,
                    )
                    selected_fact_embeds = fact_selection.embeddings
                    fact_index_map = fact_selection.index_map

                    # Select question embeddings with Emax limiting
                    q_selection = select_embeddings_with_limit(
                        full_q_embeds,
                        max_embeddings=self.contrastive_max_embeddings,
                        grad_start=q_offset,
                        grad_end=q_offset + n_questions,
                    )
                    selected_q_embeds = q_selection.embeddings
                    q_index_map = q_selection.index_map

                    # Remap fact-to-question indices for the selected embeddings
                    remapped_fact_to_q = torch.where(
                        global_fact_to_q >= 0,
                        q_index_map[global_fact_to_q.clamp(min=0)],
                        torch.tensor(-1, device=device, dtype=torch.long),
                    )
                    # Also remap for the selected facts only
                    selected_fact_to_q = fact_index_map[torch.arange(total_facts_local, device=device)]
                    valid_fact_mask = selected_fact_to_q >= 0
                    if valid_fact_mask.any():
                        remapped_fact_to_q_selected = remapped_fact_to_q[valid_fact_mask]
                    else:
                        remapped_fact_to_q_selected = torch.full((fact_selection.num_selected,), -1, dtype=torch.long,
                                                                 device=device)

                    cl_loss = self.contrastive_loss_fn(
                        mb_fact_embeds=selected_fact_embeds,
                        mb_question_embeds=selected_q_embeds,
                        mb_fact_to_question_idx=remapped_fact_to_q_selected,
                        all_fact_embeds=selected_fact_embeds,
                        all_question_embeds=selected_q_embeds,
                        fact_grad_start=fact_selection.grad_offset,
                        fact_grad_end=fact_selection.grad_offset + n_facts,
                        q_grad_start=q_selection.grad_offset,
                        q_grad_end=q_selection.grad_offset + n_questions,
                    )

                # --- Combined loss with proper per-microbatch scaling ---
                # Use global totals for correct weighting across all devices
                ntp_weight_frac = mb_trainable_tokens / max(total_trainable_tokens_global, 1)
                fact_weight_frac = n_facts / max(total_facts_global, 1)

                ntp_loss *= ntp_weight_frac
                cl_loss *= fact_weight_frac

                combined_loss = (
                        cfg.training.ntp_loss_weight * ntp_loss
                        + cfg.modeling.contrastive.weight * cl_loss
                )

                # Multiply by world_size to counteract DDP gradient averaging
                # This ensures each device contributes its proper fraction of the total loss
                combined_loss = combined_loss * world_size

                self.accelerator.backward(combined_loss)

            # --- Detach full tensors after backward (break autograd version chain) ---
            # A full .detach() is zero-copy (new wrapper, same storage) and avoids
            # the __setitem__ version chain that causes "backward through graph a
            # second time" errors on subsequent microbatches.
            all_fact_cat = all_fact_cat.detach()
            all_q_cat = all_q_cat.detach()

            # --- Accumulate metrics ---
            sum_combined_loss += combined_loss.detach() / world_size
            sum_ntp_loss += ntp_loss.detach()
            # The contrastive loss returns a per-fact mean over the full GradCache
            # pool; after scaling by fact_weight_frac = n_facts_mb / total_facts_global
            # the per-microbatch n_facts cancels, so every microbatch's cl_loss
            # already equals the whole-window per-step value L. Summing all N of them
            # (the correct thing for NTP, whose per-mb value is a true partial sum over
            # its own grad slice) would log ~N*L under gradient accumulation. Divide by N
            # so the LOGGED contrastive loss is gradient-accumulation-invariant and
            # matches the ga=1 / single-shot value. Logging-only: the backpropagated
            # gradient (already accumulation-invariant) is untouched.
            sum_contrastive_loss += cl_loss.detach() / N
            for r in _ROLE_NAMES:
                sum_role_loss[r] += ntp_result[r].loss_sum
                total_role[r] += ntp_result[r].count
            sum_token_correct += int(ntp_result["token_accuracy"] * mb_trainable_tokens)
            total_trainable_tokens += mb_trainable_tokens
            total_context_tokens += mb_context_tokens
            total_facts += n_facts
            total_questions += n_questions
            sum_static_ppl_loss += ntp_result["static_ppl"].loss_sum
            total_static_ppl_num += ntp_result["static_ppl"].count
            sum_normalized_ppl_loss += ntp_result["normalized_ppl"].loss_sum
            total_normalized_ppl_num += ntp_result["normalized_ppl"].count
            # Track gathered key-set sizes for logging
            if self.contrastive_loss_fn is not None:
                total_cl_gathered_facts += getattr(self.contrastive_loss_fn, "last_num_gathered_facts", 0)
                total_cl_gathered_questions += getattr(self.contrastive_loss_fn, "last_num_gathered_questions", 0)
                sum_cl_effective_candidates += getattr(
                    self.contrastive_loss_fn, "last_num_effective_candidates_per_query", 0.0
                )
                sum_forward_cl_loss += getattr(self.contrastive_loss_fn, "last_forward_loss", 0.0)
                sum_inverse_cl_loss += getattr(self.contrastive_loss_fn, "last_inverse_loss", 0.0)

            fact_offset += n_facts
            q_offset += n_questions

        # Sync the loss tensors once here (instead of per-microbatch .item() calls)
        sum_combined_loss = sum_combined_loss.item()
        sum_ntp_loss = sum_ntp_loss.item()
        sum_contrastive_loss = sum_contrastive_loss.item()

        # --- Optimizer step + grad norm (single sync via clip_grad_norm_) ---
        all_params = list(self.model.parameters())
        if cfg.optimizer.max_grad_norm > 0:
            grad_norm = self.accelerator.clip_grad_norm_(
                all_params, cfg.optimizer.max_grad_norm
            ).item()
        else:
            # Guard against ``torch.stack([])`` (raises) when no params have grads.
            grad_tensors = [p.grad.data.norm(2) for p in all_params if p.grad is not None]
            grad_norm = torch.norm(torch.stack(grad_tensors)).item() if grad_tensors else 0.0

        self.optimizer.step()
        self.lr_scheduler.step()
        self.optimizer.zero_grad()

        # --- Gather losses across all processes for accurate metric reporting ---
        if world_size > 1:
            # Gather scalar metrics: losses, counts, and sums
            metrics_to_gather = torch.tensor([
                sum_ntp_loss, sum_contrastive_loss, sum_combined_loss,
                float(sum_token_correct), float(total_trainable_tokens), float(total_context_tokens),
                float(total_facts), float(total_questions),
                sum_static_ppl_loss, float(total_static_ppl_num),
                sum_normalized_ppl_loss, float(total_normalized_ppl_num),
                float(total_cl_gathered_facts), float(total_cl_gathered_questions),
                float(sum_cl_effective_candidates),
            ], device=device, dtype=torch.float64)

            # Gather role losses and counts
            role_metrics = torch.tensor(
                [sum_role_loss[r] for r in _ROLE_NAMES] + [float(total_role[r]) for r in _ROLE_NAMES],
                device=device, dtype=torch.float64
            )

            dist.all_reduce(metrics_to_gather, op=dist.ReduceOp.SUM)
            dist.all_reduce(role_metrics, op=dist.ReduceOp.SUM)

            # Unpack gathered metrics
            (sum_ntp_loss, sum_contrastive_loss, sum_combined_loss,
             sum_token_correct, total_trainable_tokens, total_context_tokens,
             total_facts, total_questions,
             sum_static_ppl_loss, total_static_ppl_num,
             sum_normalized_ppl_loss, total_normalized_ppl_num,
             total_cl_gathered_facts, total_cl_gathered_questions,
             sum_cl_effective_candidates) = metrics_to_gather.tolist()

            sum_token_correct = int(sum_token_correct)
            total_trainable_tokens = int(total_trainable_tokens)
            total_context_tokens = int(total_context_tokens)
            total_facts = int(total_facts)
            total_questions = int(total_questions)
            total_static_ppl_num = int(total_static_ppl_num)
            total_normalized_ppl_num = int(total_normalized_ppl_num)
            total_cl_gathered_facts = int(total_cl_gathered_facts)
            total_cl_gathered_questions = int(total_cl_gathered_questions)

            n_roles = len(_ROLE_NAMES)
            for i, r in enumerate(_ROLE_NAMES):
                sum_role_loss[r] = role_metrics[i].item()
                total_role[r] = int(role_metrics[n_roles + i].item())

        result = {
            "ntp_loss": sum_ntp_loss,
            "contrastive_loss": sum_contrastive_loss,
            "combined_loss": sum_combined_loss,
            "perplexity": math.exp(min(sum_ntp_loss, 20)),
            "token_accuracy": sum_token_correct / max(total_trainable_tokens, 1),
            "num_trainable_tokens": total_trainable_tokens,
            "num_context_tokens": total_context_tokens,
            "num_facts": total_facts,
            "avg_regular_negatives_per_fact": (total_questions / total_facts) if total_facts > 0 else 0.0,
            "grad_norm": grad_norm,
            # Average key-set size: how many embeddings each query is compared against
            "avg_cl_gathered_facts": total_cl_gathered_facts / (N * world_size) if N > 0 else 0.0,
            "avg_cl_gathered_questions": total_cl_gathered_questions / (N * world_size) if N > 0 else 0.0,
            # Effective candidate count per query after optional post-similarity masking
            # (equals avg_cl_gathered_questions when masking is off).
            "avg_cl_effective_candidates": sum_cl_effective_candidates / (N * world_size) if N > 0 else 0.0,
        }
        result["forward_cl_loss"] = sum_forward_cl_loss / N
        result["inverse_cl_loss"] = sum_inverse_cl_loss / N

        # Per-role / static / normalized metrics are populated only when this step
        # actually computed the per-role decomposition: every step on the non-fused
        # path, but only on cadence steps under fused CE (see the no-grad pass
        # below, which OVERWRITES these and sets _has_role_metrics=1.0). On steps
        # WITHOUT per-role data we emit 0.0 (not exp(0)=1.0) for the perplexities
        # and flag _has_role_metrics=0.0 so the logging-window average divides by
        # the number of contributing steps, not the full step count. Otherwise the
        # one real value per ~`per_role_metrics_interval`-step window gets diluted
        # by placeholder steps (loss toward 0, perplexity toward 1.0), which is the
        # source of the spuriously-low per-role losses / perplexities.
        has_role_metrics = any(total_role[r] > 0 for r in _ROLE_NAMES)
        for r in _ROLE_NAMES:
            if total_role[r] > 0:
                avg = sum_role_loss[r] / total_role[r]
                result[f"{r}_loss"] = avg
                result[f"{r}_perplexity"] = math.exp(min(avg, 20))
            else:
                result[f"{r}_loss"] = 0.0
                result[f"{r}_perplexity"] = 0.0

        if total_static_ppl_num > 0:
            avg_static_ppl_loss = sum_static_ppl_loss / total_static_ppl_num
            result["static_perplexity"] = math.exp(min(avg_static_ppl_loss, 20))
        else:
            result["static_perplexity"] = 0.0
        if total_normalized_ppl_num > 0:
            avg_normalized_ppl_loss = sum_normalized_ppl_loss / total_normalized_ppl_num
            result["normalized_perplexity"] = math.exp(min(avg_normalized_ppl_loss, 20))
        else:
            result["normalized_perplexity"] = 0.0
        result["_has_role_metrics"] = 1.0 if has_role_metrics else 0.0

        # === Per-role metrics cadence pass (fused-CE only) ===
        # When use_liger_fused_ce is on, the main (with-grad) forward must use
        # Liger's reduction="mean" so the kernel produces a correct backward —
        # it bakes the 1/N scaling into grad_logits during the forward and only
        # returns the SCALAR loss; it cannot also hand back the per-token CE
        # vector with usable gradients (stock Liger leaves the reduction="none"
        # backward unimplemented, see fused_linear_cross_entropy.py: "Not
        # supporting reduction='none' now"). So the per-role decomposition, which
        # needs per-token CE, cannot ride along on the main forward and must run
        # as a separate no_grad pass on cadence steps. That pass uses Liger
        # reduction="none" on body-only hidden states (no [B, L, V] logits ever
        # materialized — see _compute_ntp_losses_and_metrics_fused); no backward,
        # so no activation memory either.
        upcoming_step = self.global_step + 1
        interval = cfg.training.per_role_metrics_interval
        if (
            cfg.training.use_liger_fused_ce
            and cfg.modeling.ntp_loss_enabled
            and interval > 0
            and upcoming_step % interval == 0
        ):
            self._update_result_with_no_grad_per_role_metrics(
                result, microbatches, world_size,
            )
        return result

    def _update_result_with_no_grad_per_role_metrics(
            self,
            result: dict,
            microbatches: list[dict],
            world_size: int,
    ) -> None:
        """Re-forward each microbatch under no_grad to populate per-role metrics.

        Overwrites the per-role keys in ``result`` (which were zeros from the
        ``_empty_ntp_result`` placeholder used by the fused-CE forward). This
        method is only called on cadence steps. Memory: pays for the [B, L, V]
        logits tensor but no backward activations.
        """
        _ROLE_NAMES = ("fact_start", "answer_content", "rest")
        device = self.accelerator.device
        sum_role_loss = {r: 0.0 for r in _ROLE_NAMES}
        total_role = {r: 0 for r in _ROLE_NAMES}
        sum_static_loss = 0.0
        total_static_num = 0
        sum_norm_loss = 0.0
        total_norm_num = 0
        lm_w, lm_b = self._lm_head_params()
        with torch.no_grad():
            for mb in microbatches:
                # Body-only forward + fused CE: per-role metrics WITHOUT the
                # [B, L, V] logits matrix (the kernel chunks over the vocab).
                hidden = self._body_hidden_from_mb(mb)
                ntp = _compute_ntp_losses_and_metrics_fused(
                    hidden, lm_w, mb["labels"], mb["input_ids"], self.tokenizer.pad_token_id,
                    mb["fact_start_label_mask"], mb["answer_content_mask"],
                    mb["rest_mask"],
                    lm_head_bias=lm_b,
                )
                del hidden
                for r in _ROLE_NAMES:
                    sum_role_loss[r] += ntp[r].loss_sum
                    total_role[r] += ntp[r].count
                sum_static_loss += ntp["static_ppl"].loss_sum
                total_static_num += ntp["static_ppl"].count
                sum_norm_loss += ntp["normalized_ppl"].loss_sum
                total_norm_num += ntp["normalized_ppl"].count

        if world_size > 1:
            metrics_t = torch.tensor(
                [sum_role_loss[r] for r in _ROLE_NAMES]
                + [float(total_role[r]) for r in _ROLE_NAMES]
                + [sum_static_loss, float(total_static_num),
                   sum_norm_loss, float(total_norm_num)],
                device=device, dtype=torch.float64,
            )
            dist.all_reduce(metrics_t, op=dist.ReduceOp.SUM)
            n = len(_ROLE_NAMES)
            for i, r in enumerate(_ROLE_NAMES):
                sum_role_loss[r] = metrics_t[i].item()
                total_role[r] = int(metrics_t[n + i].item())
            sum_static_loss = metrics_t[2 * n].item()
            total_static_num = int(metrics_t[2 * n + 1].item())
            sum_norm_loss = metrics_t[2 * n + 2].item()
            total_norm_num = int(metrics_t[2 * n + 3].item())

        for r in _ROLE_NAMES:
            if total_role[r] > 0:
                avg = sum_role_loss[r] / total_role[r]
                result[f"{r}_loss"] = avg
                result[f"{r}_perplexity"] = math.exp(min(avg, 20))
            else:
                result[f"{r}_loss"] = 0.0
                result[f"{r}_perplexity"] = 0.0
        if total_static_num > 0:
            avg_static = sum_static_loss / total_static_num
            result["static_perplexity"] = math.exp(min(avg_static, 20))
        else:
            result["static_perplexity"] = 0.0
        if total_norm_num > 0:
            avg_norm = sum_norm_loss / total_norm_num
            result["normalized_perplexity"] = math.exp(min(avg_norm, 20))
        else:
            result["normalized_perplexity"] = 0.0
        # This cadence pass populated real per-role metrics; flag so the logging
        # window averages them over contributing steps only.
        result["_has_role_metrics"] = 1.0

    def _build_global_mappings(
            self,
            microbatches: list[dict],
            fact_counts: list[int],
            question_counts: list[int],
    ) -> torch.Tensor:
        """Build the global fact-to-question mapping across all micro-batches."""
        device = self.accelerator.device
        total_facts = sum(fact_counts)

        global_fact_to_q = torch.full((total_facts,), -1, dtype=torch.long, device=device)

        fact_offset = 0
        q_offset = 0

        for mb_idx, mb in enumerate(microbatches):
            n_facts = fact_counts[mb_idx]
            if n_facts == 0:
                q_offset += question_counts[mb_idx]
                continue

            local_f2q = mb["fact_to_question_idx"]  # [n_facts_local]

            s = slice(fact_offset, fact_offset + n_facts)
            has_q = local_f2q >= 0
            global_fact_to_q[s] = torch.where(has_q, local_f2q + q_offset, local_f2q)

            fact_offset += n_facts
            q_offset += question_counts[mb_idx]

        return global_fact_to_q

    _ROLE_NAMES = ("fact_start", "answer_content", "rest")

    def _empty_metrics(self) -> dict[str, float]:
        m = {
            "ntp_loss": 0.0,
            "contrastive_loss": 0.0,
            "combined_loss": 0.0,
            "perplexity": 0.0,
            "token_accuracy": 0.0,
            "avg_regular_negatives_per_fact": 0.0,
            "static_perplexity": 0.0,
            "normalized_perplexity": 0.0,
            "grad_norm": 0.0,
            "num_trainable_tokens": 0,
            "num_context_tokens": 0,
            "num_facts": 0,
            "avg_cl_gathered_facts": 0.0,
            "avg_cl_gathered_questions": 0.0,
            "avg_cl_effective_candidates": 0.0,
            "forward_cl_loss": 0.0,
            "inverse_cl_loss": 0.0,
            "_count": 0,
            # Number of steps in the window that carried real per-role metrics
            # (every step on the non-fused path; only cadence steps under fused
            # CE). Used as the denominator for per-role / static / normalized
            # metrics so placeholder steps don't dilute them.
            "_role_count": 0,
        }
        for r in self._ROLE_NAMES:
            m[f"{r}_loss"] = 0.0
            m[f"{r}_perplexity"] = 0.0
        return m

    # Keys averaged over steps that actually produced per-role metrics
    # (denominator `_role_count`), not the full window step count `_count`.
    _ROLE_AVG_KEYS = tuple(
        [f"{r}_loss" for r in _ROLE_NAMES] + [f"{r}_perplexity" for r in _ROLE_NAMES]
        + ["static_perplexity", "normalized_perplexity"]
    )

    def _accumulate_metrics(self, accumulated: dict, step: dict) -> None:
        accumulated["_count"] += 1
        if step.get("_has_role_metrics", 0.0):
            accumulated["_role_count"] += 1
        for k, v in step.items():
            if k in accumulated:
                accumulated[k] += v

    def _log_metrics(
            self, accumulated: dict, interval_elapsed: float, interval_trainable_tokens: int,
            total_trainable_tokens: int, total_context_tokens: int, total_facts: int,
            dataloader_wait_pct: float, compute_pct: float,
    ) -> None:
        if not self.accelerator.is_main_process:
            return

        n = max(accumulated["_count"], 1)
        ntp_enabled = self.config.modeling.ntp_loss_enabled
        metrics = {
            "train/contrastive_loss": accumulated["contrastive_loss"] / n,
            "train/combined_loss": accumulated["combined_loss"] / n,
            "train/avg_regular_negatives_per_fact": accumulated["avg_regular_negatives_per_fact"] / n,
            "train/num_trainable_tokens_total": total_trainable_tokens,
            "train/num_context_tokens_total": total_context_tokens,
            "train/num_facts_total": total_facts,
            "train/avg_trainable_tokens_per_batch": accumulated["num_trainable_tokens"] / n,
            "train/avg_context_tokens_per_batch": accumulated["num_context_tokens"] / n,
            "train/avg_facts_per_batch": accumulated["num_facts"] / n,
            "train/learning_rate": self.lr_scheduler.get_last_lr()[0],
            "train/global_step": self.global_step,
            "train/epoch": self._current_epoch,
            "train/1k_tokens_per_second": (interval_trainable_tokens / 1024) / max(interval_elapsed, 1e-6),
            "train/seconds_per_step": interval_elapsed / n,
            "train/grad_norm": accumulated["grad_norm"] / n,
            "train/dataloader_wait_pct": dataloader_wait_pct,
            "train/compute_pct": compute_pct,
        }
        # NTP-specific metrics are only meaningful when NTP is enabled. Skip them
        # under ntp_loss_enabled=False so wandb plots a gap rather than a flat
        # 0.0/1.0/0.0 line for ntp_loss / perplexity / token_accuracy and the
        # per-role breakdowns.
        if ntp_enabled:
            metrics["train/ntp_loss"] = accumulated["ntp_loss"] / n
            metrics["train/perplexity"] = accumulated["perplexity"] / n
            metrics["train/token_accuracy"] = accumulated["token_accuracy"] / n
            # Per-role / static / normalized metrics are present on only a subset
            # of steps under fused CE (the per_role_metrics_interval cadence), so
            # average them over the number of contributing steps (`_role_count`),
            # not the full window `n`. Without this, the one real value per window
            # is diluted by placeholder steps -> spuriously low losses/perplexities.
            rc = accumulated.get("_role_count", 0)
            if rc > 0:
                for r in self._ROLE_NAMES:
                    metrics[f"train/{r}_loss"] = accumulated[f"{r}_loss"] / rc
                    metrics[f"train/{r}_perplexity"] = accumulated[f"{r}_perplexity"] / rc
                metrics["train/static_perplexity"] = accumulated["static_perplexity"] / rc
                metrics["train/normalized_perplexity"] = accumulated["normalized_perplexity"] / rc
        # Average key-set sizes: how many embeddings each query is compared against
        metrics["train/avg_cl_gathered_facts"] = accumulated["avg_cl_gathered_facts"] / n
        metrics["train/avg_cl_gathered_questions"] = accumulated["avg_cl_gathered_questions"] / n
        metrics["train/avg_cl_effective_candidates"] = accumulated["avg_cl_effective_candidates"] / n
        # Forward/inverse CL loss breakdown
        metrics["train/forward_cl_loss"] = accumulated["forward_cl_loss"] / n
        metrics["train/inverse_cl_loss"] = accumulated["inverse_cl_loss"] / n

        if ntp_enabled:
            logger.info(
                f"Step {self.global_step} | "
                f"NTP: {metrics['train/ntp_loss']:.4f} | "
                f"CL: {metrics['train/contrastive_loss']:.4f} | "
                f"PPL: {metrics['train/perplexity']:.2f} | "
                f"Acc: {metrics['train/token_accuracy']:.4f} | "
                f"GN: {metrics.get('train/grad_norm', 0.0):.4f} | "
                f"LR: {metrics['train/learning_rate']:.2e}"
            )
        else:
            logger.info(
                f"Step {self.global_step} | "
                f"CL: {metrics['train/contrastive_loss']:.4f} | "
                f"LR: {metrics['train/learning_rate']:.2e}"
            )

        if not self.config.logging.disable:
            wandb.log(metrics, step=self.global_step)

    @torch.no_grad()
    def _evaluate(self) -> dict[str, float]:
        """Run evaluation on the eval dataloader.

        Returns an empty dict (no-op) when there is no eval dataloader or when
        ``modeling.ntp_loss_enabled=False``.
        """
        if self.eval_dataloader is None:
            return {}

        if not self.config.modeling.ntp_loss_enabled:
            logger.warning(
                "Skipping NTP evaluation because ntp_loss_enabled=False"
            )
            return {}

        self.model.eval()
        logger.info(f"Running evaluation at step {self.global_step}...")

        sum_ntp_loss = 0.0
        sum_role_loss = {r: 0.0 for r in self._ROLE_NAMES}
        total_role = {r: 0 for r in self._ROLE_NAMES}
        sum_token_correct = 0
        total_trainable_tokens = 0
        total_context_tokens = 0
        sum_static_ppl_loss = 0.0
        total_static_ppl_num = 0
        sum_normalized_ppl_loss = 0.0
        total_normalized_ppl_num = 0

        eval_pbar = tqdm(
            self.eval_dataloader,
            desc=f"Evaluating (step {self.global_step})",
            disable=not self.accelerator.is_main_process,
            dynamic_ncols=True,
        )
        lm_w, lm_b = self._lm_head_params()
        for batch in eval_pbar:
            # Body-only forward + fused CE: eval NTP/per-role metrics without the
            # [B, L, V] logits matrix (saves the same fp32 buffer as training).
            hidden = self._body_hidden_from_mb(batch, padding_free=self.eval_padding_free)
            ntp_result = _compute_ntp_losses_and_metrics_fused(
                hidden, lm_w, batch["labels"], batch["input_ids"], self.tokenizer.pad_token_id,
                batch["fact_start_label_mask"], batch["answer_content_mask"],
                batch["rest_mask"],
                lm_head_bias=lm_b,
            )
            del hidden
            mb_trainable_tokens = ntp_result["num_trainable_tokens"]
            mb_context_tokens = ntp_result["num_context_tokens"]
            sum_ntp_loss += ntp_result["ntp_loss"].item() * mb_trainable_tokens
            sum_token_correct += int(ntp_result["token_accuracy"] * mb_trainable_tokens)
            total_trainable_tokens += mb_trainable_tokens
            total_context_tokens += mb_context_tokens
            for r in self._ROLE_NAMES:
                sum_role_loss[r] += ntp_result[r].loss_sum
                total_role[r] += ntp_result[r].count
            sum_static_ppl_loss += ntp_result["static_ppl"].loss_sum
            total_static_ppl_num += ntp_result["static_ppl"].count
            sum_normalized_ppl_loss += ntp_result["normalized_ppl"].loss_sum
            total_normalized_ppl_num += ntp_result["normalized_ppl"].count

        if total_trainable_tokens == 0:
            return {}

        avg_ntp_loss = sum_ntp_loss / total_trainable_tokens

        metrics = {
            "eval/ntp_loss": avg_ntp_loss,
            "eval/perplexity": math.exp(min(avg_ntp_loss, 20)),
            "eval/token_accuracy": sum_token_correct / total_trainable_tokens,
            "eval/num_trainable_tokens": total_trainable_tokens,
            "eval/num_context_tokens": total_context_tokens,
            "eval/global_step": self.global_step,
        }
        for r in self._ROLE_NAMES:
            avg = sum_role_loss[r] / max(total_role[r], 1)
            metrics[f"eval/{r}_loss"] = avg
            metrics[f"eval/{r}_perplexity"] = math.exp(min(avg, 20))

        avg_static = sum_static_ppl_loss / max(total_static_ppl_num, 1)
        metrics["eval/static_perplexity"] = math.exp(min(avg_static, 20))
        avg_normalized = sum_normalized_ppl_loss / max(total_normalized_ppl_num, 1)
        metrics["eval/normalized_perplexity"] = math.exp(min(avg_normalized, 20))

        if self.accelerator.is_main_process:
            logger.info(
                f"Eval Step {self.global_step} | "
                f"NTP: {metrics['eval/ntp_loss']:.4f} | "
                f"PPL: {metrics['eval/perplexity']:.2f} | "
                f"Acc: {metrics['eval/token_accuracy']:.4f}"
            )
            if not self.config.logging.disable:
                wandb.log(metrics, step=self.global_step)

        return metrics

    def _dispatch_extra_evals(self) -> None:
        """Cadence-gated dispatcher for the optional in-loop eval procedures.

        Called from the two ``_evaluate()`` call sites in ``train()``
        (eval-on-start and in-loop). Both procedures are independently
        isolated via try/except so a failure in one does not block the other
        or the training loop.

        Cadence is derived from ``global_step``: a procedure with
        ``every_n_evals=N`` runs whenever
        ``global_step % (training.eval_steps * N) == 0``. This piggybacks on
        the trainer's existing step-based eval trigger (every ``eval_steps``)
        and resumes correctly across checkpoints because ``global_step`` is
        already persisted in ``training_state.pt``.
        """
        cfg = self.config
        eval_steps = cfg.training.eval_steps
        if eval_steps is None:
            return

        rm = cfg.retrieval_metrics_eval
        if (
                rm.enabled
                and self.global_step % (eval_steps * rm.every_n_evals) == 0
                and self.eval_dataloader is not None
        ):
            try:
                self._evaluate_retrieval_metrics()
            except Exception:
                logger.exception(
                    f"retrieval_metrics_eval failed at step {self.global_step}; "
                    f"continuing training."
                )
                if rm.raise_on_eval_error:
                    raise
            finally:
                if not self._freeze_base_model:
                    self.model.train()
                gc.collect()
                torch.cuda.empty_cache()

        fe = cfg.full_eval_during_training
        if (
                fe.enabled
                and self.global_step % (eval_steps * fe.every_n_evals) == 0
        ):
            try:
                self._run_full_eval_during_training()
            except Exception:
                logger.exception(
                    f"full_eval_during_training failed at step {self.global_step}; "
                    f"continuing training."
                )
                if fe.raise_on_eval_error:
                    raise
            finally:
                if not self._freeze_base_model:
                    self.model.train()
                gc.collect()
                torch.cuda.empty_cache()

    @torch.inference_mode()
    def _evaluate_retrieval_metrics(self) -> None:
        """Procedure A — classic retrieval metrics (MRR/AP@k/Recall@1, both directions).

        DDP-safe structure: all rank-local fallible work (forward passes,
        microbatch iteration) is done BEFORE any collective. On failure, the
        local ``failed`` flag is set; an all-reduce of that flag across ranks
        decides whether to abort early on ALL ranks. After that point, any
        further failure is raised on all ranks (because the all-reduce already
        confirmed they all reached the collective stage).
        """
        cfg = self.config.retrieval_metrics_eval
        device = self.accelerator.device
        world_size = self.accelerator.num_processes
        is_main = self.accelerator.is_main_process

        gc.collect()
        torch.cuda.empty_cache()

        self.model.eval()
        logger.info(f"[retrieval_metrics_eval] running at global_step={self.global_step}")

        # ----- 1. Pre-collective phase (per-rank fallible work) -----
        local_fact_vecs: list[torch.Tensor] = []
        local_q_vecs: list[torch.Tensor] = []
        local_fact_pair_ids: list[torch.Tensor] = []  # int64; -1 if no paired q
        local_q_pair_ids: list[torch.Tensor] = []
        next_pair_id = 0
        failed = False

        try:
            for mb in self.eval_dataloader:
                # @torch.inference_mode() (above) makes both calls no-grad-safe
                # under DDP -- so embeddings_only is on for both, skipping
                # lm_head + lce entirely.
                _, _, _, fact_embeds = self._forward_text_from_mb(mb, embeddings_only=True)
                q_embeds = self._forward_questions_from_mb(mb, "question", embeddings_only=True)

                # L2-normalize. Cast to float32 to keep FAISS-ready downstream.
                fact_embeds = F.normalize(fact_embeds.float(), dim=-1)
                if q_embeds is not None:
                    q_embeds = F.normalize(q_embeds.float(), dim=-1)

                n_facts = fact_embeds.size(0)
                # Explicit .to(device) on the microbatch pairing tensor
                # so we never mix CPU/CUDA tensors in indexing/arithmetic below.
                fact_to_q = mb["fact_to_question_idx"].to(device)
                fact_pair_ids = torch.full(
                    (n_facts,), -1, dtype=torch.int64, device=device,
                )
                paired_mask = fact_to_q != -1
                n_paired = int(paired_mask.sum().item())
                if n_paired > 0:
                    fact_pair_ids[paired_mask] = torch.arange(
                        next_pair_id, next_pair_id + n_paired,
                        dtype=torch.int64, device=device,
                    )
                n_qs = 0 if q_embeds is None else q_embeds.size(0)
                q_pair_ids = torch.full(
                    (n_qs,), -1, dtype=torch.int64, device=device,
                )
                if n_paired > 0:
                    paired_q_indices = fact_to_q[paired_mask].to(torch.int64)
                    new_ids = torch.arange(
                        next_pair_id, next_pair_id + n_paired,
                        dtype=torch.int64, device=device,
                    )
                    q_pair_ids[paired_q_indices] = new_ids
                    next_pair_id += n_paired

                local_fact_vecs.append(fact_embeds)
                local_fact_pair_ids.append(fact_pair_ids)
                if q_embeds is not None:
                    local_q_vecs.append(q_embeds)
                    local_q_pair_ids.append(q_pair_ids)
        except Exception:
            logger.exception(
                f"[retrieval_metrics_eval] pre-collective failure on rank "
                f"{self.accelerator.process_index} at step {self.global_step}; "
                f"will all-reduce failure flag and abort on all ranks."
            )
            failed = True

        # ----- 2. Cross-rank failure synchronization -----
        if world_size > 1:
            fail_tensor = torch.tensor(
                [1 if failed else 0], dtype=torch.int64, device=device,
            )
            fail_tensor = self.accelerator.reduce(fail_tensor, reduction="sum")
            any_failed = int(fail_tensor.item()) > 0
        else:
            any_failed = failed
        if any_failed:
            # Re-raise on the rank that actually failed; other ranks return
            # cleanly. The outer dispatcher try/except catches the re-raise.
            if failed:
                raise RuntimeError(
                    f"[retrieval_metrics_eval] pre-collective stage failed on "
                    f"this rank (or another rank reported failure). Aborting."
                )
            return

        # If a rank produced no facts at all (e.g. tiny eval set), bail out
        # uniformly: gather a "n_facts" count and abort if all ranks empty.
        local_n_facts = sum(t.size(0) for t in local_fact_vecs)
        if world_size > 1:
            n_tensor = torch.tensor([local_n_facts], dtype=torch.int64, device=device)
            n_tensor = self.accelerator.reduce(n_tensor, reduction="sum")
            global_n_facts = int(n_tensor.item())
        else:
            global_n_facts = local_n_facts
        if global_n_facts == 0:
            if is_main:
                logger.warning(
                    "[retrieval_metrics_eval] no facts collected across any "
                    "rank; skipping."
                )
            return

        # ----- 3. Concatenate per-rank tensors (no collectives yet) -----
        if local_fact_vecs:
            fact_vecs = torch.cat(local_fact_vecs, dim=0)
            fact_pair_ids_t = torch.cat(local_fact_pair_ids, dim=0)
        else:
            # This rank has nothing but others do — emit empty tensors of the
            # right rank+dim so pad-and-gather still works.
            # Probe the dim from another rank's tensor isn't possible, so use
            # the model's hidden size. Unwrap the DDP wrapper first; the
            # wrapper does not expose `.config` and would raise AttributeError
            # here, deadlocking other ranks at the next collective.
            dim = self.accelerator.unwrap_model(self.model).config.hidden_size
            fact_vecs = torch.empty((0, dim), dtype=torch.float32, device=device)
            fact_pair_ids_t = torch.empty((0,), dtype=torch.int64, device=device)
        if local_q_vecs:
            q_vecs = torch.cat(local_q_vecs, dim=0)
            q_pair_ids_t = torch.cat(local_q_pair_ids, dim=0)
        else:
            q_vecs = fact_vecs.new_empty(0, fact_vecs.size(-1))
            q_pair_ids_t = torch.empty(0, dtype=torch.int64, device=device)

        local_pool = fact_vecs.size(0) + q_vecs.size(0)
        if world_size > 1:
            pool_t = torch.tensor([local_pool], dtype=torch.int64, device=device)
            pool_t = self.accelerator.reduce(pool_t, reduction="sum")
            total_pool = int(pool_t.item())
        else:
            total_pool = local_pool

        use_global_pool = (world_size == 1) or (total_pool <= cfg.max_pool)
        logger.debug(
            f"[retrieval_metrics_eval] local_pool={local_pool}, "
            f"total_pool={total_pool}, max_pool={cfg.max_pool}, "
            f"strategy={'global_all_gather' if use_global_pool else 'per_rank_reduce'}"
        )

        # ----- 4. Gather across ranks via Accelerate primitives -----
        if use_global_pool and world_size > 1:
            # Pair ids are local to each rank; offset by cumulative pair-id
            # count from preceding ranks to keep the global namespace unique.
            local_count_t = torch.tensor(
                [int(next_pair_id)], dtype=torch.int64, device=device,
            )
            all_counts = self.accelerator.gather(local_count_t)  # [world_size]
            offsets = torch.zeros(world_size, dtype=torch.int64, device=device)
            for r in range(1, world_size):
                offsets[r] = offsets[r - 1] + all_counts[r - 1]
            my_offset = int(offsets[self.accelerator.process_index].item())
            fact_pair_ids_t = torch.where(
                fact_pair_ids_t >= 0, fact_pair_ids_t + my_offset, fact_pair_ids_t,
            )
            q_pair_ids_t = torch.where(
                q_pair_ids_t >= 0, q_pair_ids_t + my_offset, q_pair_ids_t,
            )

            # accelerator.pad_across_processes pads along dim=0 to the max
            # length on any rank, then accelerator.gather concatenates along
            # dim 0. We then slice each rank's contribution using gathered
            # lengths to drop the padding.
            local_fact_n = torch.tensor([fact_vecs.size(0)], dtype=torch.int64, device=device)
            local_q_n = torch.tensor([q_vecs.size(0)], dtype=torch.int64, device=device)
            fact_lens = self.accelerator.gather(local_fact_n)  # [world_size]
            q_lens = self.accelerator.gather(local_q_n)  # [world_size]

            fact_vecs_padded = self.accelerator.pad_across_processes(fact_vecs, dim=0, pad_index=0)
            q_vecs_padded = self.accelerator.pad_across_processes(q_vecs, dim=0, pad_index=0)
            fact_ids_padded = self.accelerator.pad_across_processes(fact_pair_ids_t, dim=0, pad_index=-1)
            q_ids_padded = self.accelerator.pad_across_processes(q_pair_ids_t, dim=0, pad_index=-1)

            fact_vecs_all = self.accelerator.gather(fact_vecs_padded)  # [world_size*pad, D]
            q_vecs_all = self.accelerator.gather(q_vecs_padded)
            fact_ids_all = self.accelerator.gather(fact_ids_padded)
            q_ids_all = self.accelerator.gather(q_ids_padded)

            # Reshape gathered tensor to [world_size, pad, D] then take fact_lens[r] rows from each.
            pad_f = fact_vecs_padded.size(0)
            pad_q = q_vecs_padded.size(0)
            fact_chunks = []
            fact_id_chunks = []
            for r in range(world_size):
                n = int(fact_lens[r].item())
                fact_chunks.append(fact_vecs_all[r * pad_f: r * pad_f + n])
                fact_id_chunks.append(fact_ids_all[r * pad_f: r * pad_f + n])
            q_chunks = []
            q_id_chunks = []
            for r in range(world_size):
                n = int(q_lens[r].item())
                q_chunks.append(q_vecs_all[r * pad_q: r * pad_q + n])
                q_id_chunks.append(q_ids_all[r * pad_q: r * pad_q + n])
            fact_vecs = torch.cat(fact_chunks, dim=0) if fact_chunks else fact_vecs
            q_vecs = torch.cat(q_chunks, dim=0) if q_chunks else q_vecs
            fact_pair_ids_t = torch.cat(fact_id_chunks, dim=0) if fact_id_chunks else fact_pair_ids_t
            q_pair_ids_t = torch.cat(q_id_chunks, dim=0) if q_id_chunks else q_pair_ids_t

        # Move to CPU numpy for FAISS.
        fact_np = np.ascontiguousarray(
            fact_vecs.detach().cpu().numpy(), dtype=np.float32,
        )
        q_np = np.ascontiguousarray(
            q_vecs.detach().cpu().numpy(), dtype=np.float32,
        )
        fact_pair_ids_np = fact_pair_ids_t.detach().cpu().numpy().astype(np.int64)
        q_pair_ids_np = q_pair_ids_t.detach().cpu().numpy().astype(np.int64)

        gpu_id = self.accelerator.local_process_index if cfg.use_gpu_index else None

        def _compute_for_direction(
                query_np: np.ndarray,
                query_pair_ids: np.ndarray,
                db_np: np.ndarray,
                db_pair_ids: np.ndarray,
        ) -> tuple[float, float, float, int]:
            db_pid_to_row = {
                int(pid): row for row, pid in enumerate(db_pair_ids) if pid != -1
            }
            valid_rows: list[int] = []
            gold_rows: list[int] = []
            for q_row, q_pid in enumerate(query_pair_ids):
                if q_pid == -1:
                    continue
                gold = db_pid_to_row.get(int(q_pid))
                if gold is None:
                    continue
                valid_rows.append(q_row)
                gold_rows.append(gold)
            if not valid_rows:
                return 0.0, 0.0, 0.0, 0
            q_sub = np.ascontiguousarray(query_np[valid_rows], dtype=np.float32)
            gold_arr = np.asarray(gold_rows, dtype=np.int64)
            # Clear GPU memory immediately before each FAISS index
            # construction (one call to compute_retrieval_metrics builds one
            # index over db_np).
            gc.collect()
            torch.cuda.empty_cache()
            mrr, ap_k, r1 = compute_retrieval_metrics(
                query_vectors=q_sub,
                db_vectors=db_np,
                gold_ids=gold_arr,
                top_k=cfg.top_k,
                gpu_id=gpu_id,
            )
            return mrr, ap_k, r1, len(valid_rows)

        # ----- 5. Compute and log -----
        if use_global_pool:
            if is_main:
                mrr_f2q, ap_f2q, r1_f2q, _ = _compute_for_direction(
                    fact_np, fact_pair_ids_np, q_np, q_pair_ids_np,
                )
                mrr_q2f, ap_q2f, r1_q2f, _ = _compute_for_direction(
                    q_np, q_pair_ids_np, fact_np, fact_pair_ids_np,
                )
                metrics = {
                    "retrieval_eval/mrr_f2q": mrr_f2q,
                    "retrieval_eval/ap10_f2q": ap_f2q,
                    "retrieval_eval/recall1_f2q": r1_f2q,
                    "retrieval_eval/mrr_q2f": mrr_q2f,
                    "retrieval_eval/ap10_q2f": ap_q2f,
                    "retrieval_eval/recall1_q2f": r1_q2f,
                    "retrieval_eval/num_facts": int(fact_np.shape[0]),
                    "retrieval_eval/num_questions": int(q_np.shape[0]),
                }
                if not self.config.logging.disable:
                    wandb.log(metrics, step=self.global_step)
                logger.info(
                    f"[retrieval_metrics_eval] step={self.global_step} "
                    f"f2q MRR={mrr_f2q:.4f} AP@{cfg.top_k}={ap_f2q:.4f} R@1={r1_f2q:.4f} "
                    f"q2f MRR={mrr_q2f:.4f} AP@{cfg.top_k}={ap_q2f:.4f} R@1={r1_q2f:.4f} "
                    f"facts={fact_np.shape[0]} questions={q_np.shape[0]}"
                )
        else:
            # Per-rank metrics. Reduce metric scalars with mean, count scalars
            # with sum. Build two separate tensors.
            mrr_f2q, ap_f2q, r1_f2q, _ = _compute_for_direction(
                fact_np, fact_pair_ids_np, q_np, q_pair_ids_np,
            )
            mrr_q2f, ap_q2f, r1_q2f, _ = _compute_for_direction(
                q_np, q_pair_ids_np, fact_np, fact_pair_ids_np,
            )
            metric_scalars = torch.tensor(
                [mrr_f2q, ap_f2q, r1_f2q, mrr_q2f, ap_q2f, r1_q2f],
                dtype=torch.float64, device=device,
            )
            count_scalars = torch.tensor(
                [float(fact_np.shape[0]), float(q_np.shape[0])],
                dtype=torch.float64, device=device,
            )
            metric_scalars = self.accelerator.reduce(metric_scalars, reduction="mean")
            count_scalars = self.accelerator.reduce(count_scalars, reduction="sum")
            if is_main:
                metrics = {
                    "retrieval_eval/mrr_f2q": float(metric_scalars[0]),
                    "retrieval_eval/ap10_f2q": float(metric_scalars[1]),
                    "retrieval_eval/recall1_f2q": float(metric_scalars[2]),
                    "retrieval_eval/mrr_q2f": float(metric_scalars[3]),
                    "retrieval_eval/ap10_q2f": float(metric_scalars[4]),
                    "retrieval_eval/recall1_q2f": float(metric_scalars[5]),
                    "retrieval_eval/num_facts": int(count_scalars[0].item()),
                    "retrieval_eval/num_questions": int(count_scalars[1].item()),
                }
                if not self.config.logging.disable:
                    wandb.log(metrics, step=self.global_step)
                logger.info(
                    f"[retrieval_metrics_eval] (per-rank-reduce) "
                    f"step={self.global_step} "
                    f"f2q MRR={metrics['retrieval_eval/mrr_f2q']:.4f} "
                    f"q2f MRR={metrics['retrieval_eval/mrr_q2f']:.4f}"
                )

    def _run_full_eval_during_training(self) -> None:
        """Procedure B — mirror full_eval.py's COLMLM flow in-loop.

        Runs on ALL ranks: each rank does its share of forward-pass work
        (static PPL, background-index embedding extraction, dynamic
        replacement, dynamic PPL); collective primitives (all-reduce,
        all_gather_object) combine the per-rank outputs. Rank-0 alone owns
        scratch-dir creation, index finalization, annotation writing, W&B
        logging, and final cleanup.

        Uses an ad-hoc ``RetrieverCheckpoint`` view of the trainer's
        in-memory model. The per-step scratch dir lives under
        ``<scratch_dir or output_dir>/full_eval_during_training/step-<N>/``.

        Logs the following keys on rank-0 only:
            full_eval/static_perplexity
            full_eval/normalized_perplexity
            full_eval/dynamic_perplexity              (omitted when skip_dynamic=True)
            full_eval/dynamic_normalized_perplexity   (omitted when skip_dynamic=True)
        """
        from annotation.annotate.sharded_cache import ShardedAnnotationsOutput
        from annotation.training.dataset_utils import load_generative_dataset
        from lmlm.eval.batched_retriever_dynamic_replace import (
            BatchedRetrieverDynamicReplaceConfig,
            process_all_samples_batched,
        )
        from lmlm.eval.compute_perplexity import (
            ModelType, PerplexityConfig, run_perplexity_sharded,
        )
        from lmlm.index.build_index import (
            IndexBuildConfig, RetrieverBuildConfig,
            _finalize_retriever_index,
        )
        from lmlm.index.embed import extract_retriever_embeddings
        from lmlm.index.loader import load_index
        from lmlm.colmlm.checkpoint import (
            RetrieverCheckpoint, RetrieverTokenIds,
        )

        cfg = self.config.full_eval_during_training
        device = self.accelerator.device
        rank = self.accelerator.process_index
        world_size = self.accelerator.num_processes
        is_main = self.accelerator.is_main_process

        # Pre-init so the `finally` cleanup never runs against an unbound name.
        scratch_dir: Path | None = None

        # All-ranks structure:
        #   1. Pre-flight check (symmetric — same model on every rank).
        #   2. Rank-0 creates scratch_dir; barrier; all ranks read it.
        #   3. Sharded static PPL — all-reduce of running sums.
        #   4. Sharded index-embedding extraction — all_gather_object of entries;
        #      rank-0 finalizes + writes; barrier; all ranks load_index.
        #   5. Sharded dynamic replacement — all_gather_object of per-sample
        #      reconstructed texts; rank-0 writes the annotation shards.
        #   6. Sharded dynamic PPL — all-reduce of running sums.
        #   7. Rank-0 logs. Barrier. Rank-0 cleanup. Final barrier.
        #
        # Failure isolation: this method is wrapped in try/except in the
        # dispatcher. We assume failures (OOM, config mismatch) are symmetric
        # across ranks (the model is identical); a truly rank-asymmetric
        # failure would deadlock at the next collective, which is the same
        # risk Procedure A accepts. raise_on_eval_error=True lets the user
        # surface failures for debugging.
        try:
            unwrapped_model = self.accelerator.unwrap_model(self.model)
            ckpt = RetrieverCheckpoint(
                model=unwrapped_model,
                tokenizer=self.tokenizer,
                token_ids=RetrieverTokenIds.from_tokenizer(self.tokenizer),
            )

            scratch_root = (
                cfg.scratch_dir if cfg.scratch_dir is not None
                else Path(self.config.output_dir) / "full_eval_during_training"
            )
            scratch_dir = Path(scratch_root) / f"step-{self.global_step}"
            index_dir = scratch_dir / "index"
            dyn_dir = scratch_dir / "dynamic_dataset"

            if is_main:
                if scratch_dir.exists():
                    shutil.rmtree(scratch_dir)
                scratch_dir.mkdir(parents=True, exist_ok=False)
                logger.info(
                    f"[full_eval_during_training] step={self.global_step} "
                    f"scratch={scratch_dir} world_size={world_size}"
                )
            self.accelerator.wait_for_everyone()

            # ----- 1. Static + normalized PPL (sharded) -----
            self.model.eval()
            ppl_cfg = PerplexityConfig(
                model_path="<in-memory>",  # unused by run_perplexity
                dataset_path=cfg.target_dataset_path,
                model_type=ModelType.COLMLM,
                batch_size=cfg.ppl_batch_size,
                max_seq_length=cfg.max_seq_length,
                torch_dtype=self.config.modeling.model.torch_dtype,
                trust_remote_code=self.config.modeling.model.trust_remote_code,
                attn_implementation=self.config.modeling.model.attn_implementation,
                annotated_text_column=cfg.annotated_text_column,
                num_workers=cfg.ppl_num_workers,
                device=str(device),
            )
            static_results = run_perplexity_sharded(
                ckpt.model, ckpt.tokenizer, ckpt.token_ids, ppl_cfg, device,
                rank=rank, world_size=world_size,
            )
            gc.collect()
            torch.cuda.empty_cache()

            log_payload: dict[str, float] = {
                "full_eval/static_perplexity": static_results["static_perplexity"],
                "full_eval/normalized_perplexity": static_results["normalized_perplexity"],
            }

            if cfg.skip_dynamic:
                if is_main and not self.config.logging.disable:
                    wandb.log(log_payload, step=self.global_step)
                return

            # ----- 2. Build index (sharded, finalize on rank-0) unless prebuilt -----
            if cfg.prebuilt_index_path is not None:
                if is_main:
                    logger.warning(
                        f"[full_eval_during_training] using prebuilt_index_path="
                        f"{cfg.prebuilt_index_path}; dynamic-PPL will be STALE if the "
                        f"index was built from a different model snapshot."
                    )
                actual_index_path = cfg.prebuilt_index_path
            else:
                ids_texts_df = load_generative_dataset(cfg.background_dataset_path)
                bg_ids_full = (
                    ids_texts_df["id"].astype(str).tolist()
                    if "id" in ids_texts_df.columns
                    else [str(i) for i in ids_texts_df.index]
                )
                bg_texts_full = ids_texts_df[cfg.annotated_text_column].tolist()
                # Row-stride sharding: rank r processes items r, r+W, r+2W, ...
                bg_ids = bg_ids_full[rank::world_size]
                bg_texts = bg_texts_full[rank::world_size]

                local_entries = extract_retriever_embeddings(
                    sample_ids=bg_ids,
                    annotated_texts=bg_texts,
                    ckpt=ckpt,
                    max_seq_length=cfg.max_seq_length,
                    batch_size=cfg.retriever.index_batch_size,
                    num_workers=cfg.index_num_workers,
                )
                retriever_sub = RetrieverBuildConfig(
                    model_path="<in-memory>",
                    torch_dtype=self.config.modeling.model.torch_dtype,
                    trust_remote_code=self.config.modeling.model.trust_remote_code,
                    attn_implementation=self.config.modeling.model.attn_implementation,
                    max_seq_length=cfg.max_seq_length,
                    device=str(device),
                    batch_size=cfg.retriever.index_batch_size,
                )
                build_cfg = IndexBuildConfig(
                    dataset_path=cfg.background_dataset_path,
                    output_path=index_dir,
                    annotated_text_column=cfg.annotated_text_column,
                    num_workers=cfg.index_num_workers,
                    index=cfg.index_build_settings,
                    retriever=retriever_sub,
                )

                # Gather per-rank entry lists. Pickling list[RetrieverIndexEntry]
                # is cheap — vectors are small numpy arrays.
                all_entry_lists = _all_gather_object_lists(local_entries, world_size)
                entries = [e for sub in all_entry_lists for e in sub]

                if not entries:
                    if is_main:
                        logger.warning(
                            "[full_eval_during_training] no entries extracted; "
                            "skipping dynamic step."
                        )
                        if not self.config.logging.disable:
                            wandb.log(log_payload, step=self.global_step)
                    return

                if is_main:
                    _finalize_retriever_index(
                        entries=entries,
                        config=build_cfg,
                        model_path="<in-memory>",
                    )
                self.accelerator.wait_for_everyone()
                actual_index_path = index_dir

            gc.collect()
            torch.cuda.empty_cache()

            # ----- 3. Dynamic replacement (sharded) -----
            # Each rank loads the index from disk (cheap; ~110k vectors).
            index = load_index(actual_index_path, cfg.index_load)

            df = load_generative_dataset(cfg.target_dataset_path)
            all_samples: list[dict] = []
            for idx in range(len(df)):
                row = df.iloc[idx]
                ann = row[cfg.annotated_text_column]
                orig = row.get(cfg.text_column, "")
                sid = str(row.get("id", idx))
                if not ann:
                    continue
                all_samples.append({
                    "sample_id": sid,
                    "annotated_text": ann,
                    "original_text": orig,
                })

            local_samples = all_samples[rank::world_size]

            batched_cfg = BatchedRetrieverDynamicReplaceConfig(
                model_path="<in-memory>",
                dataset_path=cfg.target_dataset_path,
                index_path=actual_index_path,
                output_path=dyn_dir,
                annotated_text_column=cfg.annotated_text_column,
                text_column=cfg.text_column,
                max_seq_length=cfg.max_seq_length,
                torch_dtype=self.config.modeling.model.torch_dtype,
                trust_remote_code=self.config.modeling.model.trust_remote_code,
                attn_implementation=self.config.modeling.model.attn_implementation,
                device=str(device),
                retrieval_top_k=cfg.retrieval_top_k,
                similarity_threshold=cfg.similarity_threshold,
                drop_below_threshold_facts=cfg.drop_below_threshold_facts,
                index=cfg.index_load,
                batch_size=cfg.retriever.dynamic_batch_size,
            )

            local_result_texts = process_all_samples_batched(
                checkpoint=ckpt,
                all_sample_data=local_samples,
                index=index,
                config=batched_cfg,
                device=device,
            )
            # Pair each rank's local result texts with the original sample_ids
            # to keep them aligned across the gather.
            local_pairs = [
                (s["sample_id"], s["original_text"], t)
                for s, t in zip(local_samples, local_result_texts)
            ]
            del index
            gc.collect()
            torch.cuda.empty_cache()

            # Gather to rank-0 and write annotations there.
            all_pair_lists = _all_gather_object_lists(local_pairs, world_size)
            if is_main:
                output = ShardedAnnotationsOutput(output_dir=dyn_dir)
                output.save_llm_details({
                    "mode": "retriever_batched_inloop",
                    "global_step": self.global_step,
                    "index_path": str(actual_index_path),
                    "world_size": world_size,
                })
                new_annotations: dict[str, dict] = {}
                for sub in all_pair_lists:
                    for sid, orig, new_text in sub:
                        if new_text is None:
                            continue
                        new_annotations[sid] = {
                            "text": orig,
                            "annotated_text": new_text,
                        }
                        if len(new_annotations) >= 100:
                            output.save_annotations(new_annotations)
                            new_annotations = {}
                if new_annotations:
                    output.save_annotations(new_annotations)
            # All ranks must wait for the writes to land before reading them
            # back in the dynamic-PPL phase.
            self.accelerator.wait_for_everyone()

            # ----- 4. Dynamic PPL (sharded) -----
            dyn_ppl_cfg = PerplexityConfig(
                model_path="<in-memory>",
                dataset_path=dyn_dir,
                model_type=ModelType.COLMLM,
                batch_size=cfg.ppl_batch_size,
                max_seq_length=cfg.max_seq_length,
                torch_dtype=self.config.modeling.model.torch_dtype,
                trust_remote_code=self.config.modeling.model.trust_remote_code,
                attn_implementation=self.config.modeling.model.attn_implementation,
                annotated_text_column=cfg.annotated_text_column,
                num_workers=cfg.ppl_num_workers,
                device=str(device),
            )
            dynamic_results = run_perplexity_sharded(
                ckpt.model, ckpt.tokenizer, ckpt.token_ids, dyn_ppl_cfg, device,
                rank=rank, world_size=world_size,
            )
            log_payload.update({
                "full_eval/dynamic_perplexity": dynamic_results["static_perplexity"],
                "full_eval/dynamic_normalized_perplexity": dynamic_results["normalized_perplexity"],
            })

            if is_main:
                if not self.config.logging.disable:
                    wandb.log(log_payload, step=self.global_step)
                logger.info(
                    f"[full_eval_during_training] step={self.global_step} "
                    f"static={log_payload['full_eval/static_perplexity']:.4f} "
                    f"normalized={log_payload['full_eval/normalized_perplexity']:.4f} "
                    f"dynamic={log_payload.get('full_eval/dynamic_perplexity', float('nan')):.4f}"
                )
        finally:
            # All ranks reach this point. Rank-0 owns disk cleanup; other
            # ranks just wait at the trailing barrier. Sequencing: cleanup
            # AFTER the barrier prevents rank-0 from deleting while other
            # ranks are still reading (e.g. during dyn-PPL).
            self.accelerator.wait_for_everyone()
            if is_main and cfg.cleanup and scratch_dir is not None and scratch_dir.exists():
                shutil.rmtree(scratch_dir, ignore_errors=True)
            self.accelerator.wait_for_everyone()

    def _save_checkpoint(self) -> None:
        """Save model checkpoint.

        _get_data_state_for_checkpoint uses dist.all_gather_object which
        requires ALL ranks to participate, so call it before gating on
        is_main_process.
        """
        data_state = self._get_data_state_for_checkpoint(epoch=self._current_epoch)

        if not self.accelerator.is_main_process:
            return

        output_dir = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        logger.info(f"Saving checkpoint to {output_dir}")
        self._save_checkpoint_to(output_dir, data_state=data_state)
        self._cleanup_old_checkpoints()

    def _save_checkpoint_to(self, output_dir: Path, data_state: dict) -> None:
        """Save checkpoint to the given directory."""
        output_dir.mkdir(parents=True, exist_ok=True)

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        unwrapped_model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        # Save optimizer and scheduler state
        torch.save(
            {
                "optimizer": self.optimizer.state_dict(),
                "lr_scheduler": self.lr_scheduler.state_dict(),
                "global_step": self.global_step,
            },
            output_dir / "training_state.pt",
        )

        # Save checkpoint metadata
        meta = CheckpointMeta(
            global_step=self.global_step,
            max_steps=self.num_update_steps,
            learning_rate=self.config.optimizer.learning_rate,
            lr_scheduler_type=self.config.optimizer.lr_scheduler_type.value,
            wandb_run_id=wandb.run.id if wandb.run else None,
            wandb_project=wandb.run.project if wandb.run else None,
            wandb_entity=wandb.run.entity if wandb.run else None,
            output_dir=str(self.config.output_dir),
            data_state=data_state,
            data_dir=str(self.config.data.train_data_dir),
        )
        meta.save(output_dir)

    def _save_permanent_checkpoint(self) -> None:
        """Save a permanent checkpoint that is never deleted by rolling cleanup.

        _get_data_state_for_checkpoint uses dist.all_gather_object which
        requires ALL ranks to participate, so call it before gating on
        is_main_process.
        """
        data_state = self._get_data_state_for_checkpoint(epoch=self._current_epoch)

        if not self.accelerator.is_main_process:
            return

        prefix = self.config.permanent_checkpoints.prefix
        perm_dir = Path(self.config.output_dir) / f"{prefix}-{self.global_step}"

        # If a regular checkpoint was just saved at this step, copy it
        regular_dir = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        if regular_dir.exists():
            if not perm_dir.exists():
                shutil.copytree(regular_dir, perm_dir)
                logger.info(f"Saved permanent checkpoint: {perm_dir}")
        else:
            # Save directly (permanent step does not align with regular save)
            self._save_checkpoint_to(perm_dir, data_state=data_state)
            logger.info(f"Saved permanent checkpoint: {perm_dir}")

    def _get_data_state_for_checkpoint(self, epoch: int = 0) -> dict:
        """Collect data state from all ranks for checkpoint saving.

        Uses per-epoch sample counts for exhausted shard computation
        so that only the current epoch's consumption determines which
        shards are exhausted.

        The persisted ``epoch`` is the cross-rank MAX of ``epoch``.
        Under count-based bumping, ranks may briefly disagree (rank 0
        has bumped to ``N+1`` while rank 1 is still finishing ``N``);
        MAX skips at most ~one step's worth of epoch-N stragglers on
        lagging ranks, which are revisited on later passes since the
        dataset recurs.  See
        ``DataStateTrackingCallback.get_state_dict`` for the full
        rationale.

        Args:
            epoch: Current training epoch (from the training loop
                counter).  May be the per-rank value; this method
                reduces it to the cross-rank MAX before persisting.
        """
        if self.accelerator.num_processes > 1:
            all_epoch_counts: list[int | None] = [None] * self.accelerator.num_processes
            dist.all_gather_object(all_epoch_counts, self._epoch_samples_consumed)
            per_rank_epoch_samples = list(all_epoch_counts)
            # Also gather total for informational purposes
            all_total: list[int | None] = [None] * self.accelerator.num_processes
            dist.all_gather_object(all_total, self._total_samples_consumed)
            total = sum(all_total)
            # Cross-rank MAX of epoch: see docstring for the
            # MAX-vs-MIN trade-off.
            all_epochs: list[int | None] = [None] * self.accelerator.num_processes
            dist.all_gather_object(all_epochs, epoch)
            persisted_epoch = max(all_epochs)
        else:
            per_rank_epoch_samples = [self._epoch_samples_consumed]
            total = self._total_samples_consumed
            persisted_epoch = epoch

        data_state = {
            "total_samples_consumed": total,
            "epoch_samples_consumed": sum(per_rank_epoch_samples),
            "world_size": self.accelerator.num_processes,
            "epoch": persisted_epoch,
        }

        # Compute exhausted shards using per-epoch sample counts.  The
        # ``epoch`` here MUST match the persisted ``epoch`` so the
        # shuffle seed used here is the same one that will be used on
        # resume.
        if self._train_dataset is not None:
            num_workers = self.config.data.num_workers
            num_process_shards = len(
                self._train_dataset.shard_files[
                    self.accelerator.process_index :: self.accelerator.num_processes
                ]
            )
            num_workers = min(num_workers, num_process_shards)
            num_workers = max(1, num_workers)

            exhausted = self._train_dataset.compute_exhausted_shards(
                per_rank_samples=per_rank_epoch_samples,
                num_workers_per_rank=num_workers,
                threshold=self.config.data.shard_exhaustion_threshold,
                epoch=persisted_epoch,
            )
            data_state["exhausted_shards"] = exhausted

        return data_state

    def _cleanup_old_checkpoints(self) -> None:
        limit = self.config.training.save_total_limit
        if limit is None or limit <= 0:
            return

        output_dir = Path(self.config.output_dir)
        # glob("checkpoint-*") only matches rolling checkpoints, NOT permanent
        # checkpoints (which use "permanent-checkpoint-*" prefix).
        checkpoints = sorted(
            output_dir.glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[1]),
        )

        while len(checkpoints) > limit:
            oldest = checkpoints.pop(0)
            logger.info(f"Removing old checkpoint: {oldest}")
            shutil.rmtree(oldest)
