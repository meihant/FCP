"""LMLM Asker training script using HuggingFace TRL's SFTTrainer.

Trains a causal LM to generate questions for each fact span in annotated text.
The model learns to produce <FACT>question</QUESTION> before each fact's
teacher-forced retrieved answer (then </FACT>), and continues with the in-text
span freely (no closing-span marker). The loss is NOT computed on the
teacher-forced answer tokens (between </QUESTION> and </FACT>).

Fine-grained metrics are logged for each token role:
- fact_start, question_end, question_content, rest (trained)
- answer_content (logged but NOT trained)
- </FACT> tokens are force-decoded at inference, so they are ignored in loss
  and have no dedicated per-role metric.

Supports multi-GPU training via Accelerator.

Usage:
    # Single GPU
    uv run python -m lmlm.lmlm_asker.train --config_path path/to/config.yaml

    # Multi-GPU via accelerate
    uv run accelerate launch -m lmlm.lmlm_asker.train --config_path path/to/config.yaml
"""

import gc
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Optional, NamedTuple

import pyrallis
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list, set_seed
from loguru import logger
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
    TrainerCallback,
)
from transformers.trainer_callback import ProgressCallback
from trl import SFTTrainer, SFTConfig

from annotation.training.common import init_logging
from annotation.training.dataset_utils import log_dataloader_samples_to_wandb
from lmlm.modeling_format import (
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    QUESTION_END_TOKEN,
    ALL_ANNOTATION_TOKENS,
)
from lmlm.dataset_base import SyncedDataLoader
from lmlm.lmlm_asker.config import LMLMAskerConfig
from lmlm.lmlm_asker.dataset import (
    LMLMAskerStreamingDataset,
    LMLMAskerDataCollator,
    MASK_NAMES,
)
from lmlm.training_common import CooldownScheduleConfig, DataStateTrackingCallback, CheckpointMeta


def _apply_liger_kernel_for_model(model_type: str) -> None:
    """Apply Liger kernel monkey-patches for the given model type.

    Must be called *before* model instantiation so that the patched
    classes are used when building the model.
    """
    from liger_kernel.transformers import _apply_liger_kernel
    _apply_liger_kernel(model_type)


class ClearCacheCallback(TrainerCallback):
    """Free GPU memory before eval and when resuming training to avoid OOM from torch.compile cache buildup."""

    def __init__(self):
        self._just_evaluated = False

    def on_evaluate(self, args, state, control, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        self._just_evaluated = True

    def on_step_begin(self, args, state, control, **kwargs):
        if self._just_evaluated:
            gc.collect()
            torch.cuda.empty_cache()
            self._just_evaluated = False


class IterableEvalProgressbarCallback(ProgressCallback):
    def __init__(self, num_eval_samples: Optional[int], eval_batch_size: int, **kwargs):
        super().__init__(**kwargs)
        self.num_eval_samples = num_eval_samples
        self.eval_batch_size = eval_batch_size
        self.num_eval_steps = num_eval_samples // eval_batch_size if num_eval_samples is not None else None

    def on_prediction_step(self, args, state, control, eval_dataloader=None, **kwargs):
        if state.is_world_process_zero:
            if self.prediction_bar is None:
                self.prediction_bar = tqdm(
                    total=self.num_eval_steps, leave=self.training_bar is None, dynamic_ncols=True,
                    desc="Evaluation"
                )
            self.prediction_bar.update(1)


def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "bfloat16":
        return torch.bfloat16
    if dtype_str == "float16":
        return torch.float16
    return torch.float32


def _build_model(config: LMLMAskerConfig) -> AutoModelForCausalLM:
    """Initialize the model according to config.model init mode."""
    torch_dtype = _get_torch_dtype(config.model.torch_dtype)
    attn_impl = config.model.attn_implementation

    if config.model.finetune_checkpoint is not None:
        model = AutoModelForCausalLM.from_pretrained(
            config.model.finetune_checkpoint,
            dtype=torch_dtype,
            trust_remote_code=config.model.trust_remote_code,
            attn_implementation=attn_impl,
        )
    else:
        source = (
            config.model.architecture_name_or_path
            if config.model.architecture_name_or_path is not None
            else str(config.model.model_config_path)
        )
        arch_config = AutoConfig.from_pretrained(
            source,
            trust_remote_code=config.model.trust_remote_code,
            dtype=torch_dtype
        )
        if attn_impl is not None:
            arch_config._attn_implementation = attn_impl
        model = AutoModelForCausalLM.from_config(arch_config)
    return model


def _init_wandb(config: LMLMAskerConfig, resume_meta: CheckpointMeta | None = None) -> None:
    """Initialize wandb on the main process."""
    from lmlm.training_common import ResumeMode

    if not config.logging.disable:
        config.logging.output_parent_dir.mkdir(exist_ok=True, parents=True)

    is_continuing = config.resume.mode == ResumeMode.CONTINUE
    if is_continuing and resume_meta is not None and not config.resume.new_wandb_run:
        wandb_resume = "must"
        wandb_id = resume_meta.wandb_run_id
        wandb_name = None
    else:
        wandb_resume = "never"
        wandb_id = config.logging.wandb_run_id
        wandb_name = config.logging.wandb_run_name

    # noinspection PyTypeChecker
    wandb.init(
        project=config.logging.wandb_project_name,
        reinit=True,
        name=wandb_name,
        id=wandb_id,
        tags=config.logging.wandb_tags,
        job_type=config.logging.wandb_job_type,
        entity=config.logging.wandb_entity,
        dir=str(config.logging.output_parent_dir / config.logging.wandb_project_name),
        mode="disabled" if config.logging.disable else None,
        resume=wandb_resume,
    )

    if not is_continuing or config.resume.new_wandb_run:
        config.set_output_dir_to_wandb_run_name()

    wandb.config.update({"raw_config": pyrallis.encode(config)}, allow_val_change=True)
    from lmlm.training_common import log_config_artifact
    log_config_artifact(config)
    wandb.define_metric("train/global_step")
    wandb.define_metric("*", step_metric="train/global_step", step_sync=True)

    if resume_meta is not None and wandb_resume == "never":
        from lmlm.training_common import (
            copy_wandb_history_to_current_run,
            resolve_wandb_history_source,
        )
        source_run_path = resolve_wandb_history_source(config.resume, resume_meta)
        if source_run_path is not None:
            copy_wandb_history_to_current_run(
                source_run_path=source_run_path,
                max_step=resume_meta.global_step,
            )


def setup_tokenizer(
        model_name_or_path: str,
        trust_remote_code: bool = False,
) -> tuple[PreTrainedTokenizer | PreTrainedTokenizerFast, dict[str, int]]:
    """Load tokenizer and add annotation special tokens.

    Returns:
        (tokenizer, token_ids) where token_ids maps role names to their IDs.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.add_special_tokens({"additional_special_tokens": ALL_ANNOTATION_TOKENS})

    token_ids = {
        "fact_start": tokenizer.convert_tokens_to_ids(FACT_START_TOKEN),
        "fact_end": tokenizer.convert_tokens_to_ids(FACT_END_TOKEN),
        "question_end": tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN),
    }

    return tokenizer, token_ids


# ---------------------------------------------------------------------------
# Fine-grained metric computation
# ---------------------------------------------------------------------------

class ValueAndNumItems(NamedTuple):
    sum_value: float
    num_items: int
    is_loss_for_perplexity: bool = False


# Roles whose training labels are set to -100 (monitored but not trained).
_UNTRAINED_ROLES = {"answer_content"}


def _aggregate_fine_grained_metrics(
        per_token_loss: torch.Tensor,
        trainable_mask: torch.Tensor,
        shifted_masks: dict[str, torch.Tensor],
        can_compute_untrained: bool,
) -> dict[str, ValueAndNumItems]:
    """Split a precomputed per-token CE vector into per-role / static / norm metrics.

    ``per_token_loss`` is CE at every (shifted) position (vs input_ids), same
    shape as ``trainable_mask`` and each shifted mask. Single source of truth
    shared by the materialized-logits path (:func:`compute_fine_grained_metrics`)
    and the Liger fused-CE path (:func:`compute_fine_grained_metrics_fused`), so
    both report identical metrics.
    """
    metrics: dict[str, ValueAndNumItems] = {}

    # Overall trained loss (sanity check against the trainer's loss)
    if trainable_mask.sum() > 0:
        metrics["overall_trainable_loss"] = ValueAndNumItems(
            per_token_loss[trainable_mask].sum().item(),
            trainable_mask.sum().item(),
            is_loss_for_perplexity=True,
        )

    # Per-role metrics
    any_named_mask = torch.zeros_like(trainable_mask, dtype=torch.bool)

    for mask_name, shift_mask in shifted_masks.items():
        if shift_mask.sum() == 0:
            continue

        is_untrained = mask_name in _UNTRAINED_ROLES
        if is_untrained and not can_compute_untrained:
            continue

        any_named_mask |= shift_mask

        role_loss = per_token_loss[shift_mask].sum().item()
        role_count = shift_mask.sum().item()
        key = f"untrained_{mask_name}_loss" if is_untrained else f"{mask_name}_loss"
        metrics[key] = ValueAndNumItems(
            role_loss, role_count, is_loss_for_perplexity=True,
        )

    # "rest" = trainable tokens not belonging to any explicit role
    rest_mask = trainable_mask & ~any_named_mask
    if rest_mask.sum() > 0:
        metrics["rest_loss"] = ValueAndNumItems(
            per_token_loss[rest_mask].sum().item(),
            rest_mask.sum().item(),
            is_loss_for_perplexity=True,
        )

    # --- Common perplexity metrics (for cross-model comparison) ---
    # Static: only original context tokens (everything not in an explicit role
    # rolls into "rest", which now covers the in-text fact span too).
    static_mask = rest_mask
    static_num = int(static_mask.sum().item())
    if static_num > 0:
        metrics["static_ppl_loss"] = ValueAndNumItems(
            per_token_loss[static_mask].sum().item(),
            static_num,
            is_loss_for_perplexity=True,
        )

    # Normalized: all trained tokens' loss, normalized by original context token count
    if trainable_mask.sum() > 0 and static_num > 0:
        metrics["normalized_ppl_loss"] = ValueAndNumItems(
            per_token_loss[trainable_mask].sum().item(),
            static_num,
            is_loss_for_perplexity=True,
        )

    return metrics


def compute_fine_grained_metrics(
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        masks: dict[str, torch.Tensor],
        shift_labels: torch.Tensor | None = None,
) -> dict[str, ValueAndNumItems]:
    """Compute per-token-role loss and perplexity from materialized logits.

    Uses *input_ids* as cross-entropy targets so that loss values are
    available for ALL token positions — including untrained ones
    (answer_content) whose training labels are set to -100.

    Args:
        logits: Raw model output logits  [B, T, V].
        input_ids: Original token IDs    [B, T].
        labels: Training labels (-100 for masked positions)  [B, T].
        masks: Per-token role boolean masks, aligned to the full sequence.
        shift_labels: Pre-shifted labels (e.g. from context/sequence
            parallelism).  When provided, logits and masks are assumed to
            be already aligned with shift_labels and are NOT shifted here.
            Untrained-role metrics are skipped because the original token
            IDs are not available in their shifted form.

    Note — ``overall_trainable_loss`` vs. the trainer's logged ``loss``:
        When ``gradient_accumulation_steps > 1`` the model receives
        ``num_items_in_batch`` (total valid tokens across *all*
        micro-batches) and returns ``sum(losses) / num_items_in_batch``.
        The metric here instead divides by the number of valid tokens in
        the *current* micro-batch, so the per-step values will differ.
        After the ``log()`` method aggregates across micro-batches
        (sum-of-sums / sum-of-counts) the final logged value matches.
    """
    if shift_labels is not None:
        # Pre-shifted (context / sequence parallelism): logits are already
        # aligned with shift_labels — do NOT shift logits.
        shift_logits = logits.float().contiguous()
        trainable_mask = shift_labels != -100
        # We don't have a shifted version of input_ids, so we can only
        # compute loss for trainable positions (where shift_labels != -100).
        targets = shift_labels.clone()
        targets[~trainable_mask] = 0  # placeholder; these positions are masked out below
        shifted_masks = {k: v[..., 1:].contiguous() for k, v in masks.items()}
        can_compute_untrained = False
    else:
        shift_logits = logits[..., :-1, :].float().contiguous()
        targets = input_ids[..., 1:].contiguous()
        trainable_mask = labels[..., 1:].contiguous() != -100
        shifted_masks = {k: v[..., 1:].contiguous() for k, v in masks.items()}
        can_compute_untrained = True

    loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
    per_token_loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        targets.view(-1),
    ).view(targets.shape)

    return _aggregate_fine_grained_metrics(
        per_token_loss, trainable_mask, shifted_masks, can_compute_untrained,
    )


def compute_fine_grained_metrics_fused(
        hidden_states: torch.Tensor,
        lm_head_weight: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        masks: dict[str, torch.Tensor],
        lm_head_bias: torch.Tensor | None = None,
) -> dict[str, ValueAndNumItems]:
    """Per-role metrics WITHOUT materializing the [B, T, V] logits matrix.

    Same contract as :func:`compute_fine_grained_metrics` (non-shift branch:
    CE vs input_ids at every shifted position so untrained-role losses are
    available), but takes the post-norm ``hidden_states`` + ``lm_head`` weight
    and uses Liger's fused linear+CE kernel with ``reduction="none"`` to get the
    per-token CE vector directly — the full logits tensor never exists (the
    kernel chunks over the vocab). Used only on the fused-CE metric-cadence /
    eval passes, under no_grad.
    """
    from liger_kernel.transformers.functional import liger_fused_linear_cross_entropy

    # NTP shift: hidden[..., :-1] predicts input_ids[..., 1:].
    shift_hidden = hidden_states[..., :-1, :].contiguous()
    targets = input_ids[..., 1:].contiguous()
    trainable_mask = labels[..., 1:].contiguous() != -100
    shifted_masks = {k: v[..., 1:].contiguous() for k, v in masks.items()}

    flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
    flat_targets = targets.reshape(-1)
    # Match the kernel input dtype (hidden is bf16/fp16 under autocast) so the
    # linear matmul mirrors the model's own (autocast) lm_head matmul.
    weight = lm_head_weight.to(flat_hidden.dtype)
    bias = lm_head_bias.to(flat_hidden.dtype) if lm_head_bias is not None else None

    out = liger_fused_linear_cross_entropy(
        flat_hidden, weight, flat_targets,
        bias=bias, ignore_index=-1, reduction="none",
    )
    per_token_ce = out.loss if hasattr(out, "loss") else (out[0] if isinstance(out, tuple) else out)
    per_token_loss = per_token_ce.view(targets.shape)

    return _aggregate_fine_grained_metrics(
        per_token_loss, trainable_mask, shifted_masks, can_compute_untrained=True,
    )


# ---------------------------------------------------------------------------
# Custom SFTTrainer
# ---------------------------------------------------------------------------

class LMLMAskerTrainer(SFTTrainer):
    """SFTTrainer extended with fine-grained per-role metrics.

    Overrides ``get_train_dataloader`` to wrap with :class:`SyncedDataLoader`
    so that all ranks stop together when any rank runs out of data.
    """

    def __init__(
            self,
            *args,
            token_ids: dict[str, int] | None = None,
            use_liger_kernel: bool = False,
            use_liger_fused_ce: bool = False,
            per_role_metrics_interval: int = 1,
            disable_accelerate_output_upcast: bool = False,
            cooldown_config: CooldownScheduleConfig | None = None,
            permanent_checkpoint_prefix: str = "permanent-checkpoint",
            data_state_callback: DataStateTrackingCallback | None = None,
            **kwargs,
    ):
        self._cooldown_config = cooldown_config
        self._permanent_checkpoint_prefix = permanent_checkpoint_prefix
        self._data_state_callback = data_state_callback
        super().__init__(*args, **kwargs)
        self.token_ids = token_ids or {}
        self._accumulated_metrics: list[dict[str, ValueAndNumItems]] = []
        self._use_liger_kernel = use_liger_kernel
        self._use_liger_fused_ce = use_liger_fused_ce
        self._per_role_metrics_interval = per_role_metrics_interval
        self._disable_output_upcast = disable_accelerate_output_upcast
        self._upcast_stripped = False
        # Throughput tracking (train/1k_tokens_per_second), updated each log().
        self._tps_last_tokens = 0
        self._tps_last_time: float | None = None

    def _sorted_checkpoints(
        self, output_dir=None, checkpoint_prefix="checkpoint", use_mtime=False
    ) -> list[str]:
        """Override to exclude permanent checkpoints from rotation."""
        perm_prefix = f"/{self._permanent_checkpoint_prefix}-"
        checkpoints = super()._sorted_checkpoints(output_dir, checkpoint_prefix, use_mtime)
        return [c for c in checkpoints if perm_prefix not in c]

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        """Override to use cooldown scheduler when cooldown config is set.

        The cooldown scheduler spans exactly ``cooldown.steps`` update steps
        starting from its own step 0, independent of the checkpoint-restored
        ``global_step`` and of HF's ``args.max_steps``.
        """
        if self._cooldown_config is not None:
            from lmlm.training_common import create_cooldown_scheduler
            optimizer = optimizer or self.optimizer
            self.lr_scheduler = create_cooldown_scheduler(
                optimizer=optimizer,
                cooldown=self._cooldown_config,
                num_training_steps=self._cooldown_config.steps,
                initial_lr=self._cooldown_config.learning_rate,
                final_lr=self._cooldown_config.final_learning_rate,
            )
            return self.lr_scheduler
        return super().create_scheduler(num_training_steps, optimizer)

    def _load_optimizer_and_scheduler(self, checkpoint):
        """In cooldown mode, load the optimizer state from the base checkpoint
        but keep the freshly-initialised cooldown scheduler (don't overwrite
        its state with the base run's scheduler.pt)."""
        if self._cooldown_config is not None and checkpoint is not None:
            cooldown_scheduler_state = self.lr_scheduler.state_dict()
            super()._load_optimizer_and_scheduler(checkpoint)
            self.lr_scheduler.load_state_dict(cooldown_scheduler_state)
            # The cooldown scheduler must start at step 0 so that its decay
            # is indexed from 0 to ``cooldown.steps``, independent of the
            # restored ``global_step``.
            assert self.lr_scheduler._step_count <= 1, (
                f"Cooldown scheduler should start at step 0 (got "
                f"_step_count={self.lr_scheduler._step_count}). The base "
                f"checkpoint's scheduler state must not be loaded in cooldown."
            )
            return
        super()._load_optimizer_and_scheduler(checkpoint)

    def get_train_dataloader(self):
        dataloader = super().get_train_dataloader()
        if self.accelerator.num_processes > 1:
            return SyncedDataLoader(dataloader, self.accelerator)
        return dataloader

    def get_eval_dataloader(self, eval_dataset=None):
        dataloader = super().get_eval_dataloader(eval_dataset)
        if self.accelerator.num_processes > 1:
            return SyncedDataLoader(dataloader, self.accelerator)
        return dataloader

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss with fine-grained metric tracking.

        Two Liger paths:

        * ``use_liger_fused_ce`` ON: the LM head stays on the fused linear+CE
          kernel on every step (``skip_logits=True`` always), so the [B, T, V]
          logits tensor is never materialized. Fine-grained per-role metrics
          come from a separate no-grad body-only forward + fused CE
          (reduction="none") gated by ``per_role_metrics_interval``.
        * ``use_liger_fused_ce`` OFF: request logits only on logging / eval steps to
          compute the metrics from materialized logits.
        """
        # One-time: strip Accelerate's fp32 output-upcast shell (no-op when fused
        # CE keeps the output to a scalar loss; helps the Liger-off path).
        if self._disable_output_upcast and not self._upcast_stripped:
            from lmlm.training_common import disable_accelerate_output_upcast
            stripped = disable_accelerate_output_upcast(model)
            self._upcast_stripped = True
            if self.accelerator.is_main_process:
                if stripped:
                    logger.info("Disabled Accelerate output fp32 upcast.")
                else:
                    logger.warning(
                        "disable_accelerate_output_upcast=True but no ConvertOutputsToFp32 "
                        "shell was found on model.forward (mixed precision off, or Accelerate "
                        "internals changed) -- the upcast was NOT stripped."
                    )

        # Track data samples consumed (must happen before any batch modification)
        if self._data_state_callback is not None and model.training:
            self._data_state_callback.add_micro_batch_samples(inputs)

        # Save tensors that super() may drop from *inputs* when a custom
        # compute_loss_func is used (see SFTTrainer.compute_loss).
        input_ids = inputs["input_ids"]
        labels = inputs["labels"]
        shift_labels = inputs.get("shift_labels")

        is_eval = not model.training
        should_log = (self.state.global_step % self.args.logging_steps == 0) or is_eval
        fused = self._use_liger_kernel and self._use_liger_fused_ce
        interval = self._per_role_metrics_interval
        do_fused_metrics = fused and (
            is_eval or (interval > 0 and self.state.global_step % interval == 0)
        )

        if self._use_liger_kernel:
            inputs["use_cache"] = False
            # Fused: never materialize logits. Non-fused liger: only on logging steps.
            inputs["skip_logits"] = True if fused else (not should_log)
            # Bypass SFTTrainer.compute_loss which unconditionally computes
            # entropy / accuracy from outputs.logits.  When Liger skips
            # logits those fields are None and the parent would crash.
            from transformers import Trainer as _HFTrainer
            loss, outputs = _HFTrainer.compute_loss(
                self, model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch,
            )
        else:
            loss, outputs = super().compute_loss(
                model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch,
            )

        all_masks = {name: inputs[f"mask_{name}"] for name in MASK_NAMES if f"mask_{name}" in inputs}

        if fused:
            if do_fused_metrics:
                with torch.no_grad():
                    metrics = self._fused_fine_grained_metrics(model, inputs, input_ids, labels, all_masks)
                if is_eval:
                    metrics = {f"eval_{k}": v for k, v in metrics.items()}
                self._accumulated_metrics.append(metrics)
        elif should_log and hasattr(outputs, "logits") and outputs.logits is not None:
            with torch.no_grad():
                metrics = compute_fine_grained_metrics(
                    outputs.logits, input_ids, labels, all_masks,
                    shift_labels=shift_labels,
                )
                if is_eval:
                    metrics = {f"eval_{k}": v for k, v in metrics.items()}
                self._accumulated_metrics.append(metrics)

        return (loss, outputs) if return_outputs else loss

    def _fused_fine_grained_metrics(
            self, model, inputs: dict, input_ids: torch.Tensor, labels: torch.Tensor,
            all_masks: dict[str, torch.Tensor],
    ) -> dict[str, ValueAndNumItems]:
        """No-grad body-only forward + Liger fused CE → per-role metrics.

        Calls the transformer body directly (skips lm_head), so the only large
        tensor is the post-norm hidden state [B, T, D] (freed right after); the
        [B, T, V] logits matrix never materializes (the fused kernel chunks the
        vocab).
        """
        unwrapped = self.accelerator.unwrap_model(model)
        body = unwrapped.model  # transformer body (e.g. LlamaModel / Qwen2Model)
        fwd: dict = {"input_ids": input_ids, "use_cache": False}
        if "position_ids" in inputs:
            fwd["position_ids"] = inputs["position_ids"]
        elif "attention_mask" in inputs:
            fwd["attention_mask"] = inputs["attention_mask"]
        with self.accelerator.autocast():
            body_out = body(**fwd)
        hidden = body_out.last_hidden_state
        del body_out
        head = unwrapped.get_output_embeddings()
        metrics = compute_fine_grained_metrics_fused(
            hidden, head.weight, input_ids, labels, all_masks,
            lm_head_bias=getattr(head, "bias", None),
        )
        del hidden
        return metrics

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        """Override log to include throughput + accumulated fine-grained metrics."""
        # Throughput: global input tokens processed per second (in thousands),
        # from HF's cross-device num_input_tokens_seen counter. Only train logs
        # advance the token counter, so this is naturally skipped on eval logs.
        now = time.perf_counter()
        toks = getattr(self.state, "num_input_tokens_seen", 0)
        if self._tps_last_time is not None and toks > self._tps_last_tokens:
            dt = now - self._tps_last_time
            if dt > 0:
                tps = (toks - self._tps_last_tokens) / 1024.0 / dt
                logs["train/1k_tokens_per_second"] = tps
                if self.accelerator.is_main_process:
                    logger.info(
                        f"[throughput] step={self.state.global_step} "
                        f"1k_tokens_per_second={tps:.2f}"
                    )
            self._tps_last_tokens = toks
            self._tps_last_time = now
        elif self._tps_last_time is None:
            self._tps_last_tokens = toks
            self._tps_last_time = now

        if self._accumulated_metrics:
            value_sums: dict[str, float] = defaultdict(float)
            count_sums: dict[str, int] = defaultdict(int)
            ppl_keys: set[str] = set()

            for step_metrics in self._accumulated_metrics:
                for key, val in step_metrics.items():
                    value_sums[key] += val.sum_value
                    count_sums[key] += val.num_items
                    if val.is_loss_for_perplexity:
                        ppl_keys.add(key)

            avg_metrics: dict[str, float] = {}
            for key in value_sums:
                avg_metrics[key] = value_sums[key] / count_sums[key]
                if key in ppl_keys:
                    assert "loss" in key, f"Expected 'loss' in key {key} (since it is supposed to be a loss for perplexity)"
                    ppl_key = key.replace("loss", "perplexity")
                    avg_metrics[ppl_key] = math.exp(min(avg_metrics[key], 20))

            logs.update(avg_metrics)
            self._accumulated_metrics = []

        super().log(logs, start_time)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: LMLMAskerConfig) -> None:
    from lmlm.training_common import (
        ResumeMode, CheckpointMeta, validate_continue_mode,
        apply_cooldown_config, apply_data_resume_state,
        PermanentCheckpointCallback, CheckpointMetaCallback, DataStateTrackingCallback,
        require_dataset_len,
    )

    # Opt the CUDA allocator into expandable_segments BEFORE any CUDA context is
    # created (Accelerator() below may initialize CUDA). Allocator policy only --
    # does not affect training dynamics -- and cuts reserved-but-unallocated
    # fragmentation. Respect an explicit PYTORCH_CUDA_ALLOC_CONF already set.
    if config.training.cuda_alloc_conf_expandable_segments:
        existing = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        if "expandable_segments" not in existing:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
                f"{existing},expandable_segments:True".lstrip(",")
                if existing else "expandable_segments:True"
            )

    accelerator = Accelerator()
    num_gpus = accelerator.num_processes

    set_seed(config.training.seed)

    # Resolve attn_implementation for this GPU: flash_attention_4 downgrades to
    # flash_attention_2 (or sdpa) on non-Hopper/Blackwell GPUs so the same config trains
    # anywhere. Mutate the config so the model-build path uses the resolved value.
    from lmlm.flash_attn_4_utils import resolve_attn_implementation
    _resolved_attn = resolve_attn_implementation(config.model.attn_implementation)
    if _resolved_attn != config.model.attn_implementation and accelerator.is_main_process:
        logger.warning(
            f"attn_implementation resolved {config.model.attn_implementation!r} "
            f"-> {_resolved_attn!r} for this GPU."
        )
    config.model.attn_implementation = _resolved_attn

    # --- Load resume metadata if resuming ---
    resume_meta: CheckpointMeta | None = None
    if config.resume.mode != ResumeMode.NONE:
        resume_meta = CheckpointMeta.load(config.resume.checkpoint_path)
        if config.resume.mode == ResumeMode.CONTINUE:
            validate_continue_mode(resume_meta)
            # Restore output dir from checkpoint so new checkpoints land alongside the
            # existing ones. When starting a new wandb run we instead leave output_dir
            # at its default so set_output_dir_to_wandb_run_name (called from _init_wandb)
            # produces .../<project>/<new-run-name> rather than nesting under the old run.
            if not config.resume.new_wandb_run:
                config.output_dir = Path(resume_meta.output_dir)
        elif config.resume.mode == ResumeMode.COOLDOWN:
            apply_cooldown_config(
                config.cooldown, config.optimizer, config.training,
                resume_meta=resume_meta,
            )

    is_resuming = config.resume.mode == ResumeMode.CONTINUE

    # --- WandB + output dir (main process only, then broadcast) ---
    output_dir_container: list[Optional[str]] = [None]
    if accelerator.is_main_process:
        _init_wandb(config, resume_meta)
        config.output_dir.mkdir(exist_ok=is_resuming, parents=True)
        output_dir_container[0] = config.output_dir
        init_logging(
            output_parent_dir=config.output_dir,
            logger_subdir=config.logging.logger_subdir,
        )
        logger.info("=== LMLM Asker Training ===")
        if is_resuming:
            logger.info(f"Resuming from checkpoint: {config.resume.checkpoint_path}")
        if config.resume.mode == ResumeMode.COOLDOWN:
            logger.info(f"Cooldown phase from checkpoint: {config.resume.checkpoint_path}")
        logger.info(f"Output directory: {config.output_dir}")
        logger.info(f"Number of processes: {num_gpus}")
        logger.info(
            f"Efficiency flags: liger={config.training.use_liger_kernel} "
            f"fused_ce={config.training.use_liger_fused_ce} "
            f"per_role_metrics_interval={config.training.per_role_metrics_interval} "
            f"disable_upcast={config.training.disable_accelerate_output_upcast} "
            f"expandable_segments={config.training.cuda_alloc_conf_expandable_segments} "
            f"attn={config.model.attn_implementation}"
        )
    else:
        wandb.init(mode="disabled")

    broadcast_object_list(output_dir_container, from_process=0)
    config.output_dir = output_dir_container[0]

    # --- Dump config ---
    if accelerator.is_main_process:
        config_dump_path = config.output_dir / "training_config.yaml"
        with open(config_dump_path, "w") as f:
            pyrallis.dump(config, f)
        logger.info(f"Saved config to {config_dump_path}")

    # --- Tokenizer ---
    with accelerator.main_process_first():
        tokenizer, token_ids = setup_tokenizer(
            model_name_or_path=config.model.tokenizer_name_or_path,
            trust_remote_code=config.model.trust_remote_code,
        )
    if accelerator.is_main_process:
        logger.info(
            f"Special token IDs — FACT_START: {token_ids['fact_start']}, "
            f"FACT_END: {token_ids['fact_end']}, "
            f"QUESTION_END: {token_ids['question_end']}"
        )

    # --- Liger Kernel (must be applied before model init) ---
    if config.training.use_liger_kernel:
        model_source = (
                config.model.finetune_checkpoint
                or config.model.architecture_name_or_path
                or str(config.model.model_config_path)
        )
        source_config = AutoConfig.from_pretrained(
            model_source, trust_remote_code=config.model.trust_remote_code,
            dtype=_get_torch_dtype(config.model.torch_dtype)
        )
        if config.model.attn_implementation is not None:
            source_config._attn_implementation = config.model.attn_implementation
        _apply_liger_kernel_for_model(source_config.model_type)
        if accelerator.is_main_process:
            logger.info(f"Applied Liger kernel for model type: {source_config.model_type}")

    # --- Model ---
    with accelerator.main_process_first():
        model = _build_model(config)
    model.resize_token_embeddings(len(tokenizer))

    if config.model.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    # FlashAttention-4: pin max_seqlen so the CuTeDSL kernel compiles once and stays warm
    # (transformers passes max_seqlen=None on the padding-free path -> FA4 would otherwise
    # recompile every step). lmlm_asker trains on context only, so all attention -> FA4.
    if config.model.attn_implementation == "flash_attention_4":
        from lmlm.flash_attn_4_utils import setup_flash_attention_4
        setup_flash_attention_4(config.data.max_seq_length)
        if accelerator.is_main_process:
            logger.info(
                f"FlashAttention-4: max_seqlen pinned to {config.data.max_seq_length}, "
                "on-disk compile cache enabled."
            )

    if accelerator.is_main_process:
        logger.info(
            f"Model loaded. Vocab size: {len(tokenizer)}, "
            f"Parameters: {model.num_parameters():,}"
        )

    # --- Datasets ---
    if accelerator.is_main_process:
        logger.info(f"Creating training dataset from {config.data.train_data_dir}")
    pt_train_dataset = LMLMAskerStreamingDataset(
        data_dir=config.data.train_data_dir,
        tokenizer=tokenizer,
        fact_start_id=token_ids["fact_start"],
        fact_end_id=token_ids["fact_end"],
        question_end_id=token_ids["question_end"],
        max_seq_length=config.data.max_seq_length,
        annotated_text_column=config.data.annotated_text_column,
        id_column=config.data.id_column,
        rank=accelerator.process_index,
        world_size=num_gpus,
        shuffle=True,
        shuffle_buffer_size=config.data.shuffle_buffer_size,
        seed=config.training.seed,
        count_num_samples=config.data.count_train_num_samples,
        debug=config.data.debug,
        max_parallel_shards=config.data.max_parallel_shards,
    )

    # --- Set data resume state if applicable ---
    data_resume_result = apply_data_resume_state(
        resume_meta=resume_meta,
        resume_mode=config.resume.mode,
        cooldown=config.cooldown,
        resume_data=config.resume.resume_data,
        dataset=pt_train_dataset,
        is_main_process=accelerator.is_main_process,
        current_data_dir=str(config.data.train_data_dir),
    )

    # Convert to HuggingFace IterableDataset (required by TRL's pack_dataset)
    # num_shards = world_size * num_workers so each DataLoader worker gets one shard group
    num_train_shards = num_gpus * max(1, config.training.dataloader_num_workers)
    train_dataset = pt_train_dataset.as_hf_iterable_dataset(num_shards=num_train_shards)
    if config.training.padding_free_packing:
        # Shuffle before packing so BFD bins see diverse sequence lengths
        train_dataset = train_dataset.shuffle(
            seed=config.training.seed, buffer_size=config.data.shuffle_buffer_size,
        )
        from trl import pack_dataset
        train_dataset = pack_dataset(train_dataset, config.data.max_seq_length, strategy="bfd")
        train_dataset = train_dataset.shuffle(
            seed=config.training.seed, buffer_size=config.data.shuffle_buffer_size,
        )
        if accelerator.is_main_process:
            logger.info(f"Packed training dataset with BFD (max_seq_length={config.data.max_seq_length})")

    collator = LMLMAskerDataCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_seq_length=config.data.max_seq_length,
        pad_to_multiple_of=config.data.pad_to_multiple_of,
        padding_free=config.training.padding_free_packing,
    )

    eval_dataset = None
    pt_eval_dataset = None
    if config.data.val_data_dir is not None:
        if accelerator.is_main_process:
            logger.info(f"Creating eval dataset from {config.data.val_data_dir}")
        pt_eval_dataset = LMLMAskerStreamingDataset(
            data_dir=config.data.val_data_dir,
            tokenizer=tokenizer,
            fact_start_id=token_ids["fact_start"],
            fact_end_id=token_ids["fact_end"],
            question_end_id=token_ids["question_end"],
            max_seq_length=config.data.max_seq_length,
            annotated_text_column=config.data.annotated_text_column,
            id_column=config.data.id_column,
            rank=accelerator.process_index,
            world_size=num_gpus,
            shuffle=False,
            seed=config.training.seed,
            count_num_samples=config.data.count_val_num_samples,
            debug=config.data.debug,
        )
        # Use in-memory index-based sharding for validation to ensure balanced
        # samples across ranks regardless of shard file count.
        eval_dataset = pt_eval_dataset.as_hf_iterable_dataset_in_memory(
            num_shards_per_rank=max(1, config.training.dataloader_num_workers),
            seed=config.training.seed,
            shuffle=False,
        )
        if config.training.eval_padding_free_packing:
            from trl import pack_dataset
            eval_dataset = pack_dataset(eval_dataset, config.data.max_seq_length, strategy="bfd")

    # --- SFTConfig ---
    sft_config = SFTConfig(
        output_dir=str(config.output_dir),
        max_steps=config.training.max_steps,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        dataloader_num_workers=config.training.dataloader_num_workers,
        dataloader_persistent_workers=config.training.dataloader_num_workers > 0,
        optim=config.optimizer.optim,
        learning_rate=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        adam_beta1=config.optimizer.adam_beta1,
        adam_beta2=config.optimizer.adam_beta2,
        adam_epsilon=config.optimizer.adam_epsilon,
        max_grad_norm=config.optimizer.max_grad_norm,
        warmup_ratio=config.optimizer.warmup_ratio,
        warmup_steps=config.optimizer.warmup_steps if config.optimizer.warmup_steps else 0,
        lr_scheduler_type=config.optimizer.lr_scheduler_type,
        lr_scheduler_kwargs=config.optimizer.lr_scheduler_kwargs,

        logging_first_step=config.training.logging_first_step,
        logging_strategy=config.training.logging_strategy,
        logging_steps=config.training.logging_steps,

        eval_on_start=config.training.eval_on_start,
        eval_strategy=config.training.eval_strategy if eval_dataset is not None else "no",
        eval_steps=config.training.eval_steps if eval_dataset is not None else None,

        save_strategy=config.training.save_strategy,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,

        max_length=config.data.max_seq_length,
        # NOTE: packing and padding_free are NOT passed to SFTConfig.
        # We call pack_dataset ourselves and handle padding-free collation
        # in our custom collator.  Passing packing=True would make
        # SFTTrainer set self.padding_free=True and reject our collator.
        seed=config.training.seed,
        bf16=config.training.bf16,
        fp16=config.training.fp16,

        report_to="wandb",
        run_name=config.logging.wandb_run_name,
        remove_unused_columns=False,
        include_num_input_tokens_seen=True,
        gradient_checkpointing=config.model.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if config.model.gradient_checkpointing else None,
        accelerator_config={"dispatch_batches": False},
        dataset_kwargs={"skip_prepare_dataset": True},
        ignore_data_skip=config.resume.mode in (ResumeMode.CONTINUE, ResumeMode.COOLDOWN),
    )

    # --- Callbacks ---
    callbacks = []
    if eval_dataset is not None:
        callbacks.append(ClearCacheCallback())
        num_eval_samples = None
        try:
            num_eval_samples = len(pt_eval_dataset)
        except TypeError:
            pass
        callbacks.append(IterableEvalProgressbarCallback(
            num_eval_samples=num_eval_samples,
            eval_batch_size=config.training.per_device_eval_batch_size * num_gpus,
        ))

    # Data state tracking callback
    initial_samples = 0
    if resume_meta is not None and resume_meta.data_state is not None:
        total = resume_meta.data_state.get("total_samples_consumed", 0)
        initial_samples = total // num_gpus
    total_samples_full = require_dataset_len(pt_train_dataset)
    samples_per_epoch_per_rank = max(1, total_samples_full // max(1, num_gpus))
    data_state_cb = DataStateTrackingCallback(
        batch_size=config.training.per_device_train_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        world_size=num_gpus,
        initial_samples=initial_samples,
        train_dataset=pt_train_dataset,
        num_workers=max(1, config.training.dataloader_num_workers),
        shard_exhaustion_threshold=config.data.shard_exhaustion_threshold,
        initial_epoch=data_resume_result["epoch"],
        initial_epoch_samples=data_resume_result["epoch_samples"] // max(1, num_gpus),
        samples_per_epoch_per_rank=samples_per_epoch_per_rank,
    )
    callbacks.append(data_state_cb)

    # Checkpoint metadata callback (for resume/cooldown support)
    meta_cb = CheckpointMetaCallback(
        wandb_run_id=wandb.run.id if wandb.run else None,
        wandb_project=wandb.run.project if wandb.run else None,
        wandb_entity=wandb.run.entity if wandb.run else None,
        output_dir=str(config.output_dir),
        learning_rate=config.optimizer.learning_rate,
        lr_scheduler_type=config.optimizer.lr_scheduler_type.value,
        data_state_provider=data_state_cb.get_state_dict,
        data_dir=str(config.data.train_data_dir),
    )
    callbacks.append(meta_cb)

    # Permanent checkpoint callback
    if config.permanent_checkpoints.save_steps > 0:
        callbacks.append(PermanentCheckpointCallback(
            save_steps=config.permanent_checkpoints.save_steps,
            prefix=config.permanent_checkpoints.prefix,
        ))

    # --- Trainer ---
    trainer = LMLMAskerTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=collator,
        token_ids=token_ids,
        use_liger_kernel=config.training.use_liger_kernel,
        use_liger_fused_ce=config.training.use_liger_fused_ce,
        per_role_metrics_interval=config.training.per_role_metrics_interval,
        disable_accelerate_output_upcast=config.training.disable_accelerate_output_upcast,
        cooldown_config=config.cooldown if config.resume.mode == ResumeMode.COOLDOWN else None,
        permanent_checkpoint_prefix=config.permanent_checkpoints.prefix,
        data_state_callback=data_state_cb,
        callbacks=callbacks,
    )

    # --- Log first dataloader samples ---
    if accelerator.is_main_process:
        logger.info("Logging first dataloader samples to wandb...")
        # Always use the original PyTorch dataset with a padded collator so
        # that individual (unpacked) samples are logged readably.
        sample_collator = LMLMAskerDataCollator(
            pad_token_id=tokenizer.pad_token_id,
            max_seq_length=config.data.max_seq_length,
            pad_to_multiple_of=config.data.pad_to_multiple_of,
            padding_free=False,
        )
        sample_dataloader = DataLoader(
            pt_train_dataset,
            batch_size=config.training.per_device_train_batch_size,
            collate_fn=sample_collator,
        )
        log_dataloader_samples_to_wandb(
            sample_dataloader,
            tokenizer,
            num_samples=3,
            task_type="generative",
            extra_fields=[f"mask_{name}" for name in MASK_NAMES],
        )

    # --- Train ---
    if accelerator.is_main_process:
        logger.info("Starting training...")

    resume_checkpoint = None
    if config.resume.mode in (ResumeMode.CONTINUE, ResumeMode.COOLDOWN):
        # Cooldown also passes ``resume_from_checkpoint`` so that model weights,
        # optimizer state, and ``global_step`` are restored from the base
        # checkpoint. The LR scheduler state is intentionally kept at the
        # freshly-initialised cooldown schedule via
        # ``LMLMAskerTrainer._load_optimizer_and_scheduler``.
        resume_checkpoint = str(config.resume.checkpoint_path)
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    # --- Save ---
    logger.info(f"Saving final model to {config.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(config.output_dir)

    if accelerator.is_main_process:
        logger.info("Training complete!")
        if wandb.run is not None:
            wandb.finish()

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
