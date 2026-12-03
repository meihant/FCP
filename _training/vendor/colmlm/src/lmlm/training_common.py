"""Shared training configuration and utilities for resume, cooldown, and checkpointing."""

import json
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import pyrallis
import torch
from loguru import logger
from transformers import SchedulerType, TrainerCallback, TrainerControl, TrainerState, TrainingArguments, get_scheduler

from common import register_pyrallis_encoders

register_pyrallis_encoders()

CHECKPOINT_META_FILENAME = "checkpoint_meta.json"


# ---------------------------------------------------------------------------
# Resume mode
# ---------------------------------------------------------------------------

class ResumeMode(str, Enum):
    """How to handle checkpoint loading at training start."""
    NONE = "NONE"           # Fresh training (default, backward compatible)
    CONTINUE = "CONTINUE"   # Resume same run for more steps (same wandb run)
    COOLDOWN = "COOLDOWN"   # Start cooldown phase (new wandb run, decaying LR)


pyrallis.encode.register(ResumeMode, lambda x: x.name)


# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass(kw_only=True)
class ResumeConfig:
    """Configuration for resuming training from a checkpoint.

    When mode is NONE (default), all other fields are ignored and training
    starts fresh -- preserving backward compatibility.
    """
    mode: ResumeMode = ResumeMode.NONE
    checkpoint_path: Optional[Path] = None

    # Whether to resume data iteration from the checkpoint's saved position.
    # When True, the data iterator fast-forwards to the checkpoint's position.
    # When False (or when mode=NONE), data starts from the beginning.
    resume_data: bool = True

    # When True and mode=CONTINUE, start a new wandb run instead of resuming
    # the checkpoint's wandb run.  Ignored for other modes.
    new_wandb_run: bool = False

    # Optional override for the source wandb run whose history should be copied
    # into the new wandb run.  Full path in the form ``entity/project/run_id``.
    # When None (default), the source is resolved from the checkpoint's own
    # recorded wandb entity/project/run_id.  Only used when a new wandb run is
    # created (CONTINUE with new_wandb_run=True, or COOLDOWN).
    copy_wandb_history: Optional[str] = None

    # When True, skip copying wandb history entirely, even if the checkpoint
    # records a source run.
    disable_wandb_history_copy: bool = False

    def __post_init__(self):
        if self.mode != ResumeMode.NONE and self.checkpoint_path is None:
            raise ValueError(
                f"resume.checkpoint_path is required when resume.mode={self.mode.value}"
            )


def copy_wandb_history_to_current_run(source_run_path: str, max_step: int) -> None:
    """Copy history from a previous wandb run into the current run.

    Fetches all logged metrics from *source_run_path* up to and including
    *max_step*, and replays them into the current (already-initialized) wandb
    run.  Internal wandb keys (prefixed with ``_``) are stripped before logging.

    Args:
        source_run_path: Full wandb run path ``entity/project/run_id``.
        max_step: Maximum step to copy (inclusive).  Typically the checkpoint's
            ``global_step``.
    """
    import wandb

    logger.info(
        f"Copying wandb history from '{source_run_path}' up to step {max_step} ..."
    )
    api = wandb.Api()
    old_run = api.run(source_run_path)
    rows_copied = 0
    for row in old_run.scan_history():
        step = row.get("_step")
        if step is None or step > max_step:
            continue
        metrics = {k: v for k, v in row.items() if not k.startswith("_")}
        if metrics:
            wandb.log(metrics, step=step)
            rows_copied += 1
    logger.info(f"Copied {rows_copied} history rows into the current wandb run.")


def resolve_wandb_history_source(
    resume: "ResumeConfig",
    resume_meta: "CheckpointMeta",
) -> str | None:
    """Return the wandb run path to copy history from, or None to skip.

    Precedence:
      1. If ``resume.disable_wandb_history_copy`` is True, return None.
      2. If ``resume.copy_wandb_history`` is set, return it (explicit override).
      3. Otherwise, if the checkpoint records ``wandb_entity``, ``wandb_project``
         and ``wandb_run_id``, build ``entity/project/run_id`` and return it.
      4. Otherwise (old checkpoint missing the fields), return None.
    """
    if resume.disable_wandb_history_copy:
        return None
    if resume.copy_wandb_history is not None:
        return resume.copy_wandb_history
    entity = resume_meta.wandb_entity
    project = resume_meta.wandb_project
    run_id = resume_meta.wandb_run_id
    if entity and project and run_id:
        return f"{entity}/{project}/{run_id}"
    return None


def log_config_artifact(config) -> None:
    """Log the full config as a YAML artifact to the current wandb run."""
    import wandb

    with tempfile.TemporaryDirectory() as tmp_dir:
        config_path = Path(tmp_dir) / "config.yaml"
        with open(config_path, "w") as f:
            pyrallis.dump(config, f)
        artifact = wandb.Artifact(name="config", type="config")
        artifact.add_file(str(config_path), name="config.yaml")
        wandb.log_artifact(artifact)


@dataclass(kw_only=True)
class CooldownScheduleConfig:
    """LR schedule configuration for the cooldown phase.

    Supports both absolute and relative parameter specification.  Exactly one
    of each pair must be provided:
      - ``steps`` (absolute) OR ``steps_fraction`` (relative to base max_steps)
      - ``learning_rate`` (absolute) OR ``lr_fraction`` (relative to base LR)

    For the final LR, ``final_learning_rate`` (absolute) and
    ``final_lr_fraction`` (relative to base LR) are both optional and default
    to 0.  At most one may be set.

    When fraction-based fields are used, call :func:`resolve_cooldown_params`
    with the base checkpoint's :class:`CheckpointMeta` before using the config.
    """
    # Absolute step count or fraction of base model's total steps
    steps: Optional[int] = None
    steps_fraction: Optional[float] = None

    # Absolute LR or fraction of base model's LR
    learning_rate: Optional[float] = None
    lr_fraction: Optional[float] = None

    # Final LR for decay schedules (defaults to 0)
    final_learning_rate: float = 0.0
    final_lr_fraction: Optional[float] = None

    # LR schedule type (constant, linear, cosine)
    lr_scheduler_type: SchedulerType = SchedulerType.LINEAR
    lr_scheduler_kwargs: Optional[dict[str, Any]] = None

    # Whether to resume data from the base checkpoint's position
    resume_data_from_base: bool = True

    def __post_init__(self):
        # Exactly one of steps / steps_fraction
        if (self.steps is None) == (self.steps_fraction is None):
            raise ValueError(
                "Exactly one of cooldown.steps or cooldown.steps_fraction must be set."
            )
        # Exactly one of learning_rate / lr_fraction
        if (self.learning_rate is None) == (self.lr_fraction is None):
            raise ValueError(
                "Exactly one of cooldown.learning_rate or cooldown.lr_fraction must be set."
            )
        # At most one of final_learning_rate / final_lr_fraction
        if self.final_learning_rate != 0.0 and self.final_lr_fraction is not None:
            raise ValueError(
                "At most one of cooldown.final_learning_rate or "
                "cooldown.final_lr_fraction may be set."
            )


def resolve_cooldown_params(
    cooldown: CooldownScheduleConfig,
    meta: "CheckpointMeta",
) -> None:
    """Resolve fraction-based cooldown parameters to absolute values in place.

    Uses the base checkpoint's ``CheckpointMeta`` to compute absolute step
    count and learning rates from fraction fields.  After this call, the
    ``steps``, ``learning_rate``, and ``final_learning_rate`` fields are
    guaranteed to hold absolute values.

    Args:
        cooldown: The cooldown config to resolve (mutated in place).
        meta: Metadata from the base checkpoint.
    """
    if cooldown.steps_fraction is not None:
        cooldown.steps = max(1, int(round(meta.max_steps * cooldown.steps_fraction)))
        cooldown.steps_fraction = None

    if cooldown.lr_fraction is not None:
        cooldown.learning_rate = meta.learning_rate * cooldown.lr_fraction
        cooldown.lr_fraction = None

    if cooldown.final_lr_fraction is not None:
        cooldown.final_learning_rate = meta.learning_rate * cooldown.final_lr_fraction
        cooldown.final_lr_fraction = None


@dataclass(kw_only=True)
class PermanentCheckpointConfig:
    """Configuration for permanent checkpoints that survive rolling cleanup.

    Permanent checkpoints use a distinct directory prefix so that the rolling
    checkpoint cleanup never deletes them.
    """
    save_steps: int = 0  # 0 = disabled (backward compatible default)
    prefix: str = "permanent-checkpoint"

    def __post_init__(self):
        if self.save_steps < 0:
            raise ValueError("permanent_checkpoints.save_steps must be >= 0")


# ---------------------------------------------------------------------------
# Cooldown/resume setup helpers
# ---------------------------------------------------------------------------

def apply_cooldown_config(
    cooldown: CooldownScheduleConfig,
    optimizer_cfg: Any,
    training_cfg: Any,
        resume_meta: "CheckpointMeta",
) -> float:
    """Apply cooldown config to training/optimizer configuration and return final_lr.

    Mutates ``optimizer_cfg`` and ``training_cfg`` in place. Both must have the
    same attribute names as the project's OptimizerConfig and TrainingConfig
    dataclasses.

    Cooldown semantics: the base checkpoint's optimizer state and ``global_step``
    are preserved; only the LR scheduler is replaced with the cooldown schedule.
    Consequently, ``training_cfg.max_steps`` is set to
    ``resume_meta.global_step + cooldown.steps`` so that training runs for
    ``cooldown.steps`` additional update steps.

    ``resume_meta`` is always required: it provides the base ``global_step`` and
    also supplies values for fraction-based fields (``steps_fraction``,
    ``lr_fraction``, ``final_lr_fraction``) when set.

    Returns:
        The cooldown final LR value.
    """
    if resume_meta is None:
        raise ValueError("resume_meta is required to apply a cooldown config")

    # Resolve any fraction-based parameters to absolute values
    has_fractions = (
        cooldown.steps_fraction is not None
        or cooldown.lr_fraction is not None
        or cooldown.final_lr_fraction is not None
    )
    if has_fractions:
        resolve_cooldown_params(cooldown, resume_meta)

    training_cfg.max_steps = resume_meta.global_step + cooldown.steps
    optimizer_cfg.learning_rate = cooldown.learning_rate
    optimizer_cfg.lr_scheduler_type = cooldown.lr_scheduler_type
    optimizer_cfg.lr_scheduler_kwargs = dict(cooldown.lr_scheduler_kwargs or {})
    if cooldown.final_learning_rate > 0 and cooldown.lr_scheduler_type in (
            SchedulerType.COSINE, SchedulerType.COSINE_WITH_MIN_LR):
        kwargs = dict(cooldown.lr_scheduler_kwargs or {})
        kwargs["min_lr"] = cooldown.final_learning_rate
        optimizer_cfg.lr_scheduler_kwargs = kwargs
    optimizer_cfg.warmup_steps = 0
    optimizer_cfg.warmup_ratio = 0.0
    return cooldown.final_learning_rate


def apply_data_resume_state(
    resume_meta: "CheckpointMeta | None",
    resume_mode: "ResumeMode",
    cooldown: "CooldownScheduleConfig | None",
    resume_data: bool,
    dataset: Any,
    is_main_process: bool,
    current_data_dir: str | None = None,
) -> dict:
    """Apply data resume state to a dataset if applicable.

    When exhausted shards are available in the checkpoint, they are passed
    to the dataset so that already-consumed shards are filtered out before
    shard group creation.

    If **all** shards are exhausted (full epoch consumed), the exhausted
    shards are not applied and the epoch is advanced instead, so that
    the dataset starts a fresh pass over all data.  This avoids an empty
    dataset that would crash the HF Trainer's init peek.

    Returns:
        A dict with ``epoch`` and ``epoch_samples`` reflecting the
        effective starting state (possibly advanced if the full epoch
        was consumed).  The caller should use these to initialise
        ``DataStateTrackingCallback``.  Returns ``{"epoch": 0,
        "epoch_samples": 0}`` when there is nothing to resume.

    Args:
        current_data_dir: The current config's data directory.  When
            provided and the checkpoint's ``data_dir`` differs, a warning
            is logged (data resumption may be unreliable with different
            data).
    """
    default_state = {"epoch": 0, "epoch_samples": 0}

    data_resume_meta = resume_meta
    if resume_mode == ResumeMode.COOLDOWN and cooldown is not None:
        if not cooldown.resume_data_from_base:
            data_resume_meta = None

    # Verify data_dir matches between checkpoint and current config
    if (
        data_resume_meta is not None
        and resume_data
        and current_data_dir is not None
        and data_resume_meta.data_dir is not None
    ):
        ckpt_data_dir = str(Path(data_resume_meta.data_dir).resolve())
        curr_data_dir = str(Path(current_data_dir).resolve())
        if ckpt_data_dir != curr_data_dir:
            logger.warning(
                f"Checkpoint data_dir ({data_resume_meta.data_dir}) differs from "
                f"current data_dir ({current_data_dir}).  Data resumption may be "
                f"unreliable when the dataset has changed."
            )

    if (
        data_resume_meta is None
        or not resume_data
        or data_resume_meta.data_state is None
    ):
        return default_state

    data_state = data_resume_meta.data_state
    saved_epoch = data_state.get("epoch", 0)
    epoch_samples = data_state.get("epoch_samples_consumed", 0)

    # Restore epoch for correct shuffle seed in _gen
    dataset._gen_epoch = saved_epoch

    exhausted = data_state.get("exhausted_shards")
    if not exhausted:
        if is_main_process:
            logger.info(
                "Checkpoint has no exhausted shards; "
                "data iteration starts from the beginning"
            )
        return {"epoch": saved_epoch, "epoch_samples": epoch_samples}

    # Check if ALL shards are exhausted (full epoch consumed)
    all_shard_paths = {
        dataset._shard_relative_path(str(p)) for p in dataset.shard_files
    }
    if set(exhausted) >= all_shard_paths:
        # Full epoch consumed: advance to next epoch with fresh data.
        new_epoch = saved_epoch + 1
        dataset._gen_epoch = new_epoch
        if is_main_process:
            logger.info(
                f"All shards exhausted in epoch {saved_epoch}; "
                f"advancing to fresh epoch {new_epoch}"
            )
        return {"epoch": new_epoch, "epoch_samples": 0}

    # Partial epoch: apply exhausted shards for the current epoch
    dataset.set_exhausted_shards(set(exhausted))
    if is_main_process:
        logger.info(
            f"Resuming data: filtering {len(exhausted)} exhausted shards "
            f"(epoch {saved_epoch})"
        )
    return {"epoch": saved_epoch, "epoch_samples": epoch_samples}


def require_dataset_len(dataset: Any) -> int:
    """Return ``len(dataset)`` or raise a clear ``ValueError``.

    Count-based epoch tracking requires the training dataset to expose a
    length.  Streaming datasets raise ``TypeError`` from ``__len__`` unless
    ``count_num_samples=True`` is set at construction time.  This helper
    converts that into a config-level ``ValueError`` with remediation.
    """
    try:
        return len(dataset)
    except TypeError as e:
        raise ValueError(
            "Count-based epoch tracking requires the training dataset to "
            "expose len(). Set count_train_num_samples=true in the data "
            "config."
        ) from e


def on_data_epoch_bump(dataset: Any, new_epoch: int) -> None:
    """Invariant-preserving side effects to apply when a data-epoch bump fires.

    Called by both the HF callback path
    (``DataStateTrackingCallback.on_step_end``) and the retriever custom
    loop once per count-based epoch bump on the main process.

    Two side effects:

    1. Always clears ``_exhausted_shards`` on every bump.  The set is
       seeded by ``apply_data_resume_state`` before training starts so
       that ``_gen`` can skip already-consumed shards in the resumed
       epoch.  Once the callback has advanced past that epoch, the set is
       stale (those shards belong to the previous epoch's seed) and must
       not leak into future checkpoints via
       ``compute_exhausted_shards``'s ``already_exhausted`` seed.
       Unconditional clearing on every bump is harmless on subsequent
       bumps (the field is already ``None``) and keeps the invariant
       simple.

    2. Mirror ``new_epoch`` into ``dataset._gen_epoch`` so that
       ``compute_exhausted_shards`` uses the same shuffle seed as the
       epoch whose samples were actually consumed.  Raw line counts and
       filtered-yielded sample counts may drift over many passes; this
       mirror snaps the two counters at bump time, which is the only
       moment that matters for checkpoint correctness.  Workers continue
       to cycle on their own local epoch counters; under
       ``persistent_workers=True`` this main-process write does not (and
       does not need to) propagate to workers.
    """
    if dataset is None:
        return
    dataset._exhausted_shards = None
    dataset._gen_epoch = new_epoch


# ---------------------------------------------------------------------------
# Checkpoint metadata
# ---------------------------------------------------------------------------

@dataclass
class CheckpointMeta:
    """Metadata saved alongside every checkpoint for resume/cooldown support.

    The ``wandb_project`` and ``wandb_entity`` fields together with
    ``wandb_run_id`` form the globally-unique wandb run identifier.  They are
    optional for backward compatibility with checkpoints saved before these
    fields were added.

    The ``data_state`` dict may contain:
      - ``total_samples_consumed``: Global sum of raw samples consumed across
        all ranks (int).
      - ``world_size``: Number of ranks at checkpoint time (int).
      - ``epoch``: Current epoch index at checkpoint time (int).
      - ``exhausted_shards``: List of shard file paths (relative to data_dir)
        that have been fully consumed across all ranks (list[str]).
    """
    global_step: int
    max_steps: int
    learning_rate: float
    lr_scheduler_type: str
    wandb_run_id: str | None
    output_dir: str
    data_state: dict | None = None  # Global data state with total_samples_consumed
    data_dir: str | None = None  # Training data directory used in the run
    wandb_project: str | None = None
    wandb_entity: str | None = None

    def save(self, checkpoint_dir: Path) -> None:
        path = checkpoint_dir / CHECKPOINT_META_FILENAME
        with open(path, "w") as f:
            json.dump({
                "global_step": self.global_step,
                "max_steps": self.max_steps,
                "learning_rate": self.learning_rate,
                "lr_scheduler_type": self.lr_scheduler_type,
                "wandb_run_id": self.wandb_run_id,
                "wandb_project": self.wandb_project,
                "wandb_entity": self.wandb_entity,
                "output_dir": self.output_dir,
                "data_state": self.data_state,
                "data_dir": self.data_dir,
            }, f, indent=2)

    @classmethod
    def load(cls, checkpoint_dir: Path) -> "CheckpointMeta":
        path = checkpoint_dir / CHECKPOINT_META_FILENAME
        with open(path) as f:
            d = json.load(f)
        return cls(
            global_step=d["global_step"],
            max_steps=d["max_steps"],
            learning_rate=d["learning_rate"],
            lr_scheduler_type=d["lr_scheduler_type"],
            wandb_run_id=d.get("wandb_run_id"),
            output_dir=d["output_dir"],
            data_state=d.get("data_state"),
            data_dir=d.get("data_dir"),
            wandb_project=d.get("wandb_project"),
            wandb_entity=d.get("wandb_entity"),
        )

    @classmethod
    def exists(cls, checkpoint_dir: Path) -> bool:
        return (checkpoint_dir / CHECKPOINT_META_FILENAME).exists()


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

_CONSTANT_SCHEDULERS = {
    SchedulerType.CONSTANT,
    SchedulerType.CONSTANT_WITH_WARMUP,
}


def validate_continue_mode(meta: CheckpointMeta) -> None:
    """Validate that the checkpoint is from a constant-LR run (required for CONTINUE mode)."""
    sched = SchedulerType(meta.lr_scheduler_type)
    if sched not in _CONSTANT_SCHEDULERS:
        raise ValueError(
            f"Continued training requires a constant LR schedule at the checkpoint, "
            f"but the checkpoint used lr_scheduler_type={meta.lr_scheduler_type!r}. "
            f"Allowed types: {[s.value for s in _CONSTANT_SCHEDULERS]}"
        )


# ---------------------------------------------------------------------------
# Cooldown scheduler creation
# ---------------------------------------------------------------------------

def create_cooldown_scheduler(
    optimizer: torch.optim.Optimizer,
    cooldown: CooldownScheduleConfig,
    num_training_steps: int,
    initial_lr: float,
    final_lr: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Create an LR scheduler for the cooldown phase.

    Supports constant, linear decay, and cosine decay schedules,
    with configurable final LR.
    """
    sched_type = cooldown.lr_scheduler_type
    kwargs = dict(cooldown.lr_scheduler_kwargs or {})

    if sched_type == SchedulerType.CONSTANT:
        return get_scheduler(
            SchedulerType.CONSTANT, optimizer=optimizer,
            num_warmup_steps=0, num_training_steps=num_training_steps,
        )
    elif sched_type == SchedulerType.LINEAR:
        if final_lr > 0:
            # Linear decay from initial_lr to final_lr
            lr_ratio = final_lr / initial_lr if initial_lr > 0 else 0

            def lr_lambda(step):
                if num_training_steps == 0:
                    return 1.0
                progress = step / num_training_steps
                return max(lr_ratio, 1.0 - progress * (1.0 - lr_ratio))

            return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        else:
            return get_scheduler(
                SchedulerType.LINEAR, optimizer=optimizer,
                num_warmup_steps=0, num_training_steps=num_training_steps,
            )
    elif sched_type in (SchedulerType.COSINE, SchedulerType.COSINE_WITH_MIN_LR):
        kwargs["min_lr"] = final_lr
        return get_scheduler(
            SchedulerType.COSINE_WITH_MIN_LR, optimizer=optimizer,
            num_warmup_steps=0, num_training_steps=num_training_steps,
            scheduler_specific_kwargs=kwargs,
        )
    else:
        return get_scheduler(
            sched_type, optimizer=optimizer,
            num_warmup_steps=0, num_training_steps=num_training_steps,
            scheduler_specific_kwargs=kwargs,
        )


# ---------------------------------------------------------------------------
# HF Trainer callbacks
# ---------------------------------------------------------------------------

class PermanentCheckpointCallback(TrainerCallback):
    """Save permanent checkpoints at configured intervals.

    After each regular save, checks if the current step is a multiple of
    ``save_steps``. If so, copies the just-saved rolling checkpoint to a
    permanent directory that is never deleted by the Trainer's rolling cleanup.
    """

    def __init__(self, save_steps: int, prefix: str = "permanent-checkpoint"):
        self.save_steps = save_steps
        self.prefix = prefix

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self.save_steps <= 0:
            return
        if state.global_step > 0 and state.global_step % self.save_steps == 0:
            if state.is_world_process_zero:
                src = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                dst = Path(args.output_dir) / f"{self.prefix}-{state.global_step}"
                if src.exists() and not dst.exists():
                    shutil.copytree(src, dst)
                    logger.info(f"Saved permanent checkpoint: {dst}")
                elif not src.exists():
                    logger.warning(
                        f"Expected source checkpoint {src} not found for permanent copy."
                    )


class CheckpointMetaCallback(TrainerCallback):
    """Save checkpoint_meta.json alongside every HF Trainer checkpoint.

    This callback fires on every checkpoint save and writes the metadata file
    that enables resume/cooldown/continued training.
    """

    def __init__(
        self,
        wandb_run_id: str | None,
        output_dir: str,
        learning_rate: float,
        lr_scheduler_type: str,
        data_state_provider: Callable[[], dict] | None = None,
        data_dir: str | None = None,
        wandb_project: str | None = None,
        wandb_entity: str | None = None,
    ):
        self.wandb_run_id = wandb_run_id
        self.wandb_project = wandb_project
        self.wandb_entity = wandb_entity
        self.output_dir = output_dir
        self.learning_rate = learning_rate
        self.lr_scheduler_type = lr_scheduler_type
        self.data_state_provider = data_state_provider
        self.data_dir = data_dir

    def on_save(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        # data_state_provider may call dist.all_gather_object which requires
        # ALL ranks to participate.  Call it unconditionally to avoid deadlock.
        data_state = None
        if self.data_state_provider is not None:
            data_state = self.data_state_provider()

        if state.is_world_process_zero:
            ckpt_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            if ckpt_dir.exists():
                meta = CheckpointMeta(
                    global_step=state.global_step,
                    max_steps=state.max_steps,
                    learning_rate=self.learning_rate,
                    lr_scheduler_type=self.lr_scheduler_type,
                    wandb_run_id=self.wandb_run_id,
                    output_dir=self.output_dir,
                    data_state=data_state,
                    data_dir=self.data_dir,
                    wandb_project=self.wandb_project,
                    wandb_entity=self.wandb_entity,
                )
                meta.save(ckpt_dir)


class DataStateTrackingCallback(TrainerCallback):
    """Track total samples consumed for data resumption.

    Note: this counts processed/tokenized samples (batch_size * grad_accum per
    step).  When samples are filtered out by _process_raw_sample, the counts
    diverge slightly from raw sample counts, making data resume approximate
    rather than exact.  This is an acceptable trade-off -- the goal is to avoid
    re-processing the bulk of already-seen data, not exact reproducibility.
    """

    def __init__(self, batch_size: int, gradient_accumulation_steps: int,
                 world_size: int = 1, initial_samples: int = 0,
                 train_dataset: Any = None, num_workers: int = 1,
                 shard_exhaustion_threshold: float = 1.0,
                 initial_epoch: int = 0, initial_epoch_samples: int = 0,
                 samples_per_epoch_per_rank: int | None = None):
        self.batch_size = batch_size
        self.grad_accum = gradient_accumulation_steps
        self.world_size = world_size
        self.total_samples = initial_samples
        self._train_dataset = train_dataset
        self._num_workers = max(1, num_workers)
        self._shard_exhaustion_threshold = shard_exhaustion_threshold
        self._epoch: int = initial_epoch
        self._epoch_samples: int = initial_epoch_samples
        # When the Trainer calls add_micro_batch_samples, step-end auto-counting
        # is disabled.  _pending accumulates micro-batch counts; on_step_end
        # flushes them.
        self._pending: int = 0
        self._external_counting: bool = False
        # Per-rank threshold that triggers an epoch bump.  See class
        # docstring for derivation.  ``None`` disables auto-bump (e.g., for
        # unit tests that don't care about epoch tracking).
        self._samples_per_epoch_per_rank: int | None = samples_per_epoch_per_rank

    def set_epoch(self, epoch: int) -> None:
        """Update the current epoch for data state checkpointing."""
        self._epoch = epoch

    def add_micro_batch_samples(self, batch: dict) -> None:
        """Count actual data samples in a micro-batch.

        With padding-free packing, ``position_ids`` resets to 0 at each
        sequence boundary, so the number of zeros equals the number of
        packed sequences.  Without packing, falls back to ``input_ids``
        batch dimension.

        Call this from compute_loss/training_step for accurate counting.
        """
        self._external_counting = True
        if "position_ids" in batch:
            pos = batch["position_ids"]
            # position_ids shape: [1, total_tokens] (packed) or [B, L]
            self._pending += int((pos == 0).sum().item())
        else:
            self._pending += batch["input_ids"].size(0)

    def on_step_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        if self._external_counting:
            # Flush micro-batch counts accumulated via add_micro_batch_samples
            self.total_samples += self._pending
            self._epoch_samples += self._pending
            self._pending = 0
        else:
            # Fallback: each step = grad_accum micro-batches, each with batch_size samples
            step_samples = self.batch_size * self.grad_accum
            self.total_samples += step_samples
            self._epoch_samples += step_samples

        # Count-based epoch boundary: while the per-epoch counter has
        # reached the per-rank threshold, advance the epoch and roll the
        # over-shoot forward so long-term drift stays bounded.  The bump
        # and reset are atomic (no yield points between them) so that
        # ``_epoch_samples`` always represents samples consumed within
        # the current ``_epoch`` -- required for shuffle-seed-correct
        # exhausted-shard computation via ``get_state_dict``.
        threshold = self._samples_per_epoch_per_rank
        if threshold is not None:
            bumped = False
            while self._epoch_samples >= threshold:
                self._epoch += 1
                self._epoch_samples -= threshold
                bumped = True
            if bumped:
                on_data_epoch_bump(self._train_dataset, self._epoch)

    def on_epoch_end(self, args: TrainingArguments, state: TrainerState, control: TrainerControl, **kwargs):
        """No-op under internal cycling.

        HF Trainer fires this when its outer epoch loop ends; under an
        IterableDataset with ``max_steps`` this rarely corresponds to a
        data-epoch boundary.  Epoch advance is handled in
        ``on_step_end`` via the sample-count threshold.
        """
        pass

    def get_state_dict(self) -> dict:
        """Collect data state from all ranks for checkpoint saving.

        Uses per-epoch sample counts (not cumulative totals) for
        exhausted shard computation, so that only the current epoch's
        consumption determines which shards are exhausted.

        The persisted ``epoch`` is the MAX of ``self._epoch`` across
        ranks.  Under count-based bumping, ranks may briefly disagree
        on ``_epoch`` across a bump boundary (rank 0 has bumped to
        ``N+1`` while rank 1 is still finishing ``N``).  Persisting
        MAX skips at most ~one step's worth of epoch-N stragglers on
        lagging ranks; since ``_exhausted_shards`` clears after each
        full pass locally, those samples are revisited in subsequent
        epochs -- a bounded, small cost.  MIN would instead replay up
        to ~threshold/2 samples on leading ranks every time a save
        lands in the bump-skew window, which is significantly worse.
        """
        import torch.distributed as dist

        # Gather per-epoch samples (for exhausted shard computation)
        if self.world_size > 1:
            all_epoch_counts: list[int | None] = [None] * self.world_size
            dist.all_gather_object(all_epoch_counts, self._epoch_samples)
            per_rank_epoch_samples = list(all_epoch_counts)
            # Also gather total for informational purposes
            all_total: list[int | None] = [None] * self.world_size
            dist.all_gather_object(all_total, self.total_samples)
            total = sum(all_total)
            # Cross-rank MAX of _epoch: see docstring for the
            # MAX-vs-MIN trade-off.
            all_epochs: list[int | None] = [None] * self.world_size
            dist.all_gather_object(all_epochs, self._epoch)
            persisted_epoch = max(all_epochs)
        else:
            per_rank_epoch_samples = [self._epoch_samples]
            total = self.total_samples
            persisted_epoch = self._epoch

        data_state = {
            "total_samples_consumed": total,
            "epoch_samples_consumed": sum(per_rank_epoch_samples),
            "world_size": self.world_size,
            "epoch": persisted_epoch,
        }

        # Compute exhausted shards using per-epoch sample counts.  The
        # ``epoch`` here MUST match the persisted ``epoch`` so the shuffle
        # seed used to compute exhausted shards matches the one that will
        # be used on resume.
        if self._train_dataset is not None:
            exhausted = self._train_dataset.compute_exhausted_shards(
                per_rank_samples=per_rank_epoch_samples,
                num_workers_per_rank=self._num_workers,
                threshold=self._shard_exhaustion_threshold,
                epoch=persisted_epoch,
            )
            data_state["exhausted_shards"] = exhausted

        return data_state


# ---------------------------------------------------------------------------
# Mixed-precision output-upcast bypass
# ---------------------------------------------------------------------------

def disable_accelerate_output_upcast(model: torch.nn.Module) -> bool:
    """Strip Accelerate's ``ConvertOutputsToFp32`` shell from ``model.forward``.

    After ``Accelerator.prepare_model`` runs under bf16/fp16 mixed precision,
    ``model.forward`` is the function returned by
    ``accelerate.utils.operations.convert_outputs_to_fp32(autocast_context(orig_forward))``.
    That function has a ``__wrapped__`` attribute set to a ``ConvertOutputsToFp32``
    instance whose ``.model_forward`` is the autocast-only callable. Reinstall that
    callable as ``model.forward`` (preserving ``MethodType`` binding if the original
    was bound) so the autocast wrapper still runs but ``.float()`` is no longer
    applied to outputs -- avoiding a redundant ``[B, S, V]`` fp32 logits buffer on
    paths that materialize logits (e.g. the non-fused / Liger-off training path).

    Multi-GPU: under DDP, ``prepare_model`` wraps the BASE model's forward BEFORE
    wrapping the whole thing in ``DistributedDataParallel``, so on a DDP-wrapped
    model the shell lives on ``model.module.forward``. We unwrap to ``.module``
    first; ``DDP.forward`` keeps calling ``self.module(...)`` so autocast /
    ``prepare_for_backward`` are unaffected -- only the redundant output ``.float()``
    is removed.

    Returns ``True`` if the shell was found and stripped, ``False`` if it was not
    present -- already stripped, mixed precision off, or (importantly) Accelerate's
    internals changed so the expected wrapper is gone; the caller can warn on
    ``False`` rather than silently believing the upcast was disabled. Idempotent.
    Validated against accelerate==1.13.0 (accelerator.py:1807-1818, operations.py:794-828).
    """
    from types import MethodType

    # On a DDP-wrapped model the fp32-upcast shell is on ``.module.forward``,
    # not on the DDP wrapper's own forward. Operate on the inner module.
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        model = model.module

    forward = model.forward
    if isinstance(forward, MethodType):
        underlying = forward.__func__
        wrapped = getattr(underlying, "__wrapped__", None)
        if wrapped is None or not hasattr(wrapped, "model_forward"):
            return False  # no upcast shell present (e.g. mixed precision off); nothing to strip
        model.forward = MethodType(wrapped.model_forward, model)
    else:
        wrapped = getattr(forward, "__wrapped__", None)
        if wrapped is None or not hasattr(wrapped, "model_forward"):
            return False
        model.forward = wrapped.model_forward
    return True
