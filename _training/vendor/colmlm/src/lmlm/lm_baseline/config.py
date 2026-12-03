"""Configuration dataclasses for LM Baseline training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Any

import wandb
from transformers import SchedulerType
from transformers.training_args import OptimizerNames

from common import register_pyrallis_encoders
from consts import LM_BASELINE_TRAINING_OUTPUTS_DIR, LM_BASELINE_WANDB_LOGGING_DIR, ANNOTATIONS_DATA_DIR
from lmlm.training_common import ResumeConfig, PermanentCheckpointConfig, CooldownScheduleConfig

register_pyrallis_encoders()


@dataclass(kw_only=True)
class ModelConfig:
    """Model configuration.

    Exactly one of the three model-init fields must be set:
      - architecture_name_or_path: copy architecture config only (random weights).
      - model_config_path: path to a transformers config.json or directory (random weights).
      - finetune_checkpoint: HuggingFace hub id or local path to load weights from.
    """
    tokenizer_name_or_path: str
    architecture_name_or_path: Optional[str] = None
    model_config_path: Optional[Path] = None
    finetune_checkpoint: Optional[str] = None
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    gradient_checkpointing: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"

    def __post_init__(self) -> None:
        init_fields = [
            self.architecture_name_or_path,
            self.model_config_path,
            self.finetune_checkpoint,
        ]
        num_set = sum(f is not None for f in init_fields)
        if num_set != 1:
            raise ValueError(
                "Exactly one of architecture_name_or_path, model_config_path, or "
                f"finetune_checkpoint must be set (got {num_set} set)."
            )


@dataclass(kw_only=True)
class DataConfig:
    """Data configuration for streaming annotated datasets."""
    train_data_dir: Path
    val_data_dir: Optional[Path] = None
    max_seq_length: int = 2048
    annotated_text_column: str = "annotated_text"
    id_column: str = "id"
    shuffle_buffer_size: int = 10000
    num_workers: int = 4
    pad_to_multiple_of: Optional[int] = None
    count_train_num_samples: bool = True
    count_val_num_samples: bool = True
    debug: bool = False
    max_parallel_shards: int = 0  # See BaseStreamingDataset docstring for semantics
    shard_exhaustion_threshold: float = 1.0  # Fraction of a shard that must be consumed to mark it exhausted

    def __post_init__(self):
        if self.train_data_dir is not None and not self.train_data_dir.is_absolute():
            self.train_data_dir = ANNOTATIONS_DATA_DIR / self.train_data_dir
        if self.val_data_dir is not None and not self.val_data_dir.is_absolute():
            self.val_data_dir = ANNOTATIONS_DATA_DIR / self.val_data_dir


@dataclass(kw_only=True)
class OptimizerConfig:
    """Optimizer and learning rate schedule configuration."""
    optim: OptimizerNames = OptimizerNames.ADAMW_TORCH_FUSED
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    warmup_steps: Optional[int] = None
    lr_scheduler_type: SchedulerType = SchedulerType.COSINE
    lr_scheduler_kwargs: Optional[dict[str, Any]] = None


@dataclass(kw_only=True)
class TrainingConfig:
    """Training loop configuration."""
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_steps: int = -1
    seed: int = 42
    bf16: bool = True
    fp16: bool = False
    padding_free_packing: bool = False
    eval_padding_free_packing: bool = False
    use_liger_kernel: bool = False
    # When True (requires use_liger_kernel), keep the LM head on Liger's fused
    # linear+CE path on EVERY step -- including logging/eval steps -- so the
    # [B, L, V] logits tensor is never materialized. Fine-grained per-role
    # metrics are then computed by a separate no-grad body-only forward that runs
    # Liger fused linear+CE with reduction="none" on the post-norm hidden states
    # (the kernel chunks over the vocab, so [B, L, V] never exists there either).
    # This lifts the max usable batch size, which is otherwise capped by the
    # logging-step logits materialization. Default off; when off, skip_logits is
    # only set on non-logging steps and metrics come from materialized logits.
    use_liger_fused_ce: bool = False
    # Cadence (in optimizer steps) of the no-grad fused per-role metric pass when
    # use_liger_fused_ce is on. 0 = never (max throughput; only the scalar loss is
    # logged). 1 = every step. N>=2 = every N steps. Ignored
    # unless use_liger_fused_ce=True.
    per_role_metrics_interval: int = 1
    # When True, strip Accelerate's ConvertOutputsToFp32 wrapper installed under
    # bf16/fp16 mixed precision. It calls .float() on every output tensor; on the
    # non-fused (or Liger-off) path that allocates a redundant [B, L, V] fp32
    # logits buffer the trainer never needs (CE is numerically fine on bf16
    # logits / accumulates in fp32 internally). No effect when fused CE keeps the
    # forward output to a scalar loss. Default off.
    disable_accelerate_output_upcast: bool = False
    # When True, set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before any
    # CUDA context is created (in train.py main()). Allocator policy only -- it
    # does not change training dynamics -- and sharply reduces reserved-but-
    # unallocated fragmentation. On by default; an explicit PYTORCH_CUDA_ALLOC_CONF
    # already in the environment is respected and not overridden.
    cuda_alloc_conf_expandable_segments: bool = True

    logging_first_step: bool = True
    logging_strategy: str = "steps"
    logging_steps: int = 10

    eval_on_start: bool = False
    eval_strategy: str = "no"
    eval_steps: Optional[int] = None

    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 3

    dataloader_num_workers: int = 4


@dataclass(kw_only=True)
class LoggingConfig:
    """Logging and WandB configuration."""
    output_parent_dir: Path = LM_BASELINE_WANDB_LOGGING_DIR
    wandb_project_name: str = "lm-baseline"
    wandb_run_name: Optional[str] = None
    wandb_run_id: Optional[str] = None
    wandb_tags: list[str] = field(default_factory=list)
    wandb_job_type: Optional[str] = None
    wandb_entity: Optional[str] = None
    disable: bool = False
    logger_subdir: Optional[str] = "logs"


@dataclass(kw_only=True)
class LMBaselineConfig:
    """Top-level LM Baseline training configuration."""
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    optimizer: OptimizerConfig
    logging: LoggingConfig
    output_dir: Path = LM_BASELINE_TRAINING_OUTPUTS_DIR
    resume: ResumeConfig = field(default_factory=ResumeConfig)
    permanent_checkpoints: PermanentCheckpointConfig = field(default_factory=PermanentCheckpointConfig)
    cooldown: Optional[CooldownScheduleConfig] = None

    def __post_init__(self):
        if self.training.max_steps <= 0:
            raise ValueError("Must specify max_steps > 0.")
        if self.training.use_liger_fused_ce and not self.training.use_liger_kernel:
            raise ValueError(
                "training.use_liger_fused_ce=True requires training.use_liger_kernel=True "
                "(the fused linear+CE path is installed by Liger's monkey-patch of the "
                "CausalLM forward)."
            )
        if self.training.per_role_metrics_interval < 0:
            raise ValueError(
                f"training.per_role_metrics_interval must be >= 0, got "
                f"{self.training.per_role_metrics_interval} (0=never, 1=every step, "
                f"N>=2=every N optimizer steps)."
            )
        from lmlm.training_common import ResumeMode
        if self.resume.mode == ResumeMode.COOLDOWN and self.cooldown is None:
            raise ValueError("cooldown config is required when resume.mode=cooldown")
        # Note: in cooldown, model weights are loaded from
        # ``resume.checkpoint_path`` via HF's ``resume_from_checkpoint`` (same
        # path as continue), so the user does not need to point
        # ``model.finetune_checkpoint`` at the base checkpoint.

    def set_output_dir_to_wandb_run_name(self):
        self.output_dir = self.output_dir / f"{wandb.run.project}/{wandb.run.name}"
