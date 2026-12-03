"""Configuration dataclasses for LMLM pretraining."""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import pyrallis
import wandb
from transformers import SchedulerType
from transformers.training_args import OptimizerNames

from common import register_pyrallis_encoders
from consts import COLMLM_TRAINING_OUTPUTS_DIR, COLMLM_WANDB_LOGGING_DIR, ANNOTATIONS_DATA_DIR
from lmlm.index.core import IndexBuildSettings
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.training_common import ResumeConfig, PermanentCheckpointConfig, CooldownScheduleConfig

register_pyrallis_encoders()


class ContrastiveLossType(str, Enum):
    INFO_NCE = "info_nce"


pyrallis.encode.register(ContrastiveLossType, lambda x: x.name)


@dataclass(kw_only=True)
class ModelConfig:
    """Model configuration.

    At most one of the three model-init fields may be set:
      - architecture_name_or_path: copy architecture config only (random weights).
      - model_config_path: path to a transformers config.json or directory (random weights).
      - finetune_checkpoint: HuggingFace hub id or local path to load weights from.

    When resuming (``resume.mode != NONE``), all three must be left unset:
    ``finetune_checkpoint`` is auto-filled from ``resume.checkpoint_path`` by
    ``train.py``. The cross-field check that enforces "exactly one set when
    not resuming, zero set when resuming" lives in ``LMLMConfig.__post_init__``.
    """
    tokenizer_name_or_path: str
    architecture_name_or_path: Optional[str] = None
    model_config_path: Optional[Path] = None
    finetune_checkpoint: Optional[str] = None
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    gradient_checkpointing: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    use_same_fact_q_token: bool = True  # If True, <FACT-q> is the same as <FACT>
    freeze_base_model: bool = False  # If True, set requires_grad=False on base-LM parameters

    def __post_init__(self) -> None:
        init_fields = [
            self.architecture_name_or_path,
            self.model_config_path,
            self.finetune_checkpoint,
        ]
        num_set = sum(f is not None for f in init_fields)
        if num_set > 1:
            raise ValueError(
                "At most one of architecture_name_or_path, model_config_path, or "
                f"finetune_checkpoint may be set (got {num_set} set)."
            )


@dataclass(kw_only=True)
class ContrastiveLossConfig:
    """Configuration for the fact-question contrastive loss."""
    enabled: bool = True
    loss_type: ContrastiveLossType = ContrastiveLossType.INFO_NCE
    temperature: float = 0.07
    weight: float = 1.0
    max_embeddings: Optional[int] = None  # Max embeddings for loss computation; None = unlimited
    questions_no_grad: bool = False  # If True (requires modeling.model.use_same_fact_q_token=True), compute question embeddings without gradients. The contrastive loss then trains only the context side; questions act as fixed keys per step (still recomputed every step, just no autograd graph saved).
    use_post_sim_masking: bool = False  # If True, additionally apply a post-similarity per-query random mask that caps each query at ``max_embeddings`` candidates by randomly masking remote (cross-rank) columns; local columns are never masked.


@dataclass(kw_only=True)
class ModelingConfig:
    """Modeling configuration: model architecture and contrastive objective."""
    model: ModelConfig
    contrastive: ContrastiveLossConfig = field(default_factory=ContrastiveLossConfig)
    ntp_loss_enabled: bool = True  # If False, skip NTP CE and contribute 0 to the loss


@dataclass(kw_only=True)
class DataConfig:
    """Data configuration for streaming annotated datasets."""
    train_data_dir: Path
    val_data_dir: Optional[Path] = None
    max_seq_length: int = 2048
    max_question_length: int = 128
    text_column: str = "text"
    annotated_text_column: str = "annotated_text"
    id_column: str = "id"
    shuffle_buffer_size: int = 10000
    num_workers: int = 4
    pad_to_multiple_of: Optional[int] = None
    count_train_num_samples: bool = True
    count_val_num_samples: bool = True
    max_parallel_shards: int = 0  # See BaseStreamingDataset docstring for semantics
    shard_exhaustion_threshold: float = 1.0  # Fraction of a shard that must be consumed to mark it exhausted
    mask_question_prefix: bool = False  # If True, exclude tokens at or before the first '?' from the NTP loss (labels=-100). Inputs unchanged.
    # Optional prompt template wrapping the question prefix at training time.
    # Must contain exactly one ``{question}`` placeholder, e.g. "Q: {question}\nA: ".
    # Only valid together with ``mask_question_prefix=True``: the pre-text, the
    # question itself, and the post-text are all set to labels=-100, so neither
    # the prompt nor the question contributes to the NTP loss.
    question_prompt_template: Optional[str] = None

    def __post_init__(self):
        if self.train_data_dir is not None and not self.train_data_dir.is_absolute():
            self.train_data_dir = ANNOTATIONS_DATA_DIR / self.train_data_dir
        if self.val_data_dir is not None and not self.val_data_dir.is_absolute():
            self.val_data_dir = ANNOTATIONS_DATA_DIR / self.val_data_dir
        if self.question_prompt_template is not None:
            if not self.mask_question_prefix:
                raise ValueError(
                    "question_prompt_template requires mask_question_prefix=True; "
                    "the template's pre/post text is masked from the loss using the "
                    "same machinery as the question prefix."
                )
            if self.question_prompt_template.count("{question}") != 1:
                raise ValueError(
                    "question_prompt_template must contain exactly one '{question}' "
                    f"placeholder, got: {self.question_prompt_template!r}"
                )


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
    num_train_epochs: Optional[int] = None
    max_steps: int = -1
    # Local integration: stop at an optimizer boundary after this many source
    # documents across all ranks (packed sequences are not source documents).
    max_train_documents: Optional[int] = None
    seed: int = 42
    bf16: bool = True
    fp16: bool = False
    ntp_loss_weight: float = 1.0
    padding_free_packing: bool = False  # Use BFD sequence packing with padding-free flash attention
    eval_padding_free_packing: bool = False  # Use BFD packing for eval (usually False for readable metrics)
    use_liger_kernel: bool = False  # Apply Liger kernel monkey-patches for efficient training
    # When True, route the LM head through Liger's fused linear + CE kernel.
    # Pass labels to model.forward so the patched LlamaForCausalLM auto-detects
    # training mode + labels and takes the skip_logits branch -- the [B, L, V]
    # logits tensor is never materialized. Requires use_liger_kernel=True.
    #
    # When enabled, the per-role NTP decomposition (fact_start / answer_content /
    # rest, static/normalized perplexities) is computed
    # periodically via a separate no-grad forward gated by per_role_metrics_interval
    # (since the fused kernel doesn't expose differentiable per-token CE).
    use_liger_fused_ce: bool = False
    # Cadence (in optimizer steps) for the no-grad per-role metric pass when
    # use_liger_fused_ce is on. 0 = never (max throughput). 1 = every step.
    # N>=2 = every N optimizer steps. The metric pass
    # runs under torch.no_grad() -- no backward activations -- but it still
    # materializes [B, L, V] logits, so memory peak is bounded by it.
    per_role_metrics_interval: int = 1
    # Pass DistributedDataParallelKwargs(find_unused_parameters=True) to
    # Accelerator. Required when using embeddings_only=True on a with-grad
    # forward path (lm_head doesn't get gradients on that path, and the default
    # find_unused_parameters=False makes DDP hang waiting for it). Adds a small
    # per-forward graph-trace cost. Set this together with
    # use_q_grad_on_embeddings_only when running multi-GPU + Q-grad-ON.
    ddp_find_unused_parameters: bool = False
    # When True, the Phase-2 Q-grad-ON forward is routed through embeddings_only
    # (skip lm_head + lce). Requires DDP find_unused_parameters=True under
    # multi-GPU since lm_head no longer gets gradients on this path. Single-GPU
    # always works regardless.
    use_q_grad_on_embeddings_only: bool = False
    # When True, undo Accelerate's `convert_outputs_to_fp32` wrapper that
    # `Accelerator.prepare_model` installs around `model.forward` under bf16/fp16
    # mixed precision. The wrapper calls `.float()` on every output tensor (e.g.
    # `logits`) so downstream loss code can run in fp32. For this trainer the
    # upcast is dead weight: Liger's fused CE accumulates in fp32 internally,
    # the NTP path's `F.cross_entropy` is numerically fine on bf16 logits, and
    # the fact-embedding gradient path already runs in mixed precision. Disabling
    # the upcast saves a `[B, S, V]` fp32 buffer (~24 GiB at bs=32 ga=4,
    # seq=4096, V≈49k) -- the exact site that OOMed Accelerate's wrapper at
    # bs=32 grad-ckpt-off.
    disable_accelerate_output_upcast: bool = False
    # When True, set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True before any
    # CUDA context is created (in train.py main()). This uses CUDA virtual-memory
    # to grow allocator segments on demand instead of pre-reserving fixed blocks,
    # which sharply reduces reserved-but-unallocated fragmentation (observed
    # 30.87 GiB -> 314 MiB in the perf-opt sweep). It does not change training
    # dynamics -- purely an allocator policy -- so it is on by default. An
    # explicit PYTORCH_CUDA_ALLOC_CONF already in the environment is respected
    # and not overridden.
    cuda_alloc_conf_expandable_segments: bool = True

    # Logging frequency
    logging_first_step: bool = True
    logging_steps: int = 10

    # Evaluation frequency
    eval_on_start: bool = False
    eval_strategy: str = "no"
    eval_steps: Optional[int] = None

    # Checkpointing
    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 3
    resume_from_checkpoint: Optional[str] = None


@dataclass(kw_only=True)
class LoggingConfig:
    """Logging destination and WandB configuration."""
    output_parent_dir: Path = COLMLM_WANDB_LOGGING_DIR
    wandb_project_name: str = "lmlm-retriever"
    wandb_run_name: Optional[str] = None
    wandb_run_id: Optional[str] = None
    wandb_tags: list[str] = field(default_factory=list)
    wandb_job_type: Optional[str] = None
    wandb_entity: Optional[str] = None
    disable: bool = False
    logger_subdir: Optional[str] = "logs"


@dataclass(kw_only=True)
class RetrievalMetricsEvalConfig:
    """Classic retrieval metrics (MRR, AP@k, Recall@1) computed in-loop on ``self.eval_dataloader``.

    Two FAISS ``IndexFlatIP`` indices are built (one over question embeddings,
    one over fact embeddings) and queried in both directions. Pairing is 1:1
    via the in-batch ``fact_to_question_idx`` carried into a global pair id.

    Embeddings are L2-normalized to match the training cosine InfoNCE setup.

    When the all-gathered pool would exceed ``max_pool``, the implementation
    falls back to per-rank metric computation and reduces metric scalars via
    ``accelerator.reduce(..., reduction='mean')`` and count scalars via
    ``accelerator.reduce(..., reduction='sum')``.

    The ``top_k`` and ``max_pool`` fields are validated unconditionally
    (fail-fast on misconfiguration); this is intentional even when
    ``enabled=False`` so YAML typos surface immediately.
    """
    enabled: bool = False
    # Required when enabled=True; validated in __post_init__.
    every_n_evals: int = 0
    # Cutoff for AP@k. Hardware/dataset-dependent; required when enabled=True.
    top_k: Optional[int] = None
    # Cap on the global all-gathered pool size; when exceeded, fall back to
    # per-rank pools. Memory-dependent; required when enabled=True.
    max_pool: Optional[int] = None
    # When True, attempt FAISS GPU index (with CPU fallback). VRAM-dependent.
    use_gpu_index: bool = False
    # When True, eval exceptions propagate for debugging.
    raise_on_eval_error: bool = False

    def __post_init__(self) -> None:
        if self.enabled:
            if self.every_n_evals <= 0:
                raise ValueError(
                    f"retrieval_metrics_eval.every_n_evals must be > 0 when enabled=True "
                    f"(got {self.every_n_evals})."
                )
            if self.top_k is None:
                raise ValueError(
                    "retrieval_metrics_eval.top_k is required when enabled=True."
                )
            if self.max_pool is None:
                raise ValueError(
                    "retrieval_metrics_eval.max_pool is required when enabled=True."
                )
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError(f"retrieval_metrics_eval.top_k must be > 0, got {self.top_k}.")
        if self.max_pool is not None and self.max_pool <= 0:
            raise ValueError(f"retrieval_metrics_eval.max_pool must be > 0, got {self.max_pool}.")


@dataclass(kw_only=True)
class FullEvalDuringTrainingRetrieverSettings:
    """Retriever-side knobs mirroring ``lmlm.eval.full_eval.RetrieverSettings``."""
    # Batch size used while extracting fact embeddings for the background index.
    # Hardware/model-dependent; no default.
    index_batch_size: int
    # Maps to BatchedRetrieverDynamicReplaceConfig.batch_size. Batch size used
    # during the dynamic-replacement pass over target samples. No default.
    dynamic_batch_size: int


@dataclass(kw_only=True)
class FullEvalDuringTrainingConfig:
    """In-loop ``full_eval.py``-style PPL evaluation (rank-0 only).

    Mirrors the ``COLMLM`` branch of ``src/lmlm/eval/full_eval.py``,
    reusing the trainer's in-memory model via an ad-hoc ``RetrieverCheckpoint``.

    Per-step scratch directory:
        ``<scratch_dir or output_dir>/full_eval_during_training/step-<global_step>/``

    WARNING on ``prebuilt_index_path``: a pre-built index encodes the
    embeddings of a frozen model and will produce stale dynamic-PPL numbers
    when used during ongoing training. This knob is intended for ablations
    only and should be left unset during normal in-loop evaluation.
    """
    enabled: bool = False
    every_n_evals: int = 0  # Required when enabled=True; validated in __post_init__.

    # Data
    target_dataset_path: Optional[Path] = None  # Required when enabled=True.
    background_dataset_path: Optional[Path] = None  # Required when enabled and no prebuilt index.
    prebuilt_index_path: Optional[Path] = None  # Ablations only. Stale-index warning above.

    # Model / PPL knobs (trainer's torch_dtype / attn_implementation are authoritative)
    max_seq_length: int = 4096
    # PPL forward-pass batch size. Hardware-dependent; no default.
    ppl_batch_size: Optional[int] = None
    ppl_num_workers: int = 0
    annotated_text_column: str = "annotated_text"
    text_column: str = "text"

    # Index build
    index_build_settings: IndexBuildSettings = field(default_factory=IndexBuildSettings)
    index_num_workers: int = 0
    index_load: IndexLoadConfig = field(default_factory=IndexLoadConfig)
    retriever: Optional[FullEvalDuringTrainingRetrieverSettings] = None

    # Retrieval
    retrieval_top_k: int = 1
    # Similarity cutoff for retrieved facts. Model-dependent; no default.
    similarity_threshold: Optional[float] = None
    drop_below_threshold_facts: bool = True

    # Output / scratch
    scratch_dir: Optional[Path] = None  # Defaults to <output_dir>/full_eval_during_training/.
    cleanup: bool = True
    skip_dynamic: bool = False  # When True, only static + normalized PPL are computed.

    # Error handling
    raise_on_eval_error: bool = False

    def __post_init__(self) -> None:
        # Validate prebuilt-index path existence eagerly (fail-fast).
        if self.prebuilt_index_path is not None and not self.prebuilt_index_path.exists():
            raise FileNotFoundError(
                f"full_eval_during_training.prebuilt_index_path does not exist: "
                f"{self.prebuilt_index_path}"
            )
        if not self.enabled:
            return
        if self.every_n_evals <= 0:
            raise ValueError(
                f"full_eval_during_training.every_n_evals must be > 0 when enabled=True "
                f"(got {self.every_n_evals})."
            )
        if self.target_dataset_path is None:
            raise ValueError(
                "full_eval_during_training.target_dataset_path is required when enabled=True."
            )
        if self.prebuilt_index_path is None and self.background_dataset_path is None:
            raise ValueError(
                "full_eval_during_training requires either background_dataset_path "
                "or prebuilt_index_path when enabled=True."
            )
        if self.ppl_batch_size is None:
            raise ValueError(
                "full_eval_during_training.ppl_batch_size is required when enabled=True."
            )
        if self.similarity_threshold is None:
            raise ValueError(
                "full_eval_during_training.similarity_threshold is required when enabled=True."
            )
        if self.retriever is None:
            raise ValueError(
                "full_eval_during_training.retriever is required when enabled=True."
            )


@dataclass(kw_only=True)
class LMLMConfig:
    """Top-level LMLM pretraining configuration."""
    modeling: ModelingConfig
    data: DataConfig
    training: TrainingConfig
    optimizer: OptimizerConfig
    logging: LoggingConfig
    output_dir: Path = COLMLM_TRAINING_OUTPUTS_DIR
    resume: ResumeConfig = field(default_factory=ResumeConfig)
    permanent_checkpoints: PermanentCheckpointConfig = field(default_factory=PermanentCheckpointConfig)
    cooldown: Optional[CooldownScheduleConfig] = None
    retrieval_metrics_eval: RetrievalMetricsEvalConfig = field(default_factory=RetrievalMetricsEvalConfig)
    full_eval_during_training: FullEvalDuringTrainingConfig = field(
        default_factory=FullEvalDuringTrainingConfig,
    )

    def __post_init__(self):
        if (
            not self.modeling.ntp_loss_enabled
            and not self.modeling.contrastive.enabled
        ):
            raise ValueError(
                "At least one of modeling.ntp_loss_enabled or "
                "modeling.contrastive.enabled must be True."
            )
        if self.training.use_liger_fused_ce and not self.training.use_liger_kernel:
            raise ValueError(
                "training.use_liger_fused_ce=True requires "
                "training.use_liger_kernel=True (the fused linear+CE path is "
                "installed by Liger's monkey-patch of LlamaForCausalLM.forward; "
                "without the patch, passing labels= to model forward materializes "
                "the [B, L, V] logits tensor and defeats the optimization)."
            )
        if (
            self.training.use_q_grad_on_embeddings_only
            and not self.modeling.contrastive.questions_no_grad
            and not self.training.ddp_find_unused_parameters
        ):
            # Single-rank is OK because there's no DDP wrap, but in this codebase
            # we may run multi-GPU silently via accelerate launch. Better to
            # fail-fast: when the Q-grad-ON body-only path is on, the user must
            # also opt into find_unused_parameters so multi-GPU works.
            raise ValueError(
                "training.use_q_grad_on_embeddings_only=True with "
                "modeling.contrastive.questions_no_grad=False requires "
                "training.ddp_find_unused_parameters=True so that DDP under "
                "multi-GPU does not hang waiting for lm_head gradients on the "
                "Q-side body-only forward."
            )
        if self.training.per_role_metrics_interval < 0:
            raise ValueError(
                f"training.per_role_metrics_interval must be >= 0, got "
                f"{self.training.per_role_metrics_interval} (0=never, "
                f"1=every step, N>=2=every N optimizer steps)."
            )
        if self.modeling.contrastive.questions_no_grad and not self.modeling.model.use_same_fact_q_token:
            # questions_no_grad disables gradient flow through the question
            # forward, so the LM is only trained on the context side. This is
            # only meaningful when the question and context tokenizations
            # share the same special token; otherwise the <FACT-q> token
            # parameters never receive any gradient.
            raise ValueError(
                "modeling.contrastive.questions_no_grad=True requires "
                "modeling.model.use_same_fact_q_token=True (only then do "
                "questions share the context's <FACT> token so the LM still "
                "gets gradient signal via the context-side forward)."
            )
        if self.training.num_train_epochs is None and self.training.max_steps <= 0:
            raise ValueError("Must specify either num_train_epochs or max_steps > 0.")

        from lmlm.training_common import ResumeMode
        if self.resume.mode == ResumeMode.COOLDOWN and self.cooldown is None:
            raise ValueError("cooldown config is required when resume.mode=cooldown")

        # Cross-field check on model-init fields: they interact with resume mode.
        # When not resuming, ``_build_model`` needs exactly one source to load
        # or initialize the model from. When resuming, the model
        # must come from ``resume.checkpoint_path`` -- ``train.py`` auto-fills
        # ``finetune_checkpoint`` with it, and allowing the user to also set a
        # model-init field would silently override the resume weights (loading
        # stale weights alongside restored optimizer state, producing a loss
        # spike on the first resumed step).
        model_init_fields = {
            "architecture_name_or_path": self.modeling.model.architecture_name_or_path,
            "model_config_path": self.modeling.model.model_config_path,
            "finetune_checkpoint": self.modeling.model.finetune_checkpoint,
        }
        set_fields = [name for name, value in model_init_fields.items() if value is not None]
        if self.resume.mode == ResumeMode.NONE:
            if len(set_fields) != 1:
                raise ValueError(
                    "Exactly one of modeling.model.architecture_name_or_path, "
                    "modeling.model.model_config_path, or "
                    "modeling.model.finetune_checkpoint must be set when not "
                    f"resuming (got {len(set_fields)} set: {set_fields})."
                )
        else:
            if set_fields:
                raise ValueError(
                    f"When resuming (resume.mode={self.resume.mode.value}), none "
                    "of modeling.model.architecture_name_or_path, "
                    "modeling.model.model_config_path, or "
                    "modeling.model.finetune_checkpoint may be set -- model "
                    "weights are loaded from resume.checkpoint_path "
                    f"({self.resume.checkpoint_path}). Got set: {set_fields}. "
                    "Unset these fields in your resume YAML."
                )

    def set_output_dir_to_wandb_run_name(self):
        self.output_dir = self.output_dir / f"{wandb.run.project}/{wandb.run.name}"
