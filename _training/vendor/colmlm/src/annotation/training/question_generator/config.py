"""Configuration dataclasses for question generator training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Union

import wandb

from annotation.training.common import LoggingConfig, OptimizerConfig
from consts import TRAINING_OUTPUTS_DIR, ANNOTATIONS_DATA_DIR, PROMPTS_DIR


@dataclass(kw_only=True)
class LoraConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: Union[str, List[str]] = "all-linear"


@dataclass(kw_only=True)
class ModelConfig:
    """Model-specific configuration."""
    model_name_or_path: str
    trust_remote_code: bool = False
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "flash_attention_2"
    gradient_checkpointing: bool = True
    lora: Optional[LoraConfig] = field(default_factory=LoraConfig)


@dataclass(kw_only=True)
class QuestionFilteringConfig:
    """Configuration for filtering questions with future fact leakage."""
    leakage_threshold: float = 0.5
    lookahead_window: int = 5


@dataclass(kw_only=True)
class DataConfig:
    """Data-related configuration."""
    train_dataset_path: Path
    val_dataset_path: Optional[Path] = None
    original_text_max_len: Optional[int] = None  # Filter samples where original text exceeds this token count
    total_sequence_max_len: int = 2048  # Filter samples by total sequence length; also passed to trainer
    filter_non_faithful: bool = True
    val_filter_non_faithful: Optional[bool] = None
    max_edit_distance: Optional[float] = None
    val_max_edit_distance: Optional[float] = None
    question_filtering: Optional[QuestionFilteringConfig] = None
    val_question_filtering: Optional[QuestionFilteringConfig] = None

    train_on_facts_without_answers: bool = True
    
    num_train_samples: Optional[int] = None
    train_sample_fraction: Optional[float] = None
    subsample_seed: int = 18

    use_chat_template: bool = True
    system_prompt_path: Optional[Path] = None
    user_prompt_template_path: Optional[Path] = None

    max_fact_to_end_tokens: Optional[int] = None  # Max tokens from first fact to end of chunk. None = no chunking.
    next_chunk_buffer_size: Optional[int] = None  # Tokens from next chunk appended as context buffer (K).

    def __post_init__(self):
        if self.train_dataset_path is not None and not self.train_dataset_path.is_absolute():
            self.train_dataset_path = ANNOTATIONS_DATA_DIR / self.train_dataset_path
        if self.val_dataset_path is not None and not self.val_dataset_path.is_absolute():
            self.val_dataset_path = ANNOTATIONS_DATA_DIR / self.val_dataset_path
        if self.system_prompt_path is not None and not self.system_prompt_path.is_absolute():
            self.system_prompt_path = PROMPTS_DIR / self.system_prompt_path
        if self.user_prompt_template_path is not None and not self.user_prompt_template_path.is_absolute():
            self.user_prompt_template_path = PROMPTS_DIR / self.user_prompt_template_path

        if self.num_train_samples is not None and self.train_sample_fraction is not None:
            raise ValueError("Cannot specify both num_train_samples and train_sample_fraction")
        if self.train_sample_fraction is not None and (
                self.train_sample_fraction <= 0 or self.train_sample_fraction > 1):
            raise ValueError("train_sample_fraction must be > 0 and <= 1")

        assert (self.max_fact_to_end_tokens is None) == (
                    self.next_chunk_buffer_size is None), "Must specify both max_chunk_size and next_chunk_buffer_size or neither"


@dataclass(kw_only=True)
class TrainingConfig:
    """Training loop configuration."""
    output_dir: Path = TRAINING_OUTPUTS_DIR
    num_train_epochs: int = 3
    max_steps: int = -1
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    dataloader_num_workers: int = 4
    dataset_num_proc: int = 8
    seed: int = 42
    pad_to_multiple_of: int = 1024

    logging_first_step: bool = True
    logging_strategy: str = "steps"
    logging_steps: int = 10

    eval_on_start: bool = True
    eval_strategy: str = "steps"
    eval_steps: int = 100

    save_strategy: str = "steps"
    save_steps: int = 100
    save_total_limit: int = 3


@dataclass(kw_only=True)
class QuestionGeneratorExperimentConfig:
    """Top-level configuration for question generator training."""
    model: ModelConfig
    data: DataConfig
    optimizer: OptimizerConfig
    training: TrainingConfig
    logging: LoggingConfig

    def set_output_dir_to_wandb_run_name(self):
        self.training.output_dir = self.training.output_dir / f"{wandb.run.project}/{wandb.run.name}"
