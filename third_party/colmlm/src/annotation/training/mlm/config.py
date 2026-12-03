"""Configuration dataclasses for MLM token classification training."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Union

import pyrallis
import wandb

from annotation.training.common import LoggingConfig, OptimizerConfig
from annotation.training.dataset_utils import TokenBIOLabels
from consts import TRAINING_OUTPUTS_DIR, ANNOTATIONS_DATA_DIR

pyrallis.encode.register(
    TokenBIOLabels,
    lambda x: x.name,  # encode: TokenBIOLabels.B -> "B"
)
pyrallis.decode.register(
    TokenBIOLabels,
    lambda x: TokenBIOLabels[x],  # decode: "B" -> TokenBIOLabels.B
)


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
    lora: Optional[LoraConfig] = None
    gradient_checkpointing: bool = False


@dataclass(kw_only=True)
class DataConfig:
    """Data-related configuration."""
    train_dataset_path: Path
    val_dataset_path: Optional[Path] = None
    max_seq_length: int = 512
    original_text_column: str = "text",
    annotated_text_column: str = "annotated_text",
    filter_non_faithful: bool = True
    val_filter_non_faithful: Optional[bool] = None  # If set, filter val samples. Defaults to filter_non_faithful if not specified.
    max_edit_distance: Optional[float] = None  # If set, filter train samples with edit distance > this value. Use < 1 for normalized edit distance.
    val_max_edit_distance: Optional[float] = None  # If set, filter val samples. Defaults to max_edit_distance if not specified.

    # Data subsampling
    num_train_samples: Optional[int] = None  # If set, use this many samples
    train_sample_fraction: Optional[float] = None  # If set, use this fraction of data
    subsample_seed: int = 18  # Seed for subsampling

    def __post_init__(self):
        if self.train_dataset_path is not None and not self.train_dataset_path.is_absolute():
            self.train_dataset_path = ANNOTATIONS_DATA_DIR / self.train_dataset_path
        if self.val_dataset_path is not None and not self.val_dataset_path.is_absolute():
            self.val_dataset_path = ANNOTATIONS_DATA_DIR / self.val_dataset_path

        # Validate subsampling config
        if self.num_train_samples is not None and self.train_sample_fraction is not None:
            raise ValueError("Cannot specify both num_train_samples and train_sample_fraction")
        if self.train_sample_fraction is not None and (
                self.train_sample_fraction <= 0 or self.train_sample_fraction > 1):
            raise ValueError("train_sample_fraction must be > 0 and <= 1")


@dataclass(kw_only=True)
class TrainingConfig:
    """Training loop configuration."""
    output_dir: Path = TRAINING_OUTPUTS_DIR
    num_train_epochs: int = 5
    per_device_train_batch_size: int = 16
    per_device_eval_batch_size: int = 16
    gradient_accumulation_steps: int = 1
    dataloader_num_workers: int = 4
    seed: int = 42
    pad_to_multiple_of: int = 512

    # Class weights for loss computation (optional)
    # If provided, must specify weights for all labels. Example: {O: 1.0, B: 2.0, I: 1.5}
    class_weights: Optional[dict[TokenBIOLabels, float]] = None

    # Logging frequency
    logging_first_step: bool = True
    logging_strategy: str = "steps"
    logging_steps: int = 50

    # Evaluation frequency
    eval_on_start: bool = True
    eval_strategy: str = "steps"
    eval_steps: int = 500

    # Checkpointing
    save_strategy: str = "steps"
    save_steps: int = 500
    save_total_limit: int = 3

    def __post_init__(self):
        if self.class_weights is not None:
            # Validate that all labels have weights
            missing = set(TokenBIOLabels) - set(self.class_weights.keys())
            if missing:
                raise ValueError(
                    f"class_weights must specify weights for all labels. Missing: {[l.name for l in missing]}")
            extra = set(self.class_weights.keys()) - set(TokenBIOLabels)
            if extra:
                raise ValueError(f"class_weights contains unknown labels: {extra}")


@dataclass(kw_only=True)
class MLMExperimentConfig:
    """Top-level configuration for MLM token classification training."""
    model: ModelConfig
    data: DataConfig
    optimizer: OptimizerConfig
    training: TrainingConfig
    logging: LoggingConfig

    def set_output_dir_to_wandb_run_name(self):
        self.training.output_dir = self.training.output_dir / f"{wandb.run.project}/{wandb.run.name}"
