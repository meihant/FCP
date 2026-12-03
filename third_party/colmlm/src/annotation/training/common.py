import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, TYPE_CHECKING, Union, Any

import pyrallis
import torch
import wandb
from loguru import logger
from transformers import SchedulerType
from transformers.training_args import OptimizerNames

from common import register_pyrallis_encoders
from consts import WANDB_LOGGING_DIR

if TYPE_CHECKING:
    from annotation.training.mlm.config import MLMExperimentConfig

register_pyrallis_encoders()


@dataclass(kw_only=True)
class OptimizerConfig:
    """Optimizer and learning rate schedule configuration."""
    optim: OptimizerNames = OptimizerNames.ADAMW_TORCH_FUSED
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-08
    max_grad_norm: float = 1.0
    warmup_ratio: float = 0.1
    warmup_steps: Optional[int] = None
    lr_scheduler_type: SchedulerType = SchedulerType.COSINE_WARMUP_WITH_MIN_LR
    lr_scheduler_kwargs: Optional[dict[str, Any]] = None


@dataclass(kw_only=True)
class LoggingConfig:
    output_parent_dir: Path = WANDB_LOGGING_DIR
    wandb_project_name: str
    wandb_tags: list[str] = field(default_factory=list)
    wandb_job_type: Optional[str] = None
    wandb_run_name: Optional[str] = None
    wandb_run_id: Optional[str] = None
    wandb_entity: Optional[str] = None
    disable: bool = False

    logger_subdir: Optional[str] = 'logs'


def init_wandb(config: "Union[MLMExperimentConfig, QuestionGeneratorExperimentConfig]"):
    if not config.logging.disable:
        config.logging.output_parent_dir.mkdir(exist_ok=True, parents=True)
    wandb.init(project=config.logging.wandb_project_name,
               reinit=True, name=config.logging.wandb_run_name,
               id=config.logging.wandb_run_id,
               tags=config.logging.wandb_tags,
               job_type=config.logging.wandb_job_type,
               entity=config.logging.wandb_entity,
               dir=str(config.logging.output_parent_dir / config.logging.wandb_project_name),
               mode='disabled' if config.logging.disable else None,
               resume='never')
    config.set_output_dir_to_wandb_run_name()

    wandb.config.update({'raw_config': pyrallis.encode(config)})
    wandb.define_metric("train/global_step")
    # set all other metrics to use this step
    wandb.define_metric("*", step_metric="train/global_step", step_sync=True)


def init_logging(output_parent_dir: Optional[Path], logger_subdir: Optional[Path]):
    if logger_subdir is not None:
        assert output_parent_dir is not None
        logging_dir = output_parent_dir / logger_subdir
    else:
        logging_dir = None
    configure_logger(logging_dir, multiprocess=False)


def configure_logger(logging_dir: Optional[Path], log_file: Optional[Path] = None,
                     multiprocess: bool = False, **sink_kwargs) -> Optional[Path]:
    logger.remove()
    loguru_format = "{time:YYYY-MM-DD HH:mm:ss.SSS} : {level: <8} : {file}:{function}:{line} : {message}"

    if logging_dir is not None:
        logging_dir.mkdir(exist_ok=True, parents=True)
        log_file = logging_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
        log_file = log_file.absolute()
    if log_file is not None:
        log_file.parent.mkdir(exist_ok=True, parents=True)
        logger.add(log_file, format=loguru_format, enqueue=multiprocess, level="INFO", **sink_kwargs)
    logger.add(sys.stdout, format=loguru_format, enqueue=multiprocess, level="INFO")
    return log_file


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """Convert string dtype to torch dtype."""
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map.get(dtype_str, torch.bfloat16)


def load_prompt_from_file(prompt_path: Optional[str | Path]) -> Optional[str]:
    """Load prompt text from file if path is provided."""
    if prompt_path is None:
        return None
    path = Path(prompt_path)
    return path.read_text()
