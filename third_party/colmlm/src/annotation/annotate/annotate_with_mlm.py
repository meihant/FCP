"""
Annotation script using a trained MLM (token classification) model.

This script annotates text by running a BERT-style token classification model
to predict BIO labels, which are then converted to <FACT>...</FACT> tags.
"""

import hashlib
import json
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Optional

import pyrallis

from annotation.annotate.annotation_runner import (
    run_annotation, DatasetConfig, AnnotationRunnerConfig,
    PreparedDatasetConfig, run_annotation_for_prepared_dir,
    DEFAULT_MAX_SHARD_SIZE_BYTES,
)
from annotation.annotate.mlm_annotator import MLMAnnotator
from annotation.common import take_last_parts_of_path
from consts import ANNOTATIONS_DATA_DIR, DATA_SELECTION_DIR


@dataclass(kw_only=True)
class MLMModelConfig:
    """Configuration for the MLM token classification model."""
    model_name_or_path: str
    max_seq_length: int = 512
    batch_size: int = 32
    device: str = "cuda"
    use_peft: bool = False
    base_model_name_or_path: Optional[str] = None
    trust_remote_code: bool = False

    def __post_init__(self):
        if self.use_peft and self.base_model_name_or_path is None:
            raise ValueError("base_model_name_or_path is required when use_peft is True")

    def get_cache_ready_details(self) -> dict:
        return dict(
            model_name_or_path=self.model_name_or_path,
            max_seq_length=self.max_seq_length,
            use_peft=self.use_peft,
            base_model_name_or_path=self.base_model_name_or_path,
        )


@dataclass(kw_only=True)
class MLMAnnotationConfig:
    """Top-level configuration for MLM annotation."""
    mlm_config: MLMModelConfig
    dataset_config: Optional[DatasetConfig] = None
    prepared_dir_config: Optional[PreparedDatasetConfig] = None
    parent_output_dir: Path
    output_prefix: str = ""
    cache_dir: Optional[Path] = None
    cache_max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES
    save_every_n: Optional[int] = None
    save_full_responses: bool = False
    allow_existing_annotations: bool = True

    def __post_init__(self):
        if self.dataset_config is not None and self.prepared_dir_config is not None:
            raise ValueError("Only one of dataset_config or prepared_dir_config should be provided")
        if not self.parent_output_dir.is_absolute():
            self.parent_output_dir = ANNOTATIONS_DATA_DIR / self.parent_output_dir
        if self.cache_dir is not None and not self.cache_dir.is_absolute():
            self.cache_dir = ANNOTATIONS_DATA_DIR / self.cache_dir
        if self.prepared_dir_config is not None and not self.prepared_dir_config.prepared_dir.is_absolute():
            self.prepared_dir_config.prepared_dir = DATA_SELECTION_DIR / self.prepared_dir_config.prepared_dir

    def _get_model_config_hash(self) -> str:
        """Get a hash of the model configuration for cache file naming."""
        return hashlib.sha256(json.dumps(self.mlm_config.get_cache_ready_details()).encode()).hexdigest()

    @property
    def output_dir(self) -> Path:
        """Get output directory."""
        if self.dataset_config is None and self.prepared_dir_config is None:
            raise ValueError(
                "output_dir is not available: no dataset source configured. "
                "Provide either dataset_config or prepared_dir_config."
            )
        model_name_safe = '_'.join(take_last_parts_of_path(self.mlm_config.model_name_or_path, 2))
        if self.dataset_config is not None:
            output_dir_details = dict(
                dataset_config=pyrallis.encode(self.dataset_config),
                mlm_config=self.mlm_config.get_cache_ready_details(),
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = (f"{self.dataset_config.name.replace('/', '_')}_"
                       f"{model_name_safe}_mlm_{config_hash[:16]}")
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        else:
            selection_config = self.prepared_dir_config.load_selection_config()
            output_dir_details = dict(
                selection_hash=selection_config.get_data_selection_hash(),
                mlm_config=self.mlm_config.get_cache_ready_details(),
                splits=self.prepared_dir_config.splits,
                num_samples_per_split=self.prepared_dir_config.num_samples_per_split,
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = (f"{selection_config.dataset_name.replace('/', '_')}_"
                       f"{model_name_safe}_mlm_{config_hash[:16]}")
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"

    @property
    def cache_subdir(self) -> Optional[Path]:
        """Get cache subdirectory path for sharded cache."""
        if self.cache_dir is None:
            return None
        if self.dataset_config is None and self.prepared_dir_config is None:
            raise ValueError(
                "cache_subdir is not available: no dataset source configured. "
                "Provide either dataset_config or prepared_dir_config."
            )
        if self.dataset_config is not None:
            dataset_details = {
                'name': self.dataset_config.name,
                'subset': self.dataset_config.subset,
                'split': self.dataset_config.split,
            }
        else:
            selection_config = self.prepared_dir_config.load_selection_config()
            dataset_details = {
                'name': selection_config.dataset_name,
                'subset': selection_config.dataset_subset,
                'split': selection_config.dataset_split,
            }
        cache_subdir_details = dict(
            dataset_details=dataset_details,
            mlm_config=self.mlm_config.get_cache_ready_details(),
        )
        config_hash = hashlib.sha256((json.dumps(cache_subdir_details)).encode()).hexdigest()
        return self.cache_dir / config_hash

    @property
    def config_file(self) -> Path:
        return self.output_dir / 'config.yaml'


def _create_annotator(config: MLMAnnotationConfig) -> MLMAnnotator:
    """Create an MLMAnnotator with the given configuration."""
    return MLMAnnotator(
        model_name_or_path=config.mlm_config.model_name_or_path,
        max_seq_length=config.mlm_config.max_seq_length,
        batch_size=config.mlm_config.batch_size,
        device=config.mlm_config.device,
        use_peft=config.mlm_config.use_peft,
        base_model_name_or_path=config.mlm_config.base_model_name_or_path,
        trust_remote_code=config.mlm_config.trust_remote_code,
    )


@pyrallis.wrap()
def main(config: MLMAnnotationConfig):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with open(config.config_file, 'w') as f:
        pyrallis.dump(config, f)
    
    if config.dataset_config is not None:
        annotator = _create_annotator(config)
        runner_config = AnnotationRunnerConfig(
            output_dir=config.output_dir,
            cache_dir=config.cache_subdir,
            cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
            save_every_n=config.save_every_n,
            save_full_responses=config.save_full_responses,
            allow_existing_annotations=config.allow_existing_annotations,
        )

        run_annotation(
            runner_config=runner_config,
            annotator=annotator,
            dataset_config=config.dataset_config,
        )
    else:
        run_annotation_for_prepared_dir(
            prepared_config=config.prepared_dir_config,
            output_dir=config.output_dir,
            cache_dir=config.cache_subdir,
            annotator_factory=partial(_create_annotator, config),
            save_every_n=config.save_every_n,
            save_full_responses=config.save_full_responses,
            cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
            allow_existing_annotations=config.allow_existing_annotations,
        )


if __name__ == "__main__":
    main()
