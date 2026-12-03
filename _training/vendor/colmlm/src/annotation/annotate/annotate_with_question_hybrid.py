"""
Annotation script using the question-based hybrid annotator.

This script annotates text by:
1. Running an MLM model to detect fact spans
2. Using a question generator model to add questions to each detected span

Supports five input modes:
1. Dataset from HuggingFace hub (via dataset_config)
2. Prepared directory from data selection (via prepared_dir_config)
3. Pre-annotated corpus directory (via annotated_corpus_config) - regenerates questions for existing fact spans
4. Local JSON file with a list of records (via local_json_config)
5. Local JSONL file, one record per line (via local_jsonl_config)
"""

import hashlib
import json
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Optional, Any

import pyrallis
from loguru import logger

from annotation.annotate.annotation_runner import (
    run_annotation,
    DatasetConfig,
    AnnotationRunnerConfig,
    PreparedDatasetConfig,
    LocalJsonConfig,
    LocalJsonlConfig,
    load_prompts_from_local_json,
    load_prompts_from_local_jsonl,
    run_annotation_for_prepared_dir,
    DEFAULT_MAX_SHARD_SIZE_BYTES,
)
from annotation.annotate.llm_interface import Prompt
from annotation.annotate.question_hybrid_annotator import (
    QuestionHybridAnnotator,
    QuestionHybridModelConfig,
)
from annotation.annotate.sharded_cache import ShardedCache, ShardedCacheConfig
from annotation.common import take_last_parts_of_path, FACT_OPEN_TAG_PATTERN
from consts import ANNOTATIONS_DATA_DIR, DATA_SELECTION_DIR


@dataclass(kw_only=True)
class AnnotatedCorpusConfig:
    """Configuration for using a pre-annotated corpus as input.
    
    The annotated corpus should be a directory produced by another annotator,
    containing sharded annotation files with 'text' and 'annotated_text' fields.
    
    When strip_questions is True, questions are removed from existing annotations
    and new questions are generated (useful for re-generating questions with a different model).
    When False, only unannotated fact spans get questions added.
    """
    annotations_dir: Path
    strip_questions: bool = True
    splits: Optional[list[str]] = None
    num_samples_per_split: Optional[int] = None

    def __post_init__(self):
        if not self.annotations_dir.is_absolute():
            self.annotations_dir = ANNOTATIONS_DATA_DIR / self.annotations_dir
        if not self.annotations_dir.exists():
            raise FileNotFoundError(f"Annotations directory does not exist: {self.annotations_dir}")


@dataclass(kw_only=True)
class QuestionHybridVLLMConfig:
    """Configuration for vLLM backend."""
    use_vllm: bool = True
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9

    def get_cache_ready_details(self) -> dict[str, Any]:
        return {
            'use_vllm': self.use_vllm,
        }


@dataclass(kw_only=True)
class QuestionHybridAnnotationConfig:
    """Top-level configuration for question hybrid annotation."""
    model_config: QuestionHybridModelConfig
    vllm_config: QuestionHybridVLLMConfig = field(default_factory=QuestionHybridVLLMConfig)
    dataset_config: Optional[DatasetConfig] = None
    prepared_dir_config: Optional[PreparedDatasetConfig] = None
    annotated_corpus_config: Optional[AnnotatedCorpusConfig] = None
    local_json_config: Optional[LocalJsonConfig] = None
    local_jsonl_config: Optional[LocalJsonlConfig] = None
    parent_output_dir: Path
    output_prefix: str = ""
    cache_dir: Optional[Path] = None
    cache_max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES
    save_every_n: Optional[int] = None
    save_full_responses: bool = False
    allow_existing_annotations: bool = True

    def __post_init__(self):
        input_configs = [
            self.dataset_config is not None,
            self.prepared_dir_config is not None,
            self.annotated_corpus_config is not None,
            self.local_json_config is not None,
            self.local_jsonl_config is not None,
        ]
        if sum(input_configs) > 1:
            raise ValueError(
                "Only one of dataset_config, prepared_dir_config, annotated_corpus_config, "
                "local_json_config, or local_jsonl_config should be provided"
            )
        if not self.parent_output_dir.is_absolute():
            self.parent_output_dir = ANNOTATIONS_DATA_DIR / self.parent_output_dir
        if self.cache_dir is not None and not self.cache_dir.is_absolute():
            self.cache_dir = ANNOTATIONS_DATA_DIR / self.cache_dir
        if self.prepared_dir_config is not None and not self.prepared_dir_config.prepared_dir.is_absolute():
            self.prepared_dir_config.prepared_dir = DATA_SELECTION_DIR / self.prepared_dir_config.prepared_dir

    def _get_model_config_hash(self) -> str:
        """Get a hash of the model configuration for cache file naming."""
        return hashlib.sha256(json.dumps(self.model_config.get_cache_ready_details()).encode()).hexdigest()

    @property
    def output_dir(self) -> Path:
        """Get output directory."""
        if (self.dataset_config is None and self.prepared_dir_config is None
                and self.annotated_corpus_config is None and self.local_json_config is None
                and self.local_jsonl_config is None):
            raise ValueError(
                "output_dir is not available: no dataset source configured. "
                "Provide one of dataset_config, prepared_dir_config, annotated_corpus_config, "
                "local_json_config, or local_jsonl_config."
            )
        mlm_name_safe = '_'.join(take_last_parts_of_path(self.model_config.mlm_config.model_name_or_path, 2))
        qgen_name_safe = '_'.join(
            take_last_parts_of_path(self.model_config.question_generator_config.model_name_or_path, 2))
        shared_cache_details = dict(
            model_config=self.model_config.get_cache_ready_details(),
            vllm_config=self.vllm_config.get_cache_ready_details(),
        )

        if self.dataset_config is not None:
            output_dir_details = dict(
                dataset_config=pyrallis.encode(self.dataset_config),
                **shared_cache_details,
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = (f"{self.dataset_config.name.replace('/', '_')}_"
                       f"qhybrid_{mlm_name_safe}_{qgen_name_safe}_{config_hash[:16]}")
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        elif self.prepared_dir_config is not None:
            selection_config = self.prepared_dir_config.load_selection_config()
            output_dir_details = dict(
                selection_hash=selection_config.get_data_selection_hash(),
                splits=self.prepared_dir_config.splits,
                num_samples_per_split=self.prepared_dir_config.num_samples_per_split,
                **shared_cache_details,
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = (f"{selection_config.dataset_name.replace('/', '_')}_"
                       f"qhybrid_{mlm_name_safe}_{qgen_name_safe}_{config_hash[:16]}")
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        elif self.annotated_corpus_config is not None:
            corpus_dir_name = self.annotated_corpus_config.annotations_dir.name
            output_dir_details = dict(
                corpus_dir=str(self.annotated_corpus_config.annotations_dir),
                strip_questions=self.annotated_corpus_config.strip_questions,
                **shared_cache_details,
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = f"{corpus_dir_name}_qhybrid_{qgen_name_safe}_{config_hash[:16]}"
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        elif self.local_json_config is not None:
            json_stem = self.local_json_config.json_path.stem
            output_dir_details = dict(
                json_path=str(self.local_json_config.json_path),
                text_field=self.local_json_config.text_field,
                id_field=self.local_json_config.id_field,
                examples_key=self.local_json_config.examples_key,
                num_samples=self.local_json_config.num_samples,
                **shared_cache_details,
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = (f"{json_stem}_"
                       f"qhybrid_{mlm_name_safe}_{qgen_name_safe}_{config_hash[:16]}")
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"
        else:
            jsonl_stem = self.local_jsonl_config.jsonl_path.stem
            output_dir_details = dict(
                jsonl_path=str(self.local_jsonl_config.jsonl_path),
                text_field=self.local_jsonl_config.text_field,
                id_field=self.local_jsonl_config.id_field,
                num_samples=self.local_jsonl_config.num_samples,
                **shared_cache_details,
            )
            config_hash = hashlib.sha256((json.dumps(output_dir_details)).encode()).hexdigest()
            dirname = (f"{jsonl_stem}_"
                       f"qhybrid_{mlm_name_safe}_{qgen_name_safe}_{config_hash[:16]}")
            return self.parent_output_dir / f"{self.output_prefix}{dirname}"

    @property
    def cache_subdir(self) -> Optional[Path]:
        """Get cache subdirectory path for sharded cache."""
        if self.cache_dir is None:
            return None
        if (self.dataset_config is None and self.prepared_dir_config is None
                and self.annotated_corpus_config is None and self.local_json_config is None
                and self.local_jsonl_config is None):
            raise ValueError(
                "cache_subdir is not available: no dataset source configured. "
                "Provide one of dataset_config, prepared_dir_config, annotated_corpus_config, "
                "local_json_config, or local_jsonl_config."
            )

        if self.dataset_config is not None:
            dataset_details = {
                'name': self.dataset_config.name,
                'subset': self.dataset_config.subset,
                'split': self.dataset_config.split,
            }
        elif self.prepared_dir_config is not None:
            selection_config = self.prepared_dir_config.load_selection_config()
            dataset_details = {
                'name': selection_config.dataset_name,
                'subset': selection_config.dataset_subset,
                'split': selection_config.dataset_split,
            }
        elif self.annotated_corpus_config is not None:
            dataset_details = {
                'corpus_dir': str(self.annotated_corpus_config.annotations_dir),
                'strip_questions': self.annotated_corpus_config.strip_questions,
            }
        elif self.local_json_config is not None:
            dataset_details = {
                'json_path': str(self.local_json_config.json_path),
                'text_field': self.local_json_config.text_field,
                'id_field': self.local_json_config.id_field,
                'examples_key': self.local_json_config.examples_key,
            }
        else:
            dataset_details = {
                'jsonl_path': str(self.local_jsonl_config.jsonl_path),
                'text_field': self.local_jsonl_config.text_field,
                'id_field': self.local_jsonl_config.id_field,
            }

        cache_subdir_details = dict(
            dataset_details=dataset_details,
            model_config=self.model_config.get_cache_ready_details(),
        )
        config_hash = hashlib.sha256((json.dumps(cache_subdir_details)).encode()).hexdigest()
        return self.cache_dir / config_hash

    @property
    def config_file(self) -> Path:
        return self.output_dir / 'config.yaml'


def _create_annotator(config: QuestionHybridAnnotationConfig) -> QuestionHybridAnnotator:
    """Create a QuestionHybridAnnotator with the given configuration."""
    return QuestionHybridAnnotator(
        config=config.model_config,
        use_vllm=config.vllm_config.use_vllm,
        vllm_tensor_parallel_size=config.vllm_config.tensor_parallel_size,
        vllm_gpu_memory_utilization=config.vllm_config.gpu_memory_utilization,
    )


def _load_prompts_from_annotated_corpus(
        corpus_config: AnnotatedCorpusConfig,
        split: Optional[str] = None,
) -> list[Prompt]:
    """Load prompts from an annotated corpus directory.
    
    For annotated corpus input, the 'prompt' field contains either:
    - The annotated_text with questions stripped (if strip_questions=True)
    - The annotated_text as-is (if strip_questions=False)
    
    This allows the question generator to add/replace questions on existing fact spans.
    """
    def strip_questions_from_annotated(annotated_text: str) -> str:
        """Remove questions from fact tags, keeping just the fact spans."""
        return FACT_OPEN_TAG_PATTERN.sub('<FACT>', annotated_text)

    annotations_dir = corpus_config.annotations_dir
    if split is not None:
        annotations_dir = annotations_dir / split

    if not annotations_dir.exists():
        logger.warning(f"Annotations directory does not exist: {annotations_dir}")
        return []

    cache = ShardedCache(
        cache_dir=annotations_dir,
        config=ShardedCacheConfig(),
    )

    all_ids = list(cache._index.keys())
    if corpus_config.num_samples_per_split is not None:
        all_ids = all_ids[:corpus_config.num_samples_per_split]

    if not all_ids:
        return []

    logger.info(f"Loading {len(all_ids)} samples from {annotations_dir}")

    all_data = cache.get_many(all_ids)

    prompts = []
    for sample_id in all_ids:
        data = all_data.get(sample_id)
        if data is None:
            continue

        original_text = data.get('text', '')
        annotated_text = data.get('annotated_text', '')

        if corpus_config.strip_questions:
            input_text = strip_questions_from_annotated(annotated_text)
        else:
            input_text = annotated_text

        prompts.append(Prompt(
            prompt=original_text,
            id=sample_id,
            metadata={'annotated_text_input': input_text},
        ))

    return prompts


def _run_annotation_for_annotated_corpus(
        config: QuestionHybridAnnotationConfig,
) -> dict[str, dict]:
    """Run annotation for an annotated corpus input."""
    corpus_config = config.annotated_corpus_config

    if corpus_config.splits is not None:
        all_prompts: dict[str, list[Prompt]] = {}
        for split in corpus_config.splits:
            prompts = _load_prompts_from_annotated_corpus(corpus_config, split)
            if prompts:
                all_prompts[split] = prompts
                logger.info(f"Split '{split}': {len(prompts)} prompts")
            else:
                logger.info(f"Split '{split}': no prompts found, skipping")

        if not all_prompts:
            logger.warning("No prompts found in any split")
            return {}

        results = {}
        for split, prompts in all_prompts.items():
            logger.info(f"Processing split '{split}' with {len(prompts)} prompts")

            split_output_dir = config.output_dir / split
            annotator = _create_annotator(config)
            runner_config = AnnotationRunnerConfig(
                output_dir=split_output_dir,
                cache_dir=config.cache_subdir,
                cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
                save_every_n=config.save_every_n,
                save_full_responses=config.save_full_responses,
                allow_existing_annotations=config.allow_existing_annotations,
            )

            results[split] = run_annotation(
                annotator=annotator,
                runner_config=runner_config,
                prompts=prompts,
            )

        return results
    else:
        prompts = _load_prompts_from_annotated_corpus(corpus_config)
        if not prompts:
            logger.warning("No prompts found in annotated corpus")
            return {}

        annotator = _create_annotator(config)
        runner_config = AnnotationRunnerConfig(
            output_dir=config.output_dir,
            cache_dir=config.cache_subdir,
            cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
            save_every_n=config.save_every_n,
            save_full_responses=config.save_full_responses,
            allow_existing_annotations=config.allow_existing_annotations,
        )

        return run_annotation(
            annotator=annotator,
            runner_config=runner_config,
            prompts=prompts,
        )


@pyrallis.wrap()
def main(config: QuestionHybridAnnotationConfig):
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with open(config.config_file, 'w') as f:
        pyrallis.dump(config, f)

    logger.info(f"Starting question hybrid annotation")
    logger.info(f"MLM model: {config.model_config.mlm_config.model_name_or_path}")
    logger.info(f"Question generator: {config.model_config.question_generator_config.model_name_or_path}")
    logger.info(f"Using vLLM: {config.vllm_config.use_vllm}")
    logger.info(f"Output: {config.output_dir}")

    if config.dataset_config is not None:
        logger.info(f"Input: dataset {config.dataset_config.name}")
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
    elif config.prepared_dir_config is not None:
        logger.info(f"Input: prepared directory {config.prepared_dir_config.prepared_dir}")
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
    elif config.annotated_corpus_config is not None:
        logger.info(f"Input: annotated corpus {config.annotated_corpus_config.annotations_dir}")
        logger.info(f"Strip questions: {config.annotated_corpus_config.strip_questions}")
        _run_annotation_for_annotated_corpus(config)
    elif config.local_json_config is not None:
        logger.info(f"Input: local JSON {config.local_json_config.json_path}")
        prompts = load_prompts_from_local_json(config.local_json_config)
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
            prompts=prompts,
        )
    else:
        logger.info(f"Input: local JSONL {config.local_jsonl_config.jsonl_path}")
        prompts = load_prompts_from_local_jsonl(config.local_jsonl_config)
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
            prompts=prompts,
        )

    logger.info("Annotation complete!")


if __name__ == "__main__":
    main()
