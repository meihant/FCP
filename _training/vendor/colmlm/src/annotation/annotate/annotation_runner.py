import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable

import numpy as np
import pyrallis
from datasets import load_dataset
from loguru import logger
from tqdm import tqdm

from annotation.annotate.llm_interface import BaseAnnotator, Prompt
from annotation.annotate.sharded_cache import (
    ShardedCache,
    ShardedCacheConfig,
    ShardedAnnotationsOutput,
    DEFAULT_MAX_SHARD_SIZE_BYTES,
)
from annotation.common import add_unique_ids_to_dataset
from annotation.data_selection.data_selection import (
    TRAIN_IDS_FILE, VAL_IDS_FILE, TEST_IDS_FILE, CONFIG_FILE,
    DataSelectionConfig,
)
from consts import DATA_SELECTION_DIR


@dataclass
class DatasetConfig:
    name: str
    subset: Optional[str]
    split: str
    text_column: str
    id_column: str
    num_samples: int
    seed: int


@dataclass
class PreparedDatasetConfig:
    """Config for using a prepared directory from data_selection.py."""
    prepared_dir: Path
    splits: Optional[list[str]] = None
    num_samples_per_split: Optional[int] = None

    def __post_init__(self):
        if not self.prepared_dir.is_absolute():
            self.prepared_dir = DATA_SELECTION_DIR / self.prepared_dir
        if not self.prepared_dir.exists():
            raise FileNotFoundError(f"Prepared directory does not exist: {self.prepared_dir}")
        config_file = self.prepared_dir / CONFIG_FILE
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found in prepared directory: {config_file}")
        if self.splits is None:
            self.splits = ["train", "val", "test"]
        for split in self.splits:
            if split not in ["train", "val", "test"]:
                raise ValueError(f"Invalid split: {split}. Must be one of: train, val, test")

    def load_selection_config(self) -> DataSelectionConfig:
        """Load the DataSelectionConfig from the prepared directory."""
        config_file = self.prepared_dir / CONFIG_FILE
        with open(config_file, "r") as f:
            return pyrallis.load(DataSelectionConfig, f)

    def get_split_ids(self, split: str) -> list[str]:
        """Load IDs for a specific split."""
        if split == "train":
            ids_file = self.prepared_dir / TRAIN_IDS_FILE
        elif split == "val":
            ids_file = self.prepared_dir / VAL_IDS_FILE
        elif split == "test":
            ids_file = self.prepared_dir / TEST_IDS_FILE
        else:
            raise ValueError(f"Unknown split: {split}. Must be one of: train, val, test")

        if not ids_file.exists():
            return []

        with open(ids_file, "r") as f:
            return [line.strip() for line in f if line.strip()]


@dataclass(kw_only=True)
class LocalJsonConfig:
    """Config for using a local JSON file containing examples.

    Expects a JSON file with a list of records (either at top level, or under
    `examples_key`). Each record must contain a text field and an id field.
    """
    json_path: Path
    text_field: str = "text"
    id_field: str
    examples_key: Optional[str] = "examples"
    num_samples: Optional[int] = None

    def __post_init__(self):
        if not self.json_path.exists():
            raise FileNotFoundError(f"JSON file does not exist: {self.json_path}")


def load_prompts_from_local_json(config: LocalJsonConfig) -> list[Prompt]:
    """Load prompts from a local JSON file."""
    with open(config.json_path, "r") as f:
        data = json.load(f)

    if config.examples_key is not None:
        examples = data[config.examples_key]
    else:
        examples = data

    if config.num_samples is not None:
        examples = examples[:config.num_samples]

    prompts = [
        Prompt(
            prompt=example[config.text_field],
            id=str(example[config.id_field]),
        )
        for example in examples
    ]
    logger.info(f"Loaded {len(prompts)} prompts from {config.json_path}")
    return prompts


@dataclass(kw_only=True)
class LocalJsonlConfig:
    """Config for using a local JSONL file containing examples.

    Expects a JSONL file with one JSON record per line. Each record must
    contain a text field and an id field.
    """
    jsonl_path: Path
    text_field: str = "text"
    id_field: str
    num_samples: Optional[int] = None

    def __post_init__(self):
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"JSONL file does not exist: {self.jsonl_path}")


def load_prompts_from_local_jsonl(config: LocalJsonlConfig) -> list[Prompt]:
    """Load prompts from a local JSONL file (one JSON record per line)."""
    prompts: list[Prompt] = []
    with open(config.jsonl_path, "r") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            try:
                text = record[config.text_field]
                doc_id = str(record[config.id_field])
            except KeyError as e:
                raise KeyError(
                    f"Field {e} not found in JSONL record at {config.jsonl_path} line {line_num}. "
                    f"Available fields: {list(record.keys())}"
                ) from e
            prompts.append(Prompt(prompt=text, id=doc_id))
            if config.num_samples is not None and len(prompts) >= config.num_samples:
                break
    logger.info(f"Loaded {len(prompts)} prompts from {config.jsonl_path}")
    return prompts


@dataclass
class AnnotationRunnerConfig:
    output_dir: Path
    cache_dir: Optional[Path] = None
    cache_max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES
    save_every_n: Optional[int] = 100
    save_full_responses: bool = True
    allow_existing_annotations: bool = True

    @property
    def full_responses_dir(self) -> Optional[Path]:
        """Directory for sharded full responses output."""
        if not self.save_full_responses:
            return None
        return self.output_dir / "full_responses"

    @property
    def config_output_file(self) -> Path:
        return self.output_dir / "config.yaml"

    def get_cache(self) -> Optional[ShardedCache]:
        """Get the sharded cache instance if cache_dir is configured."""
        if self.cache_dir is None:
            return None
        config = ShardedCacheConfig(max_shard_size_bytes=self.cache_max_shard_size_bytes)
        return ShardedCache(cache_dir=self.cache_dir, config=config)

    def get_annotations_output(self) -> ShardedAnnotationsOutput:
        """Get the sharded annotations output instance."""
        config = ShardedCacheConfig(max_shard_size_bytes=self.cache_max_shard_size_bytes)
        return ShardedAnnotationsOutput(output_dir=self.output_dir, config=config)

    def get_full_responses_cache(self) -> Optional[ShardedCache]:
        """Get the sharded cache for full responses if enabled."""
        if not self.save_full_responses:
            return None
        config = ShardedCacheConfig(max_shard_size_bytes=self.cache_max_shard_size_bytes)
        return ShardedCache(cache_dir=self.full_responses_dir, config=config)


def load_prompts(dataset_config: DatasetConfig) -> list[Prompt]:
    """Load and subsample dataset"""
    dataset = load_dataset(
        dataset_config.name,
        dataset_config.subset,
        split=dataset_config.split,
        num_proc=16,
    )
    dataset = add_unique_ids_to_dataset(dataset, existing_id_col=dataset_config.id_column,
                                        new_id_col=dataset_config.id_column)

    dataset_indices = np.arange(len(dataset))
    rng = np.random.default_rng(seed=dataset_config.seed)
    rng.shuffle(dataset_indices)
    subsampled_indices = dataset_indices[:dataset_config.num_samples]
    subsampled_dataset = dataset.select_columns([dataset_config.text_column, dataset_config.id_column]).select(
        subsampled_indices)
    prompts = [
        Prompt(
            prompt=data_sample[dataset_config.text_column],
            id=data_sample[dataset_config.id_column],
        )
        for data_sample in subsampled_dataset
    ]
    return prompts


def load_prompts_from_prepared_dir(
        prepared_config: PreparedDatasetConfig,
        split: str,
) -> list[Prompt]:
    """Load prompts from a prepared directory for a specific split."""
    selection_config = prepared_config.load_selection_config()
    ids = prepared_config.get_split_ids(split)

    if not ids:
        logger.warning(f"No IDs found for split '{split}' in {prepared_config.prepared_dir}")
        return []

    ids_set = set(ids)

    logger.info(f"Loading dataset for split '{split}' with {len(ids)} IDs")
    dataset = load_dataset(
        selection_config.dataset_name,
        selection_config.dataset_subset,
        split=selection_config.dataset_split,
        num_proc=16,
    )
    dataset = add_unique_ids_to_dataset(dataset, existing_id_col=selection_config.id_column,
                                        new_id_col=selection_config.id_column)

    dataset = dataset.filter(
        lambda batch: [str(id_) in ids_set for id_ in batch[selection_config.id_column]],
        batched=True,
        batch_size=1000,
        num_proc=16,
        desc=f"Filtering {split} IDs"
    )

    prompts = [
        Prompt(
            prompt=sample[selection_config.text_column],
            id=str(sample[selection_config.id_column]),
        )
        for sample in dataset
    ]

    return prompts


def run_annotation_for_prepared_dir(
        prepared_config: PreparedDatasetConfig,
        output_dir: Path,
        cache_dir: Optional[Path],
        annotator_factory: Callable[[], BaseAnnotator],
        save_every_n: Optional[int] = None,
        save_full_responses: bool = True,
        cache_max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES,
        allow_existing_annotations: bool = True,
) -> dict[str, dict]:
    """
    Run annotation for specified splits in a prepared directory.
    
    Args:
        prepared_config: The prepared dataset configuration (includes splits to process)
        output_dir: Base output directory (splits will be subdirectories)
        cache_dir: Shared cache directory for all splits (sharded cache)
        annotator_factory: Factory function that creates an annotator
        save_every_n: Save every N samples
        save_full_responses: Whether to save full responses (sharded)
        cache_max_shard_size_bytes: Maximum size for each cache shard file
        allow_existing_annotations: Whether to allow adding to directories with existing annotations
        
    Returns:
        Dictionary mapping split names to their annotation results
    """
    all_prompts: dict[str, list[Prompt]] = {}

    for split in prepared_config.splits:
        prompts = load_prompts_from_prepared_dir(prepared_config, split)
        if prompts:
            if prepared_config.num_samples_per_split is not None:
                prompts = prompts[:prepared_config.num_samples_per_split]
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

        split_output_dir = output_dir / split
        annotator = annotator_factory()
        runner_config = AnnotationRunnerConfig(
            output_dir=split_output_dir,
            cache_dir=cache_dir,
            cache_max_shard_size_bytes=cache_max_shard_size_bytes,
            save_every_n=save_every_n,
            save_full_responses=save_full_responses,
            allow_existing_annotations=allow_existing_annotations,
        )

        results[split] = run_annotation(
            annotator=annotator,
            runner_config=runner_config,
            prompts=prompts,
        )

    return results


def run_annotation(
        annotator: BaseAnnotator,
        runner_config: AnnotationRunnerConfig,
        dataset_config: Optional[DatasetConfig] = None,
        prompts: Optional[list[Prompt]] = None,
) -> dict:
    """Main annotation runner using Annotator pattern with batched processing.
    
    Either dataset_config or prompts must be provided, but not both.
    
    Uses sharded cache when cache_dir is provided for efficient storage/retrieval.
    Both annotations and full_responses are saved in sharded format.
    """
    if dataset_config is None and prompts is None:
        raise ValueError("Either dataset_config or prompts must be provided")
    if dataset_config is not None and prompts is not None:
        raise ValueError("Only one of dataset_config or prompts should be provided")

    runner_config.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize sharded cache if configured
    cache = runner_config.get_cache()
    if cache is not None:
        logger.info(f"Using sharded cache at {runner_config.cache_dir}")
    
    # Initialize full responses cache if configured
    full_responses_cache = runner_config.get_full_responses_cache()

    if prompts is None:
        logger.info("Loading data")
        prompts = load_prompts(dataset_config)

    prompt_id_2_original_text = {prompt.id: prompt.prompt for prompt in prompts}
    prompt_ids = [p.id for p in prompts]

    # Step 1: Load all existing IDs from cache, full_responses, and existing annotations
    ids_in_cache = set()
    ids_in_full_responses = set()
    ids_in_existing_annotations = set()
    
    if cache is not None:
        ids_in_cache = cache.get_cached_ids(prompt_ids)
        logger.info(f"{len(ids_in_cache)} samples already in cache")
    
    if full_responses_cache is not None:
        ids_in_full_responses = full_responses_cache.get_cached_ids(prompt_ids)
        logger.info(f"{len(ids_in_full_responses)} samples already in full_responses")

    # Check existing annotations in output directory (especially important when no cache/full_responses)
    annotations_output = runner_config.get_annotations_output()
    ids_in_existing_annotations = annotations_output.get_existing_ids()
    if ids_in_existing_annotations:
        if not runner_config.allow_existing_annotations:
            raise ValueError(
                f"Output directory {runner_config.output_dir} already contains {len(ids_in_existing_annotations)} "
                f"annotations. Set allow_existing_annotations=True to continue adding to this directory."
            )
        logger.info(f"{len(ids_in_existing_annotations)} samples already in existing annotations")

    # Step 2: Filter prompts - remove if exists in cache, full_responses, or existing annotations
    ids_already_processed = ids_in_cache | ids_in_full_responses | ids_in_existing_annotations
    prompts_to_process = [p for p in prompts if p.id not in ids_already_processed]
    logger.info(f"Processing {len(prompts_to_process)} samples (already have {len(ids_already_processed)})")
    
    # Step 3: Save to full_responses any results that exist in cache but not in full_responses
    results = {}
    if full_responses_cache is not None:
        ids_in_cache_only = ids_in_cache - ids_in_full_responses
        if ids_in_cache_only:
            logger.info(f"Loading {len(ids_in_cache_only)} results from cache to save to full_responses")
            cached_results = annotator.load_responses_from_cache(cache, sample_ids=list(ids_in_cache_only),
                                                                 original_texts=prompt_id_2_original_text)
            annotator.save_raw_responses_to_cache(cached_results, full_responses_cache)
            results.update(cached_results)
    
    # Load all cached results for final output
    if ids_in_cache:
        logger.info(f"Loading {len(ids_in_cache)} cached results")
        all_cached = annotator.load_responses_from_cache(
            cache if cache is not None else full_responses_cache,
            sample_ids=list(ids_in_cache),
            original_texts=prompt_id_2_original_text,
        )
        results.update(all_cached)

    # Step 4: Process remaining prompts (no existence checks needed - already filtered)
    batch_size = runner_config.save_every_n or len(prompts_to_process)
    num_batches = (len(prompts_to_process) + batch_size - 1) // batch_size if batch_size > 0 else 0

    for i in tqdm(range(num_batches), desc="Processing batches"):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, len(prompts_to_process))
        batch = prompts_to_process[start_idx:end_idx]

        logger.info(f"Annotating batch {i + 1}/{num_batches} ({len(batch)} samples)")
        batch_results = annotator.annotate_batch(batch)
        results.update(batch_results)
        
        # Save to cache
        if cache is not None:
            annotator.save_raw_responses_to_cache(batch_results, cache)
        
        # Save to full_responses
        if full_responses_cache is not None:
            annotator.save_raw_responses_to_cache(batch_results, full_responses_cache)

        # Save batch annotations incrementally
        batch_annotations = {
            prompt.id: {'text': prompt_id_2_original_text[prompt.id],
                        'annotated_text': batch_results[prompt.id].text.strip()}
            for prompt in batch
            if prompt.id in batch_results and batch_results[prompt.id].text is not None
        }
        if batch_annotations:
            annotations_output.save_annotations(batch_annotations)

    logger.info("Saving final output")

    # Save annotations for cached results that weren't processed in batches
    # (batch annotations are already saved incrementally above)
    cached_ids_to_save = ids_in_cache - ids_in_existing_annotations
    if cached_ids_to_save:
        cached_annotations = {
            doc_id: {'text': prompt_id_2_original_text[doc_id],
                     'annotated_text': results[doc_id].text.strip()}
            for doc_id in cached_ids_to_save
            if doc_id in results and results[doc_id].text is not None
        }
        if cached_annotations:
            annotations_output.save_annotations(cached_annotations)

    # Save to sharded annotations output (annotations_output already created above)
    annotations_output.save_llm_details(annotator.get_annotator_details())
    if dataset_config is not None:
        annotations_output.save_dataset_details(pyrallis.encode(dataset_config))

    logger.info("Done")

    # Return dict for compatibility (but actual data is in sharded files)
    return {
        "llm_details": annotator.get_annotator_details(),
        "dataset_details": pyrallis.encode(dataset_config) if dataset_config else None,
        "annotation_count": len(results),
    }
