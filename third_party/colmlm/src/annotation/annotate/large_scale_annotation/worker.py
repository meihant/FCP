"""
Worker script for large-scale annotation tasks.

Each slurm task runs this script with either a specific set of sample IDs
(ID mode) or a shard file row range (shard mode). The worker creates the
annotator, loads the relevant data, runs annotation, and saves output to a
task-specific directory.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyarrow.parquet as pq
import pyrallis
from datasets import load_dataset
from huggingface_hub import hf_hub_download
from loguru import logger

from annotation.annotate.annotation_runner import (
    AnnotationRunnerConfig,
    run_annotation,
    DEFAULT_MAX_SHARD_SIZE_BYTES,
)
from annotation.annotate.large_scale_annotation.config import AnnotatorType, DatasetSpec
from annotation.annotate.large_scale_annotation.task import (
    read_task_ids_file,
    read_task_shard_file,
    mark_task_complete,
    is_task_output_complete,
)
from annotation.annotate.llm_interface import BaseAnnotator, Prompt
from annotation.common import add_unique_ids_to_dataset


@dataclass(kw_only=True)
class WorkerConfig:
    """Configuration for an annotation worker task."""
    annotator_type: AnnotatorType
    annotator_config_path: Path
    task_ids_file: Path
    output_dir: Path
    dataset: DatasetSpec
    save_every_n: Optional[int] = None
    save_full_responses: bool = False
    cache_max_shard_size_bytes: int = DEFAULT_MAX_SHARD_SIZE_BYTES
    # Shard-mode fields (set when shard_mode is True)
    shard_mode: bool = False
    repo_id: Optional[str] = None
    revision: Optional[str] = None

    def __post_init__(self):
        if self.shard_mode:
            if self.repo_id is None:
                raise ValueError(
                    "shard_mode=True requires repo_id to be set "
                    "(the HuggingFace repo containing the shard files)"
                )
            if self.revision is None:
                raise ValueError(
                    "shard_mode=True requires revision to be set "
                    "(the dataset revision/commit hash)"
                )


def _load_prompts_for_ids(
        dataset_spec: DatasetSpec,
        sample_ids: list[str],
) -> list[Prompt]:
    """Load the dataset and filter to the given sample IDs, returning Prompts."""
    logger.info(f"Loading dataset {dataset_spec.name} (split={dataset_spec.split})")
    dataset = load_dataset(
        dataset_spec.name,
        dataset_spec.subset,
        split=dataset_spec.split,
        num_proc=16,
    )

    if dataset_spec.add_unique_ids:
        dataset = add_unique_ids_to_dataset(
            dataset,
            existing_id_col=dataset_spec.id_column,
            new_id_col=dataset_spec.id_column or "id",
        )

    id_col = dataset_spec.id_column or "id"
    ids_set = set(sample_ids)

    dataset = dataset.filter(
        lambda batch: [str(id_) in ids_set for id_ in batch[id_col]],
        batched=True,
        batch_size=1000,
        num_proc=16,
        desc="Filtering to task IDs",
    )

    prompts = []
    for row in dataset.select_columns([dataset_spec.text_column, id_col]).to_pandas().itertuples():
        prompts.append(Prompt(prompt=getattr(row, dataset_spec.text_column), id=str(getattr(row, id_col))))

    logger.info(f"Loaded {len(prompts)} prompts (requested {len(sample_ids)} IDs)")
    return prompts


def _load_prompts_from_shard(
        dataset_spec: DatasetSpec,
        shard_filename: str,
        start_row: int,
        end_row: int,
        repo_id: str,
        revision: str,
) -> list[Prompt]:
    """Load prompts from a specific row range of a parquet shard file.

    Downloads only the needed shard via hf_hub_download and reads only the
    relevant row groups for efficiency.
    """
    logger.info(
        f"Loading rows [{start_row}, {end_row}) from shard {shard_filename} "
        f"(repo={repo_id}, rev={revision[:12]}...)"
    )

    # Download the shard (cached by HF hub)
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=shard_filename,
        repo_type="dataset",
        revision=revision,
    )

    pf = pq.ParquetFile(local_path)
    num_row_groups = pf.metadata.num_row_groups

    # Find which row groups contain our range
    rg_start = 0
    needed_rgs = []
    for i in range(num_row_groups):
        rg_rows = pf.metadata.row_group(i).num_rows
        rg_end = rg_start + rg_rows
        if rg_end > start_row and rg_start < end_row:
            needed_rgs.append(i)
        rg_start = rg_end
        if rg_start >= end_row:
            break

    # Read only needed row groups and columns
    id_col = dataset_spec.id_column
    table = pf.read_row_groups(needed_rgs, columns=[dataset_spec.text_column, id_col])

    # Calculate offset within the concatenated row groups and slice
    offset_in_groups = sum(
        pf.metadata.row_group(i).num_rows for i in range(needed_rgs[0])
    )
    local_start = start_row - offset_in_groups
    local_end = end_row - offset_in_groups
    sliced = table.slice(local_start, local_end - local_start)

    # Convert to Prompt objects
    df = sliced.to_pandas()
    prompts = [
        Prompt(prompt=getattr(row, dataset_spec.text_column), id=str(getattr(row, id_col)))
        for row in df.itertuples()
    ]

    logger.info(f"Loaded {len(prompts)} prompts from shard")
    return prompts


def _create_annotator(
        annotator_type: AnnotatorType,
        annotator_config_path: Path,
) -> BaseAnnotator:
    """Create an annotator based on the type and config file.

    Loads the annotator-specific config and creates the appropriate annotator instance.
    """
    if annotator_type == AnnotatorType.MLM:
        from annotation.annotate.annotate_with_mlm import MLMAnnotationConfig, _create_annotator as create_mlm
        with annotator_config_path.open("r") as f:
            config = pyrallis.load(MLMAnnotationConfig, f)
        return create_mlm(config)

    elif annotator_type == AnnotatorType.QUESTION_HYBRID:
        from annotation.annotate.annotate_with_question_hybrid import (
            QuestionHybridAnnotationConfig, _create_annotator as create_qhybrid,
        )
        with annotator_config_path.open("r") as f:
            config = pyrallis.load(QuestionHybridAnnotationConfig, f)
        return create_qhybrid(config)

    elif annotator_type == AnnotatorType.GEMINI:
        from annotation.annotate.annotate_with_gemini import GeminiAnnotationConfig, _create_annotator as create_gemini
        with annotator_config_path.open("r") as f:
            config = pyrallis.load(GeminiAnnotationConfig, f)
        return create_gemini(config, cache=None)

    else:
        raise ValueError(f"Unknown annotator type: {annotator_type}")


@pyrallis.wrap()
def main(config: WorkerConfig):
    task_dir = config.output_dir.parent
    logger.info(f"Worker starting for task at {task_dir}")
    logger.info(f"Annotator type: {config.annotator_type.value}")

    # Check if already complete
    if is_task_output_complete(task_dir):
        logger.info("Task output already complete, skipping.")
        return

    if config.shard_mode:
        # Shard mode: read shard info from task file, load from parquet
        shard_filename, start_row, end_row = read_task_shard_file(config.task_ids_file)
        logger.info(f"Shard task: {shard_filename} [{start_row}, {end_row})")

        prompts = _load_prompts_from_shard(
            config.dataset,
            shard_filename,
            start_row,
            end_row,
            repo_id=config.repo_id,
            revision=config.revision,
        )
    else:
        # ID mode: read sample IDs from task file, load full dataset
        sample_ids = read_task_ids_file(config.task_ids_file)
        logger.info(f"Task has {len(sample_ids)} sample IDs")
        prompts = _load_prompts_for_ids(config.dataset, sample_ids)

    if not prompts:
        logger.warning("No prompts loaded, marking as complete with empty output.")
        mark_task_complete(task_dir)
        return

    # Create annotator
    logger.info("Creating annotator...")
    annotator = _create_annotator(config.annotator_type, config.annotator_config_path)

    # Run annotation
    runner_config = AnnotationRunnerConfig(
        output_dir=config.output_dir,
        cache_dir=None,
        cache_max_shard_size_bytes=config.cache_max_shard_size_bytes,
        save_every_n=config.save_every_n,
        save_full_responses=config.save_full_responses,
        allow_existing_annotations=True,
    )

    logger.info(f"Running annotation for {len(prompts)} prompts...")
    run_annotation(
        annotator=annotator,
        runner_config=runner_config,
        prompts=prompts,
    )

    mark_task_complete(task_dir)
    logger.info("Worker completed successfully.")


if __name__ == "__main__":
    main()
