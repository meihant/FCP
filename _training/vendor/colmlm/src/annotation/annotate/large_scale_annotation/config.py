from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional


class AnnotatorType(Enum):
    """Supported annotator types for large-scale annotation."""
    MLM = "MLM"
    QUESTION_HYBRID = "QUESTION_HYBRID"
    GEMINI = "GEMINI"


@dataclass(kw_only=True)
class SlurmResourceSpec:
    """Specification for a single slurm resource configuration.

    Multiple partitions and GPU types can be specified for flexibility —
    Slurm will schedule on whichever is available first.

    max_array_size limits the number of elements in a single job array.
    If there are more tasks than this, multiple arrays will be submitted.

    max_concurrent_tasks controls the %M parameter of the job array,
    limiting how many array elements run simultaneously.
    """
    partitions: list[str]
    gpu_types: list[str]
    num_gpus: int = 1
    cpus: int = 16
    memory: str = "45000"
    time_limit: str = "1-00:00:00"
    max_array_size: int = 100
    max_concurrent_tasks: int = 10
    exclude_nodes: Optional[list[str]] = None
    """Node names to exclude from scheduling (e.g. nodes with faulty GPUs)."""

    @property
    def resource_key(self) -> str:
        """Unique key identifying this resource configuration."""
        parts = ",".join(sorted(self.partitions))
        gpus = ",".join(sorted(self.gpu_types))
        return f"{parts}__{gpus}__{self.num_gpus}"


@dataclass(kw_only=True)
class SplitConfig:
    """Configuration for splitting the dataset into train/val/test sets."""
    split_files: dict[str, Path]
    """Mapping from split name -> path to .txt file with one ID per line."""
    ids_are_post_unique_ids: bool = True
    """If True, IDs in split files match the format after add_unique_ids_to_dataset.
    If False, IDs match the original dataset IDs before add_unique_ids_to_dataset."""


@dataclass(kw_only=True)
class DatasetSpec:
    """Dataset specification for loading from HuggingFace."""
    name: str
    subset: Optional[str] = None
    split: str = "train"
    text_column: str = "text"
    id_column: Optional[str] = None
    max_samples: Optional[int] = None
    """If set, only the first max_samples samples will be processed. Useful for testing."""
    add_unique_ids: bool = True
    """If True, add index-based unique IDs via add_unique_ids_to_dataset.
    Must be False when shard_mode is True."""


@dataclass(kw_only=True)
class LargeScaleAnnotationConfig:
    """Top-level configuration for the large-scale annotation manager.

    The manager splits the dataset into tasks of ids_per_task IDs each,
    submits them as slurm jobs, and monitors their progress.
    """
    # Annotator specification
    annotator_type: AnnotatorType
    annotator_config_path: Path
    """Path to the annotator config YAML (same format as used by annotate_with_*.py scripts)."""

    # Dataset
    dataset: DatasetSpec

    # Task configuration
    ids_per_task: int

    # Output
    base_output_dir: Path
    """All task outputs will be stored under base_output_dir/tasks/{task_hash}/."""

    # Slurm resources - dict of resource configurations to use (keyed by resource name)
    slurm_resources: dict[str, SlurmResourceSpec]

    # Git
    commit: Optional[str] = None
    """Git commit hash. If None, uses current HEAD."""
    repo_url: str = "https://github.com/lil-lab/Co-LMLM.git"

    # Manager behavior
    poll_interval_seconds: int = 30
    """How often to poll slurm for job status updates."""
    max_retry_count: int = 2
    """Maximum number of retries for a failed task before giving up."""

    # Split and shuffle
    split_config: Optional[SplitConfig] = None
    """If set, split the dataset into subsets using prepared split files."""
    shuffle_before_sharding: bool = True
    """If True, shuffle sample IDs before splitting into tasks."""
    shuffle_seed: int = 18
    """Random seed for shuffling."""

    # Annotation runner settings (passed to each task's AnnotationRunnerConfig)
    save_every_n: Optional[int] = None
    save_full_responses: bool = False
    cache_max_shard_size_bytes: int = 100 * 1024 * 1024

    # Shard mode
    shard_mode: bool = False
    """If True, use shard-based loading instead of loading the entire dataset."""

    # Local consumer pool
    local_pool_size: int = 0
    """How many tasks the manager should keep pre-assigned as LOCAL at any time.
    0 disables the local pool (slurm-only behavior)."""
    demote_local_on_startup: bool = False
    """If True, at manager startup, flip all LOCAL tasks back to PENDING (and
    clear their claim files) before entering the main loop. Use this as the
    explicit escape hatch when a consumer has died while holding LOCAL tasks."""

    def __post_init__(self):
        if not self.annotator_config_path.is_absolute():
            raise ValueError("annotator_config_path must be an absolute path")
        if not self.base_output_dir.is_absolute():
            raise ValueError("base_output_dir must be an absolute path")
        if not self.slurm_resources:
            raise ValueError("At least one slurm_resources entry is required")
        if self.shard_mode:
            if self.dataset.add_unique_ids:
                raise ValueError(
                    "shard_mode=True requires dataset.add_unique_ids=False "
                    "(shard mode skips add_unique_ids_to_dataset)"
                )
            if self.dataset.id_column is None:
                raise ValueError(
                    "shard_mode=True requires dataset.id_column to be set "
                    "(the dataset must have a pre-existing ID column)"
                )
            if self.shuffle_before_sharding:
                raise ValueError(
                    "shuffle_before_sharding must be False when shard_mode is True"
                )
            if self.split_config is not None:
                raise ValueError(
                    "split_config is not supported when shard_mode is True"
                )

    @property
    def tasks_dir(self) -> Path:
        return self.base_output_dir / "tasks"

    @property
    def state_file(self) -> Path:
        return self.base_output_dir / "manager_state.json"

    @property
    def manifests_dir(self) -> Path:
        return self.base_output_dir / "manifests"

    @property
    def config_snapshot_path(self) -> Path:
        return self.base_output_dir / "annotator_config.yaml"
