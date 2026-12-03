from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional

# Re-exported so callers can import ``AskerEmbeddingConfig`` from this module.
from lmlm.index.encoder_config import AskerEmbeddingConfig  # noqa: F401


class EmbeddingMode(Enum):
    """Which embedding approach to use."""
    ASKER = "asker"
    RETRIEVER = "retriever"


@dataclass(kw_only=True)
class RetrieverEmbeddingConfig:
    """Retriever-specific settings: run LMLM-retriever forward pass.

    Keys on ``<FACT>`` hidden states over document context.
    """
    model_path: str
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    max_seq_length: int = 2048
    device: str = "cuda"
    batch_size: int = 32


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
class LargeScaleIndexConfig:
    """Top-level configuration for the large-scale embedding manager.

    The manager discovers all annotation directories under annotations_base_dir,
    submits them as slurm jobs, and monitors their progress. Each annotation
    directory is one task; each shard within it is an atomic micro-task.
    """
    # Input
    annotations_base_dir: Path
    """Root directory containing super-shards of annotations.
    The manager will recursively find all directories named 'annotations' underneath."""

    # Output
    output_base_dir: Path
    """Embeddings will be saved here, mirroring the directory structure of annotations_base_dir.
    Each 'annotations' leaf directory becomes an 'embeddings' directory in the output."""

    # Embedding settings
    embedding_dtype: str = "float16"
    """Dtype for saved embedding vectors. One of 'float16', 'float32'."""
    num_workers: int = 4
    """Number of DataLoader workers for parallel tokenization."""

    # Embedding mode — exactly one of asker / retriever must be set
    asker: Optional[AskerEmbeddingConfig] = None
    retriever: Optional[RetrieverEmbeddingConfig] = None

    # Slurm resources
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

    def __post_init__(self):
        num_set = sum(x is not None for x in [self.asker, self.retriever])
        if num_set != 1:
            raise ValueError(
                f"Exactly one of asker or retriever must be set (got {num_set})."
            )
        if not self.annotations_base_dir.is_absolute():
            raise ValueError("annotations_base_dir must be an absolute path")
        if not self.output_base_dir.is_absolute():
            raise ValueError("output_base_dir must be an absolute path")
        if not self.slurm_resources:
            raise ValueError("At least one slurm_resources entry is required")
        if self.embedding_dtype not in ("float16", "float32"):
            raise ValueError(f"embedding_dtype must be 'float16' or 'float32', got '{self.embedding_dtype}'")

    @property
    def mode(self) -> EmbeddingMode:
        return EmbeddingMode.ASKER if self.asker is not None else EmbeddingMode.RETRIEVER

    @property
    def state_file(self) -> Path:
        return self.output_base_dir / "manager_state.json"

    @property
    def manifests_dir(self) -> Path:
        return self.output_base_dir / "manifests"

    @property
    def log_dir(self) -> Path:
        return self.output_base_dir / "logs"
