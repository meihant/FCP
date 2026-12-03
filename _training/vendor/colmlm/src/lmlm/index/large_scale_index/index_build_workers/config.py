"""Configuration dataclasses for the distributed FAISS index-build manager and workers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from lmlm.index.large_scale_index.embedding_workers.config import SlurmResourceSpec


@dataclass(kw_only=True)
class IndexBuildWorkersManagerConfig:
    """Top-level configuration for the distributed FAISS index-build manager.

    The manager discovers super-shards under ``embeddings_base_dir`` (each
    super-shard is a directory named ``embeddings`` written by the embedding
    pipeline), groups them into tasks under ``max_vectors_per_task``, and
    submits one SLURM array task per group. Each worker clones the trained
    (but empty) FAISS index from ``trained_index_dir``, adds its assigned
    super-shards' vectors, and writes a per-shard FAISS index file under
    ``output_base_dir/shards/task_NNNNN/``.

    After all workers finish, the user runs ``merge_index_shards.py`` to
    assemble the sharded-index directory layout consumed by
    ``ShardedIndexSearcher`` and ``merge_sharded_index.py``.
    """

    # --- Input ---
    trained_index_dir: Path
    """Absolute path to a directory containing a trained-but-empty FAISS
    index (``faiss.index`` + ``index_config.json``)."""

    embeddings_base_dir: Path
    """Absolute path to the embeddings root. Composed of super-shards (each
    a directory named ``embeddings`` produced by the embedding pipeline).
    Discovery walks via ``rglob('embeddings')``; only super-shards with a
    ``_COMPLETE`` marker are considered."""

    # --- Output ---
    output_base_dir: Path
    """Absolute path where the manager writes ``manager_state.json``,
    ``manifests/``, ``logs/``, and per-task ``shards/task_NNNNN/`` outputs."""

    # --- Task scheduling ---
    max_vectors_per_task: int
    """Per-task vector budget. The manager bin-packs super-shards greedily
    so that the sum of vectors per task does not exceed this. A super-shard
    is the atomic unit and is never split: if a single super-shard exceeds
    this budget, it is emitted as its own (oversized) task with a warning.

    Note: changing this between runs changes how super-shards group into
    tasks; the new ``task_NNNNN`` ids may map to different super-shard sets
    while ``manager_state.json`` still references completions from the old
    grouping. Treat this field as effectively immutable across resumes."""

    # --- Per-shard build settings (forwarded to the worker) ---
    add_on_gpu: bool
    """Whether to add vectors on GPU(s) in the worker. Faster but uses more
    GPU memory."""

    use_flat_ivf_build: bool
    """When True, temporarily replace an IVF's HNSW coarse quantizer with a
    Flat one (carrying the same centroids) so the ``add`` step can run on
    GPU. The original HNSW quantizer is restored before saving. Only valid
    when ``add_on_gpu=True``; on CPU builds the swap has no benefit and is
    rejected. No-op if the trained index has no IVF level or the IVF's
    coarse quantizer is not HNSW."""

    gpu_ids: Optional[list[int]] = None
    """Specific GPU IDs to use. None = use all available GPUs."""

    use_float16: bool
    """Use float16 lookup tables on GPU."""

    use_cuvs: bool
    """Route GPU index ops through NVIDIA cuVS."""

    num_loading_threads: int
    """Threads for parallel shard loading in the worker."""

    min_vectors_per_add: int
    """Minimum vectors to accumulate before each call to ``add_vectors``."""

    matryoshka_embeddings: bool
    """When True, shard embeddings have larger dim than the index's; only
    the first ``dim`` (from the trained index) dimensions are loaded
    (e.g. 1024-d matryoshka embeddings trimmed to 512-d for indexing)."""

    # --- SLURM ---
    slurm_resources: dict[str, SlurmResourceSpec]
    """Named SLURM resource configurations."""

    # --- Git ---
    commit: Optional[str] = None
    """Git commit hash. If None, uses current HEAD."""

    repo_url: str = "https://github.com/lil-lab/Co-LMLM.git"
    """URL passed verbatim to ``git clone`` in the generated SLURM job script
    when each worker bootstraps its workspace."""

    # --- Manager behavior ---
    poll_interval_seconds: int
    """How often (seconds) the manager polls SLURM for job status updates."""
    max_retry_count: int
    """Maximum number of times a failed task is resubmitted before giving up."""

    def __post_init__(self) -> None:
        for name in ("trained_index_dir", "embeddings_base_dir", "output_base_dir"):
            p = getattr(self, name)
            if not p.is_absolute():
                raise ValueError(f"{name} must be an absolute path; got {p}")
        if not self.slurm_resources:
            raise ValueError("At least one slurm_resources entry is required")
        if self.max_vectors_per_task <= 0:
            raise ValueError(
                f"max_vectors_per_task must be > 0; got {self.max_vectors_per_task}"
            )
        if self.use_flat_ivf_build and not self.add_on_gpu:
            raise ValueError("use_flat_ivf_build=True requires add_on_gpu=True")

    # --- Layout properties ---
    @property
    def state_file(self) -> Path:
        return self.output_base_dir / "manager_state.json"

    @property
    def manifests_dir(self) -> Path:
        return self.output_base_dir / "manifests"

    @property
    def per_task_config_dir(self) -> Path:
        return self.manifests_dir / "per_task"

    @property
    def log_dir(self) -> Path:
        return self.output_base_dir / "logs"

    @property
    def shards_dir(self) -> Path:
        return self.output_base_dir / "shards"

    @property
    def annotations_base_dir(self) -> Path:
        """Alias to ``embeddings_base_dir`` for the ``ManagerConfig`` Protocol
        in ``embedding_workers.manager_utils``. The protocol expects this
        attribute; for this manager it's the embeddings root."""
        return self.embeddings_base_dir


@dataclass(kw_only=True)
class IndexBuildWorkerConfig:
    """Configuration for one SLURM-array worker that builds a single shard
    of the distributed index.

    Written by the manager to ``<manifests_dir>/per_task/task_NNNNN.yaml``
    and passed to the worker via ``--config_path=...`` (avoids list-of-Path
    CLI complexity).

    Note: ``dim``, ``factory_string``, ``metric``, ``normalize`` are NOT in
    this config; they are recovered from
    ``DenseIndex.load_faiss_only(trained_index_dir).config`` at runtime.
    """

    trained_index_dir: Path
    """Absolute path to the trained-but-empty FAISS index directory."""

    super_shard_dirs: list[Path]
    """Absolute paths to the super-shard ``embeddings/`` directories assigned
    to this worker."""

    output_dir: Path
    """Absolute path of the directory this worker writes its shard outputs to."""

    # The build-settings fields below are forwarded from
    # ``IndexBuildWorkersManagerConfig`` -- see that class for field semantics.
    # No defaults here: the manager always populates them, and duplicating the
    # defaults invites drift between the two configs.
    add_on_gpu: bool
    use_flat_ivf_build: bool
    gpu_ids: Optional[list[int]]
    use_float16: bool
    use_cuvs: bool
    num_loading_threads: int
    min_vectors_per_add: int
    matryoshka_embeddings: bool

    def __post_init__(self) -> None:
        if not self.trained_index_dir.is_absolute():
            raise ValueError(
                f"trained_index_dir must be an absolute path; got {self.trained_index_dir}"
            )
        if not self.output_dir.is_absolute():
            raise ValueError(
                f"output_dir must be an absolute path; got {self.output_dir}"
            )
        for ss in self.super_shard_dirs:
            if not ss.is_absolute():
                raise ValueError(
                    f"each super_shard_dirs entry must be an absolute path; got {ss}"
                )
        if self.use_flat_ivf_build and not self.add_on_gpu:
            raise ValueError("use_flat_ivf_build=True requires add_on_gpu=True")
