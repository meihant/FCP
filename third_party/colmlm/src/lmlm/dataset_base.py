"""Abstract base class for sharded streaming datasets used by LMLM trainers.

Provides common infrastructure for reading sharded JSONL files in streaming
mode with interleaved shard reading, shuffle buffering, distributed-aware
shard assignment, and conversion to HuggingFace IterableDatasets.

Subclasses must implement :meth:`_process_raw_sample` to define how each raw
JSON record is tokenized and transformed into the final sample dict.
"""

import hashlib
import json
import random
from abc import ABC, abstractmethod
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections.abc import Iterator
from typing import Optional, TypeVar

import torch
from datasets import IterableDataset as HFIterableDataset
from datasets import Split
from loguru import logger
from torch.utils.data import IterableDataset
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

_T = TypeVar("_T")

# Parallelism cap for reading many index.jsonl files at once.  JSON parsing
# holds the GIL, so we use processes (not threads); slurm CPU allocation is
# unreliable, so we avoid cpu_count() and use a modest fixed fan-out.
_INDEX_LOAD_MAX_WORKERS = 8


def _read_index_counts(annotations_dir: Path) -> tuple[Path, dict[str, int]]:
    """Return ``(annotations_dir, {shard_filename -> line count})``.

    Reads ``annotations_dir/index.jsonl``, which ShardedCache writes with one
    ``{"id": ..., "shard": ...}`` record per sample.  Counting occurrences per
    shard there is far cheaper than ``wc -l`` over the shard files themselves
    (the index is ~0.6% of shard bytes).

    Top-level function so it can be pickled by ``ProcessPoolExecutor``.
    """
    counts: Counter[str] = Counter()
    with open(annotations_dir / "index.jsonl", "r") as f:
        for line in f:
            if not line.strip():
                continue
            counts[json.loads(line)["shard"]] += 1
    return annotations_dir, dict(counts)


class BaseStreamingDataset(IterableDataset, ABC):
    """Abstract streaming dataset that reads sharded JSONL files.

    Handles shard discovery, distributed/worker shard assignment, interleaved
    reading, shuffle buffering, and HuggingFace IterableDataset conversion.

    Subclasses must implement:
        - :meth:`_process_raw_sample`: convert a raw JSON dict into a
          tokenized sample dict (or ``None`` to skip).

    Args:
        max_parallel_shards: Controls how many shards are read concurrently
            within each worker.  When set to a positive integer, shards are
            processed in sequential groups of this size so that fast-forwarding
            on resume only needs to skip through the current group rather than
            all shards.  When ``0`` (the default), all shards assigned to a
            worker are read at once, preserving backward-compatible behavior.
    """

    def __init__(
            self,
            data_dir: Path,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            max_seq_length: int,
            annotated_text_column: str,
            id_column: str,
            rank: int = 0,
            world_size: int = 1,
            shuffle: bool = True,
            shuffle_buffer_size: int = 10000,
            seed: int = 42,
            count_num_samples: bool = False,
            debug: bool = False,
            max_parallel_shards: int = 0,
    ):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.annotated_text_column = annotated_text_column
        self.id_column = id_column
        self.rank = rank
        self.world_size = world_size
        self.shuffle = shuffle
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.debug = debug
        self.max_parallel_shards = max_parallel_shards

        # Exhausted shard tracking for cross-device resume
        self._exhausted_shards: set[str] | None = None
        self._hf_shard_groups: list[list[str]] | None = None
        self._line_count_cache: dict[str, int] = {}
        # Starting epoch for _gen; mutated pre-iter only (by
        # apply_data_resume_state).  _gen cycles internally and advances
        # a local epoch counter; it never writes back to _gen_epoch.
        self._gen_epoch: int = 0

        self.shard_files = self._discover_shards()
        if not self.shard_files:
            raise FileNotFoundError(f"No shard files found in {data_dir}")
        logger.info(f"Found {len(self.shard_files)} shard files in {data_dir}")

        # Always prewarm counts: compute_exhausted_shards needs them at
        # checkpoint time, and the parallel read is cheap (~1.5s for 308
        # super-shards).  count_num_samples now only gates ``len()``.
        self._prewarm_line_count_cache(self.shard_files)

        self._cached_length: int | None = None
        if count_num_samples:
            self._cached_length = self._count_lines()
            logger.info(f"Total samples in {data_dir}: {self._cached_length}")

    # ------------------------------------------------------------------
    # Length helpers
    # ------------------------------------------------------------------

    def _prewarm_line_count_cache(self, paths: list[Path]) -> None:
        """Load counts for every not-yet-cached shard in ``paths`` in parallel.

        Finds the set of ``annotations/`` parent directories that still have
        uncached shards, then reads their ``index.jsonl`` files in a process
        pool.  Each read populates counts for every sibling shard, so many
        shards share one index file and the fan-out is O(num super-shards)
        rather than O(num shards).
        """
        missing_parents: set[Path] = set()
        for p in paths:
            if str(p) not in self._line_count_cache:
                missing_parents.add(Path(p).parent)
        if not missing_parents:
            return
        to_load = sorted(missing_parents)
        if len(to_load) == 1:
            # Skip process-pool overhead when there's only one index to read.
            results = [_read_index_counts(to_load[0])]
        else:
            max_workers = min(_INDEX_LOAD_MAX_WORKERS, len(to_load))
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                results = list(ex.map(_read_index_counts, to_load))
        for annotations_dir, counts in results:
            for shard_name, n in counts.items():
                self._line_count_cache[str(annotations_dir / shard_name)] = n

    def _count_lines(self) -> int:
        """Sum line counts for all shard files (cache is prewarmed in ``__init__``)."""
        return sum(self._line_count_cache[str(p)] for p in self.shard_files)

    def __len__(self) -> int:
        if self._cached_length is None:
            raise TypeError(
                f"object of type '{type(self).__name__}' has no len(). "
                f"Set count_num_samples=True to enable length computation."
            )
        return self._cached_length

    # ------------------------------------------------------------------
    # Exhausted shard tracking (cross-device resume)
    # ------------------------------------------------------------------

    def _shard_relative_path(self, shard_path: str | Path) -> str:
        """Convert a shard path to a relative path string (relative to data_dir).

        Used as the stable identifier for exhausted shard tracking.
        """
        p = Path(shard_path)
        try:
            return str(p.relative_to(self.data_dir))
        except ValueError:
            # Path is not under data_dir (e.g., already relative); return as-is
            return str(p)

    def _shard_chunks(self, shards: list[str], epoch: int) -> list[list[str]]:
        """Split shards into sequential processing chunks for one epoch.

        When ``max_parallel_shards > 0``, shards are shuffled
        (deterministically by ``seed + epoch``) and divided into chunks
        of that size.  Otherwise a single chunk containing all shards is
        returned.

        This method is the single source of truth for shard ordering --
        both :meth:`as_hf_iterable_dataset` (``_iterate_shard_group``)
        and :meth:`compute_exhausted_shards` use it to ensure the
        iteration order and the exhaustion bookkeeping stay in sync.
        """
        group_size = (
            self.max_parallel_shards
            if self.max_parallel_shards > 0
            else len(shards)
        )
        shard_order = list(range(len(shards)))
        if self.shuffle:
            rng = random.Random(self.seed + epoch)
            rng.shuffle(shard_order)

        chunks: list[list[str]] = []
        for i in range(0, len(shard_order), group_size):
            indices = shard_order[i:i + group_size]
            chunks.append([shards[idx] for idx in indices])
        return chunks

    def set_exhausted_shards(self, exhausted: set[str]) -> None:
        """Set shard paths (relative to data_dir) that have been fully consumed.

        These shards will be filtered out in as_hf_iterable_dataset on the
        next iteration, ensuring already-seen data is not replayed.
        """
        self._exhausted_shards = exhausted

    def compute_exhausted_shards(
        self,
        per_rank_samples: list[int],
        num_workers_per_rank: int,
        threshold: float = 1.0,
        epoch: int = 0,
    ) -> list[str]:
        """Compute the set of consumed shard file paths across all ranks.

        Uses the shard group structure saved by as_hf_iterable_dataset and the
        per-rank sample counts to walk through each rank's each worker's shard
        processing order, marking consumed shard groups as exhausted.

        The algorithm reproduces the same distribution that Accelerate and HF
        DataLoader use internally:
          - Rank r gets shard_groups[r::world_size]
          - Worker w within rank r gets rank_groups[w::num_workers]
          - Within each worker's shards, inner sub-groups are created based on
            max_parallel_shards (with the same seeded shuffle as ``_gen``).

        Exhausted shard tracking is per-epoch: the ``epoch`` parameter
        controls the shuffle seed (``self.seed + epoch``) to match the
        iteration order in ``_gen``.  On resume, pass the checkpoint's
        epoch so that the same shard ordering is reproduced.

        Args:
            per_rank_samples: Per-rank sample count for the **current
                epoch** (not cumulative across epochs).
            num_workers_per_rank: Number of DataLoader workers per rank.
            threshold: Fraction of a shard group's lines that must be consumed
                for it to be marked as exhausted.  1.0 = fully consumed
                (default), 0.5 = at least half consumed, etc.
            epoch: Current training epoch (controls shuffle seed).

        Returns:
            Sorted list of exhausted shard paths relative to data_dir.
        """
        if self._hf_shard_groups is None:
            logger.warning(
                "No shard group structure saved on dataset; "
                "cannot compute exhausted shards"
            )
            return []

        shard_groups = self._hf_shard_groups
        world_size = len(per_rank_samples)
        num_workers = max(1, num_workers_per_rank)

        # Start with already-known exhausted shards (from resume).
        # _gen filters these before calling _shard_chunks, so we must
        # do the same here to get matching shard orderings.
        already_exhausted = self._exhausted_shards or set()
        exhausted: set[str] = set(already_exhausted)

        for rank in range(world_size):
            rank_consumed = per_rank_samples[rank]
            rank_groups = shard_groups[rank::world_size]

            for worker_id in range(num_workers):
                worker_groups = rank_groups[worker_id::num_workers]
                if not worker_groups:
                    continue
                all_worker_shards: list[str] = []
                for g in worker_groups:
                    all_worker_shards.extend(g)

                # Filter out already-exhausted shards (matching _gen)
                active_shards = [
                    s for s in all_worker_shards
                    if self._shard_relative_path(s) not in already_exhausted
                ]

                per_worker_consumed = rank_consumed // num_workers

                for chunk in self._shard_chunks(active_shards, epoch):
                    if per_worker_consumed <= 0:
                        break
                    # Count lines with early exit when the running total
                    # exceeds what could be exhausted.
                    min_lines_needed = per_worker_consumed / threshold if threshold > 0 else float("inf")
                    chunk_lines = 0
                    for f in chunk:
                        chunk_lines += self._line_count_cache[str(f)]
                        if chunk_lines > min_lines_needed:
                            break
                    if per_worker_consumed >= chunk_lines * threshold:
                        for f in chunk:
                            exhausted.add(self._shard_relative_path(f))
                        per_worker_consumed -= chunk_lines
                    else:
                        break  # Insufficiently consumed

        return sorted(exhausted)

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _string_to_unique_id(s: str) -> int:
        """Convert a string to a deterministic unique integer using SHA256.

        Returns a 63-bit positive integer (fits in int64 without overflow).
        """
        digest = hashlib.sha256(s.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big") & 0x7FFFFFFFFFFFFFFF

    def _make_debug_id_sequence(self, raw_sample: dict, seq_length: int) -> list[int]:
        """Create a debug ID sequence of the given length.

        The ID is derived from the sample's id_column value.
        """
        sample_id = raw_sample.get(self.id_column, "")
        unique_id = self._string_to_unique_id(str(sample_id))
        return [unique_id] * seq_length

    # ------------------------------------------------------------------
    # Shard discovery & assignment
    # ------------------------------------------------------------------

    def _discover_shards(self) -> list[Path]:
        """Find all JSONL shard files whose direct parent directory is 'annotations'."""
        shards = sorted(self.data_dir.rglob("annotations/shard_*.jsonl"))
        # we shuffle it now so that dispersing shards between nodes will be random
        if self.shuffle:
            random.Random(self.seed).shuffle(shards)
        return shards

    def _get_worker_shards(self, shard_files: list[Path]) -> list[Path]:
        """Assign a disjoint subset of shards to the current data-loading worker.

        First splits shards across distributed processes (by rank/world_size),
        then splits the per-process shards across DataLoader workers.
        """
        process_shards = shard_files[self.rank:: self.world_size]

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            return process_shards
        return process_shards[worker_info.id:: worker_info.num_workers]

    # ------------------------------------------------------------------
    # Raw sample iteration
    # ------------------------------------------------------------------

    def _iterate_raw_samples_interleaved(
            self, shard_files: list[Path | str], epoch: int
    ) -> Iterator[dict]:
        """Iterate over raw JSON records by interleaving across shards."""
        shard_order = list(range(len(shard_files)))
        if self.shuffle:
            rng = random.Random(self.seed + epoch)
            rng.shuffle(shard_order)

        open_files = []
        try:
            for idx in shard_order:
                open_files.append(open(shard_files[idx], "r"))

            active = list(range(len(open_files)))
            while active:
                next_active = []
                for i in active:
                    fh = open_files[i]
                    line = fh.readline()
                    if not line:
                        continue
                    line = line.strip()
                    if line:
                        yield json.loads(line)
                    next_active.append(i)
                active = next_active
        finally:
            for fh in open_files:
                fh.close()

    def _shuffle_buffer_iter(self, raw_iter: Iterator[_T], epoch: int = 0) -> Iterator[_T]:
        """Apply shuffle buffer to an iterator of any element type."""
        if not self.shuffle or self.shuffle_buffer_size <= 1:
            yield from raw_iter
            return

        buf: list[_T] = []
        rng = random.Random(self.seed + epoch)

        for item in raw_iter:
            buf.append(item)
            if len(buf) >= self.shuffle_buffer_size:
                idx = rng.randrange(len(buf))
                yield buf[idx]
                buf[idx] = buf[-1]
                buf.pop()

        rng.shuffle(buf)
        yield from buf

    # ------------------------------------------------------------------
    # Sample processing (abstract)
    # ------------------------------------------------------------------

    @abstractmethod
    def _process_raw_sample(self, raw_sample: dict) -> dict | None:
        """Tokenize a single raw JSON sample.

        Returns:
            A dict with at least ``input_ids`` and ``labels``, or ``None``
            to skip the sample.
        """
        ...

    # ------------------------------------------------------------------
    # Iteration
    # ------------------------------------------------------------------

    def _process_raw_iter(self, raw_iter: Iterator[dict], epoch: int = 0) -> Iterator[dict]:
        """Apply shuffle buffer and tokenization to a raw sample iterator."""
        buffered_iter = self._shuffle_buffer_iter(raw_iter, epoch=epoch)

        skipped = 0
        for raw_sample in buffered_iter:
            processed = self._process_raw_sample(raw_sample)
            if processed is None:
                skipped += 1
                continue
            yield processed

        if skipped > 0:
            logger.debug(f"Skipped {skipped} samples (missing annotated text)")

    def _process_shards(self, shard_files: list[Path | str], epoch: int = 0) -> Iterator[dict]:
        """Tokenize and yield samples from the given shard files."""
        raw_iter = self._iterate_raw_samples_interleaved(shard_files, epoch=epoch)
        yield from self._process_raw_iter(raw_iter, epoch=epoch)

    def __iter__(self) -> Iterator[dict]:
        """Single-pass iteration over worker-assigned shards.

        Used by PyTorch DataLoader for sample logging before training
        starts.  The actual training data path goes through
        :meth:`as_hf_iterable_dataset` instead.
        """
        worker_shards = self._get_worker_shards(self.shard_files)
        yield from self._process_shards(worker_shards, epoch=0)

    # ------------------------------------------------------------------
    # HuggingFace IterableDataset conversion
    # ------------------------------------------------------------------

    def as_hf_iterable_dataset(self,
                               num_shards: int,
                               split: Optional[Split] = None) -> HFIterableDataset:
        """Wrap as a HuggingFace IterableDataset for use with TRL's pack_dataset.

        Shard file paths are pre-shuffled and grouped into ``num_shards`` groups.
        Each generator instance receives ALL shard paths for its group, allowing
        proper interleaved reading within each worker. The accelerator will
        distribute these groups across processes and DataLoader workers.

        Args:
            num_shards: Number of outer shards to create. Should typically be
                ``world_size * dataloader_num_workers`` so each worker gets
                one group.
            split: HuggingFace dataset split (defaults to TRAIN).
        """
        split = split or Split.TRAIN

        shard_paths = [str(p) for p in self.shard_files]

        # Shuffle shard paths deterministically
        rng = random.Random(self.seed)
        rng.shuffle(shard_paths)

        # Group shards into num_shards groups (round-robin assignment)
        # NOTE: all shards are included here; exhausted shard filtering
        # happens inside _gen so it only applies to the current epoch.
        shard_groups: list[list[str]] = [[] for _ in range(num_shards)]
        for i, path in enumerate(shard_paths):
            shard_groups[i % num_shards].append(path)

        # Filter out empty groups (if num_shards > len(shard_paths))
        shard_groups = [g for g in shard_groups if g]

        # Save shard group structure for exhausted shard computation at checkpoint time
        self._hf_shard_groups = shard_groups

        if self.debug:
            print(f"Created {len(shard_groups)} shard groups from {len(shard_paths)} files")
            for i, g in enumerate(shard_groups):
                print(f"  Group {i}: {len(g)} shards")

        dataset_ref = self

        def _iterate_shard_group(inner_shards: list[str], epoch: int) -> Iterator[dict]:
            """Process a shard group, sub-dividing by max_parallel_shards."""
            for chunk in dataset_ref._shard_chunks(inner_shards, epoch):
                yield from dataset_ref._process_shards(chunk, epoch)

        def _gen(shards: list[list[str]]) -> Iterator[dict]:
            """Generator that cycles indefinitely over the assigned shards.

            Holds ``epoch`` and ``exhausted`` as LOCAL state; initializes them
            from ``dataset_ref._gen_epoch`` / ``dataset_ref._exhausted_shards``
            exactly once at entry so that resume (``apply_data_resume_state``)
            is respected.  After the first pass, ``exhausted`` is cleared and
            the local ``epoch`` advances; no further reads of
            ``dataset_ref._gen_epoch`` happen.

            Cycling means this generator never raises StopIteration during
            training.  Trainers advance their epoch counters from
            cumulative sample counts (see ``DataStateTrackingCallback`` and
            ``LMLMTrainer``), not from StopIteration.
            """
            epoch = dataset_ref._gen_epoch
            exhausted = dataset_ref._exhausted_shards

            while True:
                if exhausted:
                    active = []
                    for group in shards:
                        filtered = [
                            s for s in group
                            if dataset_ref._shard_relative_path(s) not in exhausted
                        ]
                        if filtered:
                            active.append(filtered)
                    n_filtered = sum(map(len, shards)) - sum(map(len, active))
                    print(
                        f"[rank={dataset_ref.rank}] Epoch {epoch}: filtered "
                        f"{n_filtered} exhausted shards, "
                        f"processing {sum(map(len, active))} shards"
                    )
                else:
                    active = shards
                    print(
                        f"[rank={dataset_ref.rank}] Epoch {epoch}: "
                        f"processing {sum(map(len, active))} shards"
                    )

                for inner_shards in active:
                    yield from _iterate_shard_group(inner_shards, epoch)

                # Advance local epoch for the next pass.
                epoch += 1
                exhausted = None

        return HFIterableDataset.from_generator(
            _gen,
            gen_kwargs={"shards": shard_groups},
            split=split,
        )

    def as_hf_iterable_dataset_in_memory(
            self,
            num_shards_per_rank: int,
            seed: int = 42,
            shuffle: bool = False,
            split: Optional[Split] = None,
    ) -> HFIterableDataset:
        """Load all samples into memory and create an index-sharded HF IterableDataset.

        Unlike :meth:`as_hf_iterable_dataset`, this method loads all raw samples
        into memory first, then divides them into balanced index-based shards.
        This ensures every rank gets exactly the same number of samples regardless
        of how many shard files exist, making it ideal for validation.

        Args:
            num_shards_per_rank: Number of shards each rank should receive.
                Total shards = ``world_size * num_shards_per_rank``.  Set this
                to match ``dataloader_num_workers`` for optimal parallelism.
            seed: Random seed for shuffling (if enabled).
            shuffle: Whether to shuffle samples before sharding.
            split: HuggingFace dataset split (defaults to VALIDATION).

        Returns:
            HuggingFace IterableDataset with balanced shards across ranks.
        """
        import numpy as np

        split = split or Split.VALIDATION

        # Load all raw samples into memory (no shuffle buffer, no worker splitting)
        logger.info(f"Loading all samples from {len(self.shard_files)} shard files into memory...")
        all_raw_samples = list(self._iterate_raw_samples_interleaved(self.shard_files, epoch=0))
        num_samples = len(all_raw_samples)
        logger.info(f"Loaded {num_samples} raw samples into memory.")

        # Create deterministic index ordering
        rng = np.random.default_rng(seed)
        all_indices = rng.permutation(num_samples) if shuffle else np.arange(num_samples)

        # Compute balanced shards
        num_effective_shards = self.world_size * num_shards_per_rank
        items_per_shard = num_samples // num_effective_shards
        usable = items_per_shard * num_effective_shards
        all_indices = all_indices[:usable]

        if usable < num_samples:
            logger.info(
                f"Using {usable}/{num_samples} samples for balanced sharding "
                f"({num_effective_shards} shards, {items_per_shard} samples each)."
            )

        # Create list of index shards
        shard_indices = [
            all_indices[i * items_per_shard:(i + 1) * items_per_shard].tolist()
            for i in range(num_effective_shards)
        ]

        dataset_ref = self
        samples_ref = all_raw_samples

        def _gen(shards: list[list[int]]):
            for shard in shards:
                for idx in shard:
                    processed = dataset_ref._process_raw_sample(samples_ref[idx])
                    if processed is not None:
                        yield processed

        return HFIterableDataset.from_generator(
            _gen,
            gen_kwargs={"shards": shard_indices},
            split=split,
        )


# ---------------------------------------------------------------------------
# Synced dataloader for multi-node early stopping
# ---------------------------------------------------------------------------


class SyncedDataLoader:
    """Wraps a dataloader so all distributed ranks stop when ANY rank exhausts its data.

    Prevents deadlocks from uneven IterableDataset shards across nodes.

    Uses ``torch.distributed.all_reduce`` with ``ReduceOp.MIN`` directly
    (rather than ``accelerator.reduce``) to guarantee correct min-reduction
    semantics across all accelerate versions.
    """

    def __init__(self, dataloader, accelerator):
        self.dataloader = dataloader
        self.accelerator = accelerator

    def __getattr__(self, name):
        return getattr(self.dataloader, name)

    def __len__(self):
        return len(self.dataloader)

    def __iter__(self):
        import torch.distributed as dist

        iterator = iter(self.dataloader)
        device = self.accelerator.device
        exhausted = False

        while True:
            batch = None
            if not exhausted:
                try:
                    batch = next(iterator)
                except StopIteration:
                    exhausted = True

            flag = torch.tensor(
                [0.0 if exhausted else 1.0],
                device=device,
            )
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)

            if flag.item() < 0.5:
                break

            assert batch is not None, (
                "SyncedDataLoader: all ranks reported data but local batch is None. "
                "This indicates a bug in the synchronisation logic."
            )
            yield batch
