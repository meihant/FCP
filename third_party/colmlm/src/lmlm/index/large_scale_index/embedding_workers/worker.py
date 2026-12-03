"""
Worker script for large-scale embedding tasks.

Each slurm task runs this script with a specific annotations directory.
The worker loads the model once, then iterates over all shards in the directory,
embeds each shard, and saves the results. Supports resume by skipping shards
that already have output files.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pyrallis
import torch
from loguru import logger
from tqdm import tqdm

from lmlm.index.embed import (
    extract_asker_embeddings,
    extract_retriever_embeddings,
)
from lmlm.index.large_scale_index.embedding_workers.config import AskerEmbeddingConfig, RetrieverEmbeddingConfig
from lmlm.index.large_scale_index.embedding_workers.task import (
    ENTRIES_SUFFIX,
    VECTORS_SUFFIX,
    get_shard_files,
    is_shard_embedded,
    is_task_complete,
    mark_task_complete,
    shard_output_name,
)


@dataclass(kw_only=True)
class WorkerConfig:
    """Configuration for an embedding worker task."""
    annotations_dir: Path
    output_dir: Path
    embedding_dtype: str = "float16"
    num_workers: int = 4

    asker: Optional[AskerEmbeddingConfig] = None
    retriever: Optional[RetrieverEmbeddingConfig] = None

    def __post_init__(self):
        num_set = sum(x is not None for x in [self.asker, self.retriever])
        if num_set != 1:
            raise ValueError(
                f"Exactly one of asker or retriever must be set (got {num_set})."
            )


def _read_shard(shard_path: Path) -> list[dict]:
    """Read all samples from a shard JSONL file."""
    samples = []
    with shard_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    return samples


def _atomic_write(final_path: Path, write_fn: Callable[[object], None], *, binary: bool) -> None:
    """Write ``final_path`` atomically: fill a sibling temp file, fsync, rename.

    ``os.replace`` is an atomic rename within a filesystem, so the final path is
    only ever seen as absent or fully written — never as a partially flushed
    file. This prevents a killed/preempted worker (or an interrupted flush) from
    leaving a truncated output that a resume run would mistake for complete.
    """
    tmp_path = final_path.with_name(final_path.name + ".tmp")
    mode = "wb" if binary else "w"
    try:
        with tmp_path.open(mode) as f:
            write_fn(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _save_shard_embeddings(
        output_dir: Path,
        shard_filename: str,
        vectors: np.ndarray,
        entries: list[dict],
) -> None:
    """Save embedding vectors and entry metadata for a shard.

    Writes entries first, then vectors. Both are written atomically (temp file +
    fsync + rename), and the vectors file is the completion marker — if it
    exists it is guaranteed complete, so the shard is considered fully embedded.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    base = shard_output_name(shard_filename)

    entries_path = output_dir / f"{base}{ENTRIES_SUFFIX}"
    vectors_path = output_dir / f"{base}{VECTORS_SUFFIX}"

    # Write entries first
    def _write_entries(f):
        for entry in entries:
            f.write(json.dumps(entry) + "\n")

    _atomic_write(entries_path, _write_entries, binary=False)

    # Write vectors last (serves as completion marker)
    _atomic_write(vectors_path, lambda f: np.save(f, vectors), binary=True)


def _embed_shard_asker(
        samples: list[dict],
        encoder,
        asker_config: AskerEmbeddingConfig,
        embedding_dtype: str,
        num_workers: int,
) -> tuple[np.ndarray, list[dict]]:
    """Embed a shard using the asker approach (sentence-transformer on questions).

    Returns (vectors, entries) where vectors is [N, D] and entries is a list of dicts.
    """
    sample_ids = [s["id"] for s in samples]
    annotated_texts = [s.get("annotated_text", "") for s in samples]

    vectors, entries = extract_asker_embeddings(
        sample_ids=sample_ids,
        annotated_texts=annotated_texts,
        encoder=encoder,
        encoder_batch_size=asker_config.encoder_batch_size,
        num_workers=num_workers,
    )

    if len(entries) == 0:
        dtype = np.float16 if embedding_dtype == "float16" else np.float32
        return np.empty((0, 0), dtype=dtype), []

    dtype = np.float16 if embedding_dtype == "float16" else np.float32
    vectors = vectors.astype(dtype)

    entry_dicts = [
        {
            "id": e.id,
            "question": e.question,
            "fact_span": e.fact_span,
            "metadata": e.metadata,
        }
        for e in entries
    ]

    return vectors, entry_dicts


def _embed_shard_retriever(
        samples: list[dict],
        ckpt,
        retriever_config: RetrieverEmbeddingConfig,
        embedding_dtype: str,
        num_workers: int,
) -> tuple[np.ndarray, list[dict]]:
    """Embed a shard using the retriever approach (LMLM-retriever hidden states).

    Embeds via the context-keyed extractor.

    Returns (vectors, entries) where vectors is [N, D] and entries is a list of dicts.
    """
    sample_ids = [s["id"] for s in samples]
    annotated_texts = [s.get("annotated_text", "") for s in samples]

    entries = extract_retriever_embeddings(
        sample_ids=sample_ids,
        annotated_texts=annotated_texts,
        ckpt=ckpt,
        max_seq_length=retriever_config.max_seq_length,
        batch_size=retriever_config.batch_size,
        num_workers=num_workers,
    )

    if not entries:
        dtype = np.float16 if embedding_dtype == "float16" else np.float32
        return np.empty((0, 0), dtype=dtype), []

    dtype = np.float16 if embedding_dtype == "float16" else np.float32
    vectors = np.stack([e.vector for e in entries]).astype(dtype)

    # Entry dicts: always include id / fact_span / metadata. Include ``question``
    # only for the question variant so downstream ``LargeScaleIndex._resolve_results``
    # surfaces it as ``SearchResult.text_key``. The context variant keeps the
    # existing byte-compatible shape.
    entry_dicts = []
    for e in entries:
        d = {
            "id": e.id,
            "fact_span": e.fact_span,
            "metadata": e.metadata,
        }
        if e.question_text is not None:
            d["question"] = e.question_text
        entry_dicts.append(d)

    return vectors, entry_dicts


@pyrallis.wrap()
def main(config: WorkerConfig):
    logger.info(f"Worker starting for annotations at {config.annotations_dir}")
    logger.info(f"Output directory: {config.output_dir}")

    # Check if already complete
    if is_task_complete(config.output_dir):
        logger.info("Task output already complete, skipping.")
        return

    # Discover shards
    shard_files = get_shard_files(config.annotations_dir)
    if not shard_files:
        logger.warning("No shard files found, marking as complete with empty output.")
        mark_task_complete(config.output_dir)
        return

    logger.info(f"Found {len(shard_files)} shard files")

    # Load model once
    if config.asker is not None:
        logger.info(f"Loading sentence-transformer: {config.asker.encoder_model_name}")
        from lmlm.sentence_transformer_utils import load_sentence_transformer
        encoder = load_sentence_transformer(
            config.asker.encoder_model_name,
            device=config.asker.encoder_device,
            model_kwargs=config.asker.encoder_model_kwargs,
            config_kwargs=config.asker.encoder_config_kwargs,
            truncate_dim=config.asker.encoder_truncate_dim,
        )
        ckpt = None
    else:
        logger.info(f"Loading retriever checkpoint from {config.retriever.model_path}")
        from lmlm.colmlm.checkpoint import load_retriever_checkpoint
        ckpt = load_retriever_checkpoint(
            checkpoint_path=config.retriever.model_path,
            torch_dtype={"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[
                config.retriever.torch_dtype],
            trust_remote_code=config.retriever.trust_remote_code,
            attn_implementation=config.retriever.attn_implementation,
            device=config.retriever.device,
        )
        encoder = None
        logger.info(f"Model loaded. Parameters: {ckpt.model.num_parameters():,}")

    # Process each shard
    total_entries = 0
    for shard_path in tqdm(shard_files, desc="Embedding shards"):
        shard_filename = shard_path.name

        # Resume: skip already-embedded shards
        if is_shard_embedded(config.output_dir, shard_filename):
            logger.info(f"Shard {shard_filename} already embedded, skipping")
            continue

        samples = _read_shard(shard_path)
        if not samples:
            logger.warning(f"Shard {shard_filename} is empty, writing empty output")
            _save_shard_embeddings(
                config.output_dir, shard_filename,
                np.empty((0, 0), dtype=np.float16), [],
            )
            continue

        if config.asker is not None:
            vectors, entries = _embed_shard_asker(
                samples, encoder, config.asker, config.embedding_dtype, config.num_workers,
            )
        else:
            vectors, entries = _embed_shard_retriever(
                samples, ckpt, config.retriever, config.embedding_dtype, config.num_workers,
            )

        _save_shard_embeddings(config.output_dir, shard_filename, vectors, entries)
        total_entries += len(entries)
        logger.info(f"Shard {shard_filename}: {len(entries)} entries embedded")

    # Mark task complete
    mark_task_complete(config.output_dir)
    logger.info(f"Worker completed successfully. Total entries: {total_entries}")


if __name__ == "__main__":
    main()
