"""Evaluate retrieval quality of a built large-scale FAISS index.

Samples facts from the annotation corpus, embeds the paired questions
with the retriever model, searches the index at multiple ``nprobe``
settings, and reports recall@k vs latency.

Pipeline:
    1. Discover annotation shards under the corpus directory.
    2. Sample N facts using a hierarchical sampling scheme
       (shards → documents → facts).
    3. Load the retriever checkpoint and embed all sampled questions.
    4. Load the built FAISS index.
    5. For each nprobe value:
       a. Set nprobe on the index.
       b. Search with the query vectors, measure wall-clock latency.
       c. Compute recall@k for configured k values.
    6. Save results JSON and a recall-vs-latency plot.

Usage:
    uv run src/lmlm/index/large_scale_index/eval_retrieval.py \\
        --config_path eval_config.yaml
"""

import json
import math
import multiprocessing as mp
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyrallis
import torch
from loguru import logger
from tqdm import tqdm

from lmlm.index.large_scale_index.build_index import IndexManifest
from lmlm.index.large_scale_index.search import _read_jsonl_lines_at_offsets, SqliteFaissIdMapping
from lmlm.index.loader import load_index, _apply_nprobe
from lmlm.index.index_loading_config import IndexLoadConfig, DbResolutionConfig
from lmlm.colmlm.checkpoint import load_retriever_checkpoint, RetrieverCheckpoint
from lmlm.colmlm.tokenizer_utils import parse_annotated_text, FACT_Q_TOKEN, FACT_START_TOKEN
from lmlm.colmlm.trainer import _forward_questions


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class EvalRetrievalConfig:
    """Configuration for retrieval quality evaluation."""

    # --- Paths ---
    annotations_base_dir: Path
    """Root directory containing annotation shards (``shard_*.jsonl``).
    Searched recursively."""

    index_dir: Path
    """Directory containing the built index (``faiss.index``,
    ``index_config.json``, ``manifest.json``)."""

    checkpoint_path: str
    """Path to a trained LMLM-retriever checkpoint (model + tokenizer)."""

    output_dir: Path
    """Where to save evaluation results and plots."""

    # --- Sampling ---
    num_samples: int = 10_000
    """Number of facts to sample for evaluation."""

    # --- Model ---
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    device: str = "cuda"
    max_question_length: int = 128
    embed_batch_size: int = 256

    # --- Search ---
    top_k_values: list[int] = field(default_factory=lambda: [1, 5, 10, 20, 50, 100])
    nprobe_values: list[int] = field(default_factory=lambda: [1, 4, 8, 16, 32, 64, 128, 256, 512])
    single_query_latency_samples: Optional[int] = 100
    """Number of single-query latency samples to measure. Set to None to skip."""
    use_gpu_search: bool = False
    gpu_ids: Optional[list[int]] = None
    use_float16: bool = False
    """Use float16 lookup tables on GPU. Reduces shared memory usage for IVF+PQ indices."""

    # --- Sharded search ---
    num_search_workers: int = 1
    """Number of parallel workers for sharded search.  For CPU search this
    controls the number of processes (each loads a different shard).  For
    multi-GPU search, ``gpu_ids`` determines parallelism instead."""

    # --- SQLite entry database ---
    db_path: Optional[Path] = None
    """Optional path to a SQLite entry database built by ``build_sqlite_db``.
    When provided, recall computation resolves entries via batched database
    reads instead of loading shard entry files."""

    # --- Reproducibility ---
    seed: int = 42


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

@dataclass
class SampledFact:
    """A single sampled fact with its paired question."""
    sample_id: str
    fact_idx: int
    question: str
    fact_span: str


def _read_annotation_shard(path: Path) -> list[dict]:
    """Read all samples from an annotation shard JSONL."""
    samples = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def discover_annotation_shards(base_dir: Path) -> list[Path]:
    """Recursively find all annotation shard files."""
    return sorted(base_dir.rglob("shard_*.jsonl"))


def _sample_facts_from_shard(
        args: tuple[Path, int, int],
) -> list[SampledFact]:
    """Worker function to sample facts from a single shard.

    Args:
        args: Tuple of (shard_path, shard_freq, seed).

    Returns:
        List of SampledFact from this shard.
    """
    shard_path, shard_freq, seed = args
    rng = random.Random(seed)

    docs = _read_annotation_shard(shard_path)
    if not docs:
        return []

    # Sample documents with replacement
    doc_picks = rng.choices(docs, k=shard_freq)
    doc_counts = Counter(id(d) for d in doc_picks)
    id_to_doc = {id(d): d for d in doc_picks}

    sampled: list[SampledFact] = []

    for doc_id, doc_freq in doc_counts.items():
        doc = id_to_doc[doc_id]
        annotated_text = doc.get("annotated_text", "")
        sample_id = str(doc.get("id", ""))
        if not annotated_text:
            continue

        parsed = parse_annotated_text(annotated_text)

        # Collect facts that have questions
        eligible: list[tuple[int, str, str]] = []
        for fact_idx, fact in enumerate(parsed.facts):
            if fact.question is not None:
                eligible.append((fact_idx, fact.question, fact.span_text))

        if not eligible:
            continue

        # Sample facts without replacement
        n_pick = min(doc_freq, len(eligible))
        chosen = rng.sample(eligible, n_pick)

        for fact_idx, question, span_text in chosen:
            sampled.append(SampledFact(
                sample_id=sample_id,
                fact_idx=fact_idx,
                question=question,
                fact_span=span_text,
            ))

    return sampled


def sample_facts(
        annotation_shards: list[Path],
        num_samples: int,
        rng: random.Random,
        num_workers: int = 8,
) -> list[SampledFact]:
    """Sample facts from annotation shards using hierarchical sampling.

    Procedure:
        1. Sample ``num_samples`` shards with replacement.
        2. For each shard picked K times, sample K documents with replacement.
        3. For each document picked M times, sample min(M, num_facts) facts
           without replacement.
        4. Only facts with questions are eligible.

    Returns a list of SampledFact (may be slightly fewer than num_samples
    if some documents have fewer facts than requested).
    """
    if not annotation_shards:
        raise RuntimeError("No annotation shards found")

    # Step 1: sample shards with replacement
    shard_picks = rng.choices(annotation_shards, k=num_samples)
    shard_counts = Counter(shard_picks)

    # Prepare worker arguments: (shard_path, shard_freq, seed)
    worker_args: list[tuple[Path, int, int]] = [
        (shard_path, shard_freq, rng.randint(0, 2 ** 31 - 1))
        for shard_path, shard_freq in shard_counts.items()
    ]

    sampled: list[SampledFact] = []

    # Process shards in parallel
    num_workers = min(num_workers, len(worker_args), mp.cpu_count())
    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_sample_facts_from_shard, args): args for args in worker_args}
        for future in tqdm(
                as_completed(futures), total=len(futures),
                desc="Sampling facts from shards", unit="shard"
        ):
            sampled.extend(future.result())

    logger.info(f"Sampled {len(sampled)} facts (requested {num_samples})")
    return sampled


# ---------------------------------------------------------------------------
# Question embedding
# ---------------------------------------------------------------------------

def embed_questions(
        questions: list[str],
        ckpt: RetrieverCheckpoint,
        max_question_length: int,
        batch_size: int,
        device: torch.device,
) -> np.ndarray:
    """Embed a list of question strings using the retriever model.

    Follows the same procedure as training:
        tokenize(question) + [<FACT-q>] → forward → extract at <FACT-q> → project.

    Args:
        questions: Raw question text strings.
        ckpt: Loaded retriever checkpoint.
        max_question_length: Max token length per question.
        batch_size: Forward-pass batch size.
        device: Torch device.

    Returns:
        Float32 numpy array of shape [N, D].
    """
    tokenizer = ckpt.tokenizer
    model = ckpt.model

    # Resolve <FACT-q> token id
    # During training, fact_q_id may be the same as fact_start_id (use_same_fact_q_token mode).
    # We read from get_added_vocab() rather than `additional_special_tokens` because
    # transformers v5 does not preserve the latter for v4-era checkpoints.
    if FACT_Q_TOKEN in tokenizer.get_added_vocab():
        fact_q_id = tokenizer.convert_tokens_to_ids(FACT_Q_TOKEN)
        logger.info(f"Using dedicated <FACT-q> token id: {fact_q_id}")
    else:
        # <FACT-q> not in added vocab → use <FACT> (same-token mode)
        fact_q_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
        logger.info(f"<FACT-q> not in added vocab, using <FACT> token id: {fact_q_id}")

    # Tokenize all questions (no special tokens) and append <FACT-q>
    all_input_ids: list[list[int]] = []
    all_fact_q_positions: list[int] = []

    for q in questions:
        enc = tokenizer(
            q,
            truncation=True,
            max_length=max_question_length - 1,  # reserve space for <FACT-q>
            add_special_tokens=False,
        )
        q_ids = enc["input_ids"] + [fact_q_id]
        all_input_ids.append(q_ids)
        all_fact_q_positions.append(len(q_ids) - 1)

    # Embed in batches
    all_embeddings: list[np.ndarray] = []
    num_batches = math.ceil(len(all_input_ids) / batch_size)

    model.eval()
    with torch.no_grad():
        for batch_idx in tqdm(range(num_batches), desc="Embedding questions", unit="batch"):
            start = batch_idx * batch_size
            end = min(start + batch_size, len(all_input_ids))
            batch_ids = all_input_ids[start:end]
            batch_positions = all_fact_q_positions[start:end]

            # Pad to max length in batch
            max_len = max(len(ids) for ids in batch_ids)
            padded_ids = []
            attn_masks = []
            for ids in batch_ids:
                pad_len = max_len - len(ids)
                padded_ids.append(ids + [tokenizer.pad_token_id] * pad_len)
                attn_masks.append([1] * len(ids) + [0] * pad_len)

            input_ids_t = torch.tensor(padded_ids, dtype=torch.long, device=device)
            attn_mask_t = torch.tensor(attn_masks, dtype=torch.long, device=device)
            positions_t = torch.tensor(batch_positions, dtype=torch.long, device=device)

            embeds = _forward_questions(
                model,
                question_input_ids=input_ids_t,
                question_fact_q_positions=positions_t,
                question_attention_mask=attn_mask_t,
            )

            all_embeddings.append(embeds.float().cpu().numpy())

    result = np.concatenate(all_embeddings, axis=0)
    logger.info(f"Embedded {result.shape[0]} questions, dim={result.shape[1]}")
    return result


# ---------------------------------------------------------------------------
# Recall computation
# ---------------------------------------------------------------------------

def compute_recall(
        retrieved_ids: np.ndarray,
        manifest: IndexManifest,
        ground_truth: list[SampledFact],
        top_k_values: list[int],
        num_workers: int = 8,
        db_path: Optional[Path] = None,
        faiss_id_to_entry_id: Optional[list] = None,
        db_resolution_config: Optional["DbResolutionConfig"] = None,
) -> dict[int, float]:
    """Compute recall@k for each k.

    A hit occurs when the retrieved entry's ``sample_id`` and ``fact_idx``
    match the ground truth.

    When *db_path* and *faiss_id_to_entry_id* are both provided, entries
    are resolved via batched SQLite reads instead of shard file loading.

    Args:
        retrieved_ids: FAISS result indices, shape [N, max_k].
        manifest: Index manifest for resolving FAISS IDs to entries.
        ground_truth: The sampled facts (same order as query vectors).
        top_k_values: List of k values to compute recall for.
        num_workers: Number of workers for parallel entry loading.
        db_path: Optional path to the SQLite entry database.
        faiss_id_to_entry_id: Optional faiss_id→entry_id mapping.
        db_resolution_config: Parallelization settings for SQLite entry
            resolution.  Uses defaults if not provided.

    Returns:
        Dict mapping k → recall@k (float in [0, 1]).
    """
    max_k = max(top_k_values)
    n_queries = len(ground_truth)

    if db_path is not None and faiss_id_to_entry_id is not None:
        return _compute_recall_db(
            retrieved_ids, ground_truth, top_k_values,
            db_path, faiss_id_to_entry_id,
            db_resolution_config=db_resolution_config,
        )

    # ---- Step 1: Gather all unique FAISS IDs and map them to (shard_path, offset) ----
    logger.info("Resolving FAISS IDs to shard entries...")
    id_to_location: dict[int, tuple[str, int]] = {}
    # shard_path -> set of needed offsets
    shard_offsets: dict[str, set[int]] = {}

    for q_idx in range(n_queries):
        for rank in range(min(max_k, retrieved_ids.shape[1])):
            faiss_id = int(retrieved_ids[q_idx, rank])
            if faiss_id < 0 or faiss_id in id_to_location:
                continue
            try:
                manifest_entry, offset = manifest.lookup_shard(faiss_id)
                id_to_location[faiss_id] = (manifest_entry.shard_entries_path, offset)
                shard_offsets.setdefault(manifest_entry.shard_entries_path, set()).add(offset)
            except ValueError:
                pass

    logger.info(
        f"Need to read {sum(len(v) for v in shard_offsets.values())} entries "
        f"from {len(shard_offsets)} shard files"
    )

    # ---- Step 2: Read only the needed lines from each file in parallel ----
    entry_lookup: dict[tuple[str, int], dict] = {}

    worker_args = [
        (path, sorted(offsets))
        for path, offsets in shard_offsets.items()
    ]
    num_workers = min(num_workers, len(worker_args), mp.cpu_count()) if worker_args else 1

    with ProcessPoolExecutor(max_workers=num_workers) as pool:
        futures = {pool.submit(_read_jsonl_lines_at_offsets, args): args for args in worker_args}
        for future in tqdm(
                as_completed(futures), total=len(futures),
                desc="Reading entry lines", unit="file"
        ):
            entry_lookup.update(future.result())

    # ---- Step 3: Compute recall using pre-loaded entries ----
    correct_rank: list[int] = []

    for q_idx in range(n_queries):
        gt = ground_truth[q_idx]
        found_rank = -1

        for rank in range(min(max_k, retrieved_ids.shape[1])):
            faiss_id = int(retrieved_ids[q_idx, rank])
            if faiss_id < 0:
                continue

            location = id_to_location.get(faiss_id)
            if location is None:
                continue

            entry = entry_lookup.get(location)
            if entry is None:
                continue

            entry_meta = entry.get("metadata", {})
            if (
                    str(entry_meta.get("sample_id", "")) == gt.sample_id
                    and entry_meta.get("fact_idx") == gt.fact_idx
            ):
                found_rank = rank
                break

        correct_rank.append(found_rank)

    # Compute recall@k
    recalls: dict[int, float] = {}
    for k in top_k_values:
        hits = sum(1 for r in correct_rank if 0 <= r < k)
        recalls[k] = hits / n_queries if n_queries > 0 else 0.0

    return recalls


def _compute_recall_db(
        retrieved_ids: np.ndarray,
        ground_truth: list[SampledFact],
        top_k_values: list[int],
        db_path: Path,
        faiss_id_to_entry_id: Union[SqliteFaissIdMapping, list[Optional[str]]],
        db_resolution_config: Optional["DbResolutionConfig"] = None,
) -> dict[int, float]:
    """Compute recall using the SQLite entry database.

    Args:
        retrieved_ids: FAISS result indices, shape [N, max_k].
        ground_truth: The sampled facts (same order as query vectors).
        top_k_values: List of k values to compute recall for.
        db_path: Filesystem path to the SQLite entry database.
        faiss_id_to_entry_id: Mapping from FAISS integer ID to entry ID string.
        db_resolution_config: Parallelization settings for SQLite entry
            resolution.  Uses defaults if not provided.

    Returns:
        Dict mapping k -> recall@k (float in [0, 1]).
    """
    from lmlm.index.large_scale_index.search import (
        _fetch_entries_from_db,
        _resolve_entry_ids,
    )

    config = db_resolution_config or DbResolutionConfig()
    max_k = max(top_k_values)
    n_queries = len(ground_truth)

    # Collect all entry IDs we need.  One batched faiss_id->entry_id
    # resolution (SQLite-backed mapping issues chunked IN (...) queries
    # instead of one round-trip per id) reused by both passes below.
    needed_faiss_ids: set[int] = set()
    for q_idx in range(n_queries):
        for rank in range(min(max_k, retrieved_ids.shape[1])):
            needed_faiss_ids.add(int(retrieved_ids[q_idx, rank]))
    fid_to_eid = _resolve_entry_ids(faiss_id_to_entry_id, list(needed_faiss_ids))
    entry_ids_needed: set[str] = set(fid_to_eid.values())

    logger.info(f"Fetching {len(entry_ids_needed):,} unique entries from database...")
    entry_lookup = _fetch_entries_from_db(db_path, entry_ids_needed, config)
    logger.info(f"Fetched {len(entry_lookup):,} entries")

    # Compute recall
    correct_rank: list[int] = []

    for q_idx in range(n_queries):
        gt = ground_truth[q_idx]
        found_rank = -1

        for rank in range(min(max_k, retrieved_ids.shape[1])):
            faiss_id = int(retrieved_ids[q_idx, rank])
            eid = fid_to_eid.get(faiss_id)
            if not eid:
                continue

            entry = entry_lookup.get(eid)
            if entry is None:
                continue

            entry_meta = entry.get("metadata", {})
            if (
                    str(entry_meta.get("sample_id", "")) == gt.sample_id
                    and entry_meta.get("fact_idx") == gt.fact_idx
            ):
                found_rank = rank
                break

        correct_rank.append(found_rank)

    recalls: dict[int, float] = {}
    for k in top_k_values:
        hits = sum(1 for r in correct_rank if 0 <= r < k)
        recalls[k] = hits / n_queries if n_queries > 0 else 0.0

    return recalls


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_recall_vs_latency(
        results: list[dict],
        top_k_values: list[int],
        output_path: Path,
) -> None:
    """Generate recall-vs-throughput and recall-vs-nprobe plots.

    Args:
        results: List of per-nprobe result dicts with keys
            ``nprobe``, ``throughput_qps``, ``recall``.
        top_k_values: Which recall@k curves to plot.
        output_path: Where to save the PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Sort results by nprobe for consistent line drawing
    results = sorted(results, key=lambda r: r["nprobe"])
    throughputs = [r["throughput_qps"] for r in results]
    nprobes = [r["nprobe"] for r in results]

    # Left: recall vs throughput
    ax = axes[0]
    for k in top_k_values:
        recalls = [r["recall"].get(str(k), r["recall"].get(k, 0.0)) for r in results]
        ax.plot(throughputs, recalls, marker="o", label=f"recall@{k}")
    ax.set_xlabel("Throughput (queries/second)")
    ax.set_ylabel("Recall")
    ax.set_title("Recall vs Throughput")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: recall vs nprobe
    ax = axes[1]
    for k in top_k_values:
        recalls = [r["recall"].get(str(k), r["recall"].get(k, 0.0)) for r in results]
        ax.plot(nprobes, recalls, marker="o", label=f"recall@{k}")
    ax.set_xlabel("nprobe")
    ax.set_ylabel("Recall")
    ax.set_title("Recall vs nprobe")
    ax.set_xscale("log", base=2)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved plot to {output_path}")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def evaluate_retrieval(config: EvalRetrievalConfig) -> dict:
    """Run the full retrieval evaluation pipeline.

    Returns a results dict with per-nprobe recall and latency.
    """
    rng = random.Random(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: Discover and sample facts ----
    logger.info(f"Discovering annotation shards under {config.annotations_base_dir}")
    shards = discover_annotation_shards(config.annotations_base_dir)
    logger.info(f"Found {len(shards)} annotation shards")

    sampled_facts = sample_facts(shards, config.num_samples, rng)
    if not sampled_facts:
        raise RuntimeError("No facts sampled — check that annotations have questions")

    # Save sampled facts for reproducibility
    with open(output_dir / "sampled_facts.json", "w") as f:
        json.dump(
            [{"sample_id": sf.sample_id, "fact_idx": sf.fact_idx,
              "question": sf.question, "fact_span": sf.fact_span}
             for sf in sampled_facts],
            f, indent=2,
        )

    # ---- Step 2: Embed questions ----
    logger.info(f"Loading retriever checkpoint from {config.checkpoint_path}")
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[config.torch_dtype]
    ckpt = load_retriever_checkpoint(
        checkpoint_path=config.checkpoint_path,
        torch_dtype=torch_dtype,
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
        device=config.device,
    )

    questions = [sf.question for sf in sampled_facts]
    query_vectors = embed_questions(
        questions=questions,
        ckpt=ckpt,
        max_question_length=config.max_question_length,
        batch_size=config.embed_batch_size,
        device=torch.device(config.device),
    )

    # Save embeddings
    np.save(str(output_dir / "query_vectors.npy"), query_vectors)

    # Free model memory before loading the FAISS index
    del ckpt
    torch.cuda.empty_cache()

    # ---- Step 3: Load index ----
    max_k = max(config.top_k_values)

    logger.info(f"Loading index from {config.index_dir}")
    index_load_cfg = IndexLoadConfig(
        use_gpu=config.use_gpu_search,
        gpu_ids=config.gpu_ids,
        use_float16=config.use_float16,
        num_search_workers=config.num_search_workers,
        db_path=config.db_path,
    )
    index = load_index(config.index_dir, index_load_cfg)
    manifest = index.manifest
    logger.info(f"Index loaded: {index.total_vectors:,} vectors")

    raw_db_path = getattr(index, "_db_path", None)
    faiss_id_to_entry_id = getattr(index, "_faiss_id_to_entry_id", None)
    db_resolution_config = getattr(index, "_db_resolution_config", None)

    # ---- Step 4: Search at each nprobe ----
    all_results: list[dict] = []

    for nprobe in config.nprobe_values:
        logger.info(f"Searching with nprobe={nprobe}...")
        _apply_nprobe(index, nprobe)

        # Timed batch search
        t0 = time.time()
        scores, indices = index.search_vectors(query_vectors, top_k=max_k)
        t1 = time.time()
        batch_latency = t1 - t0
        throughput = len(sampled_facts) / batch_latency if batch_latency > 0 else 0.0

        # Single-query latency measurement (optional)
        single_query_latency_ms = None
        if config.single_query_latency_samples is not None and config.single_query_latency_samples > 0:
            n_samples = min(config.single_query_latency_samples, len(query_vectors))
            sample_indices_list = rng.sample(range(len(query_vectors)), n_samples)
            single_latencies = []
            for idx in sample_indices_list:
                single_vec = query_vectors[idx: idx + 1]
                t_start = time.time()
                index.search_vectors(single_vec, top_k=max_k)
                t_end = time.time()
                single_latencies.append((t_end - t_start) * 1000)
            single_query_latency_ms = sum(single_latencies) / len(single_latencies)

        # Compute recall (same for both paths — indices are global, manifest is merged)
        recalls = compute_recall(
            indices, manifest, sampled_facts, config.top_k_values,
            db_path=raw_db_path, faiss_id_to_entry_id=faiss_id_to_entry_id,
            db_resolution_config=db_resolution_config,
        )

        result_entry = {
            "nprobe": nprobe,
            "batch_latency_seconds": round(batch_latency, 4),
            "throughput_qps": round(throughput, 2),
            "single_query_latency_ms": round(single_query_latency_ms, 4) if single_query_latency_ms else None,
            "num_queries": len(sampled_facts),
            "recall": {str(k): round(v, 6) for k, v in recalls.items()},
        }
        all_results.append(result_entry)

        recall_str = ", ".join(f"R@{k}={v:.4f}" for k, v in recalls.items())
        single_lat_str = f", single={single_query_latency_ms:.2f}ms" if single_query_latency_ms else ""
        logger.info(
            f"  nprobe={nprobe}: batch={batch_latency:.3f}s, "
            f"throughput={throughput:.1f} qps{single_lat_str}, {recall_str}"
        )

    # ---- Step 5: Save results and plot ----
    full_results = {
        "config": {
            "annotations_base_dir": str(config.annotations_base_dir),
            "index_dir": str(config.index_dir),
            "checkpoint_path": config.checkpoint_path,
            "num_samples": config.num_samples,
            "num_actual_samples": len(sampled_facts),
            "top_k_values": config.top_k_values,
            "nprobe_values": config.nprobe_values,
            "seed": config.seed,
        },
        "results": all_results,
    }

    results_path = output_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(full_results, f, indent=2)
    logger.info(f"Saved results to {results_path}")

    plot_recall_vs_latency(all_results, config.top_k_values, output_dir / "recall_vs_latency.png")

    return full_results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: EvalRetrievalConfig):
    logger.info("=" * 60)
    logger.info("RETRIEVAL EVALUATION")
    logger.info("=" * 60)
    logger.info(f"Annotations: {config.annotations_base_dir}")
    logger.info(f"Index: {config.index_dir}")
    logger.info(f"Checkpoint: {config.checkpoint_path}")
    logger.info(f"Samples: {config.num_samples}")
    logger.info(f"top_k values: {config.top_k_values}")
    logger.info(f"nprobe values: {config.nprobe_values}")
    logger.info(f"Search workers: {config.num_search_workers}")
    logger.info(f"Output: {config.output_dir}")

    evaluate_retrieval(config)

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
