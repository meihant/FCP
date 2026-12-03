"""Evaluate retrieval precision of the FAISS index against ground-truth DB triplets.

Samples N triplets from the dwiki database, forms queries as
"{entity} {relationship}" (the same format used by the LMLM baseline retrieval),
searches the FAISS index with jina-embeddings-v5-text-nano, and reports
Hit@k (k=1..top_k) and MRR.

Match criterion: the retrieved fact_span matches the expected value if either
string is a case-insensitive substring of the other.

Usage:
    python -m lmlm.eval.eval_retrieval_precision \\
        --config_path src/lmlm/eval/configs/eval/retrieval_precision.yaml
"""

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyrallis
from loguru import logger
from tqdm import tqdm

from common import register_pyrallis_encoders
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.loader import load_index
from lmlm.sentence_transformer_utils import load_sentence_transformer

register_pyrallis_encoders()


@dataclass
class EvalRetrievalPrecisionConfig:
    db_path: Path
    index_path: Path
    output_path: Optional[Path]

    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)

    encoder_model: str = "jinaai/jina-embeddings-v5-text-nano"
    encoder_dim: int = 512
    encoder_device: str = "cpu"
    encoder_dtype: str = "float32"

    n_samples: int = 5000
    top_k: int = 5
    batch_size: int = 64
    seed: int = 42


def _form_query(entity: str, relationship: str) -> str:
    return f"{entity.lower().replace('_', ' ').strip()} {relationship.lower().replace('_', ' ').strip()}"


def _is_match(expected: str, retrieved: str) -> bool:
    e = expected.lower().strip()
    r = retrieved.lower().strip()
    return e == r or e in r or r in e


def _stream_sample_triplets(db_path: Path, n: int, seed: int) -> list[list[str]]:
    """Reservoir-sample N triplets from the DB using streaming, avoiding full load.

    The DB format has each triplet as exactly 5 consecutive lines:
        [
            "entity",
            "relationship",
            "value"
        ],
    """
    rng = random.Random(seed)
    reservoir: list[list[str]] = []
    count = 0

    with open(db_path, buffering=8 * 1024 * 1024) as f:
        # Seek to the "triplets": [ key (not data values containing the word "triplets")
        while True:
            line = f.readline()
            if not line:
                return reservoir
            if line.strip().startswith('"triplets"') and '[' in line:
                break

        # Read triplets 5 lines at a time
        while True:
            open_b = f.readline().strip()
            if not open_b.startswith('['):
                break
            try:
                entity = json.loads(f.readline().strip().rstrip(','))
                rel = json.loads(f.readline().strip().rstrip(','))
                val = json.loads(f.readline().strip().rstrip(','))
            except (json.JSONDecodeError, ValueError):
                break
            f.readline()  # closing ], or ]

            count += 1
            if len(reservoir) < n:
                reservoir.append([entity, rel, val])
            else:
                idx = rng.randint(0, count - 1)
                if idx < n:
                    reservoir[idx] = [entity, rel, val]

    return reservoir


@pyrallis.wrap()
def main(config: EvalRetrievalPrecisionConfig) -> None:
    logger.info(f"Stream-sampling {config.n_samples:,} triplets from {config.db_path}")
    sample = _stream_sample_triplets(config.db_path, config.n_samples, config.seed)
    logger.info(f"Sampled {len(sample):,} triplets")

    encoder = load_sentence_transformer(
        model_name=config.encoder_model,
        device=config.encoder_device,
        model_kwargs={"dtype": config.encoder_dtype},
        truncate_dim=config.encoder_dim,
    )
    logger.info("Encoder loaded")

    index = load_index(config.index_path, config.index)
    logger.info(f"Index loaded: {index.total_vectors:,} vectors")

    reciprocal_ranks: list[float] = []
    hits: dict[int, int] = {k: 0 for k in range(1, config.top_k + 1)}
    n_empty = 0

    for batch_start in tqdm(range(0, len(sample), config.batch_size), desc="Evaluating"):
        batch = sample[batch_start: batch_start + config.batch_size]
        queries = [_form_query(e, r) for e, r, _ in batch]
        expected_values = [v for _, _, v in batch]

        vecs = encoder.encode(
            queries,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=len(queries),
            show_progress_bar=False,
        ).astype(np.float32)

        results = index.search(vecs, top_k=config.top_k)

        for expected, result_list in zip(expected_values, results):
            if not result_list:
                n_empty += 1
                reciprocal_ranks.append(0.0)
                continue

            rank = None
            for j, result in enumerate(result_list, start=1):
                if _is_match(expected, result.text_value):
                    rank = j
                    break

            if rank is not None:
                reciprocal_ranks.append(1.0 / rank)
                for k in range(rank, config.top_k + 1):
                    hits[k] += 1
            else:
                reciprocal_ranks.append(0.0)

    n = len(sample)
    mrr = sum(reciprocal_ranks) / n

    logger.info(f"Results over {n:,} sampled triplets ({n_empty} returned no results):")
    for k in range(1, config.top_k + 1):
        logger.info(f"  Hit@{k}: {hits[k] / n:.4f}  ({hits[k]:,}/{n:,})")
    logger.info(f"  MRR:    {mrr:.4f}")

    if config.output_path:
        results_dict = {
            "n_samples": n,
            "n_empty": n_empty,
            "mrr": mrr,
            **{f"hit_at_{k}": hits[k] / n for k in range(1, config.top_k + 1)},
        }
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config.output_path, "w") as f:
            json.dump(results_dict, f, indent=2)
        logger.info(f"Results saved to {config.output_path}")


if __name__ == "__main__":
    main()
