"""BM25 top-k passage retrieval over wiki18, cached for template reuse.

Reads a JSONL prompts file (one ``{"prompt": "...", ...}`` per line), retrieves
the top-k passages for each prompt from a prebuilt bm25s index, and writes a
JSONL where each record gets an extra ``passages`` field (a list of up to
``top_k`` passage strings). All other input fields are preserved.

This is a heavyweight cache step: it loads the BM25 index (mmap'd) and the
corpus. ``prepare_rag_prompts.py`` consumes its output to build the final RAG
prompt with whatever template, so swapping templates does not require redoing
retrieval.

Usage:
    uv run python -m lmlm.eval.retrieve_rag_passages \
        --input_path popqa_prompts_n1399_rewritten.jsonl \
        --output_path popqa_prompts_n1399_rewritten_rag4_passages.jsonl \
        --bm25_index_path /path/to/wiki18/bm25 \
        --corpus_path /path/to/wiki18/bm25/corpus.jsonl \
        --top_k 4
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pyrallis
from loguru import logger
from tqdm import tqdm


@dataclass
class RetrieveRagPassagesConfig:
    input_path: Path
    output_path: Path
    bm25_index_path: Path
    corpus_path: Path
    top_k: int
    # Field in input JSONL whose value is used as the BM25 query.
    query_field: str = "prompt"
    # Batch size for BM25 retrieval.
    batch_size: int = 64
    # Scoring backend. "numba" is ~50-100x faster than "numpy" on large corpora
    # (JIT-compiled scorer); requires the `numba` package.
    backend: str = "numba"
    # Threads for the numba scorer (set explicitly; do not auto-detect under slurm).
    n_threads: int = 8


@pyrallis.wrap()
def main(config: RetrieveRagPassagesConfig) -> None:
    import bm25s
    from bm25s.utils.corpus import JsonlCorpus

    logger.info(f"Loading prompts from {config.input_path}")
    rows: list[dict] = []
    queries: list[str] = []
    with config.input_path.open("r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append(rec)
            queries.append(rec[config.query_field])
    logger.info(f"Loaded {len(rows)} prompts")

    logger.info(f"Loading BM25 index from {config.bm25_index_path}")
    retriever = bm25s.BM25.load(
        str(config.bm25_index_path), mmap=True, load_corpus=False
    )
    if config.backend == "numba":
        import bm25s.numba  # noqa: F401  -- registers the numba scorer
        retriever.backend = "numba"
        logger.info(f"Using numba scorer (n_threads={config.n_threads})")
    corpus = JsonlCorpus(str(config.corpus_path))
    logger.info(f"Corpus size: {len(corpus)}")

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as out_f:
        for batch_start in tqdm(
            range(0, len(rows), config.batch_size), desc="BM25 retrieve"
        ):
            batch_rows = rows[batch_start : batch_start + config.batch_size]
            batch_queries = queries[batch_start : batch_start + config.batch_size]

            tokenized = bm25s.tokenize(
                batch_queries, stopwords="en", show_progress=False
            )
            doc_ids, _ = retriever.retrieve(
                tokenized, k=config.top_k, show_progress=False,
                n_threads=config.n_threads,
            )

            for rec, row_doc_ids in zip(batch_rows, doc_ids):
                passages = [corpus[int(di)]["contents"] for di in row_doc_ids]
                rec_out = dict(rec)
                rec_out["passages"] = passages
                out_f.write(json.dumps(rec_out) + "\n")

    logger.info(f"Wrote {len(rows)} retrievals to {config.output_path}")


if __name__ == "__main__":
    main()
