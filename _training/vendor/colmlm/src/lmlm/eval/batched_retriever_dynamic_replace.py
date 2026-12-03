"""Efficient batched dynamic replacement for LMLM-retriever models.

Processes all samples with truly batched GPU forward passes and batched FAISS
retrieval. For each fact step k across all samples:

1. Collect all samples that have a k-th <FACT> position.
2. Build each sample's full token sequence from the start through <FACT>_k,
   incorporating all previously retrieved answers for facts 0..k-1.
3. Run a single batched forward pass (left-padded) over all sequences.
4. Extract the hidden state at the last token (<FACT>_k) for each sample.
5. Run a single batched FAISS search over all query vectors.
6. Record retrieved answers and advance to the next fact step.

No KV cache is used. True batching across samples dramatically improves GPU
utilization at the cost of O(K x L) compute instead of O(L) per sample,
which is more than offset by the batch-size parallelism for typical K.

Usage:
    uv run python -m lmlm.eval.batched_retriever_dynamic_replace --config_path path/to/config.yaml
"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyrallis
import torch
from loguru import logger
from tqdm import tqdm
from transformers import (
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from annotation.annotate.sharded_cache import ShardedAnnotationsOutput
from annotation.common import extract_annotations
from annotation.training.dataset_utils import load_generative_dataset
from common import register_pyrallis_encoders
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.loader import load_index
from lmlm.index.searchable import SearchableIndex
from lmlm.colmlm.checkpoint import (
    RetrieverCheckpoint,
    RetrieverTokenIds,
    load_retriever_checkpoint,
)
from lmlm.colmlm.tokenizer_utils import parse_annotated_text

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class BatchedRetrieverDynamicReplaceConfig:
    model_path: str
    dataset_path: Path
    index_path: Path
    output_path: Path

    annotated_text_column: str = "annotated_text"
    text_column: str = "text"
    max_seq_length: int = 2048
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    device: str = "cuda"

    # Retrieval config
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None
    drop_below_threshold_facts: bool = False

    # Index loading
    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)

    # How many samples to forward in one GPU call
    batch_size: int = 32


def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_str]


# ---------------------------------------------------------------------------
# Segment parsing (token-level, for retriever)
# ---------------------------------------------------------------------------

def _parse_retriever_token_segments(
        input_ids: list[int],
        fact_start_id: int,
        fact_end_id: int,
) -> list[dict]:
    """Parse tokenized LMLM-retriever sequence into segments (v2 layout).

    v2 retriever format: ``<FACT>answer</FACT>span``  (span sits OUTSIDE
    the block, ending at the next ``<FACT>`` or end-of-sequence).
    """
    segments: list[dict] = []
    current_context: list[int] = []
    i = 0

    while i < len(input_ids):
        tid = input_ids[i]

        if tid == fact_start_id:
            if current_context:
                segments.append({"type": "context", "tokens": current_context})
                current_context = []

            # Skip answer tokens between <FACT> and </FACT>.
            j = i + 1
            while j < len(input_ids) and input_ids[j] != fact_end_id:
                j += 1
            if j < len(input_ids):
                j += 1  # skip </FACT>

            # Collect span tokens until the NEXT <FACT> or end-of-sequence.
            span_start = j
            while j < len(input_ids) and input_ids[j] != fact_start_id:
                j += 1
            fact_span_tokens = input_ids[span_start:j]

            segments.append({
                "type": "fact_block",
                "fact_span_tokens": fact_span_tokens,
            })
            i = j
        else:
            current_context.append(tid)
            i += 1

    if current_context:
        segments.append({"type": "context", "tokens": current_context})

    return segments


# ---------------------------------------------------------------------------
# Per-sample state
# ---------------------------------------------------------------------------

@dataclass
class _SampleState:
    """State for a single sample in the fact-step batched processing loop."""
    sample_id: str
    context_chunks: list[list[int]]  # context tokens before each fact
    fact_span_chunks: list[list[int]]  # span tokens inside each fact block
    n_facts: int
    annotations: list
    stripped_text: str
    retrieved_answers: list[str] = field(default_factory=list)
    retrieved_answer_tokens: list[list[int]] = field(default_factory=list)
    drop_facts: list[bool] = field(default_factory=list)
    failed: bool = False


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def _reconstruct_annotated_text(
        stripped_text: str,
        original_annotations: list,
        result_annotations: list[dict],
) -> str:
    """Reconstruct annotated text with dynamically retrieved answers."""
    result = ""
    last_end = 0

    for orig_ann, res_ann in zip(original_annotations, result_annotations):
        result += stripped_text[last_end:orig_ann.span_start]

        if res_ann.get("drop_fact", False):
            # Below-threshold fact: emit as plain text without any annotation tags
            result += res_ann["fact_span"]
        else:
            attrs = ""
            if res_ann["question"] is not None:
                escaped_q = res_ann["question"].replace('"', '\\"')
                attrs += f' q="{escaped_q}"'
            if res_ann["answer"] is not None:
                escaped_a = res_ann["answer"].replace('"', '\\"')
                attrs += f' a="{escaped_a}"'

            result += f'<FACT{attrs}>{res_ann["fact_span"]}</FACT>'
        last_end = orig_ann.span_end

    result += stripped_text[last_end:]
    return result


# ---------------------------------------------------------------------------
# Sample parsing
# ---------------------------------------------------------------------------

def _parse_sample(
        sample_data: dict,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        token_ids: RetrieverTokenIds,
        config: BatchedRetrieverDynamicReplaceConfig,
) -> Optional[_SampleState]:
    """Parse a sample dict into a _SampleState with pre-split token chunks."""
    annotated_text = sample_data["annotated_text"]
    try:
        annotations, stripped_text = extract_annotations(annotated_text)

        parsed = parse_annotated_text(annotated_text)
        text = parsed.clean_text_with_fact_tokens

        encoding = tokenizer(
            text, truncation=True, max_length=config.max_seq_length, add_special_tokens=True,
        )
        input_ids = encoding["input_ids"]

        segments = _parse_retriever_token_segments(
            input_ids, token_ids.fact_start, token_ids.fact_end,
        )
    except Exception as e:
        logger.warning(f"Failed to parse sample {sample_data['sample_id']}: {e}")
        return None

    context_chunks: list[list[int]] = []
    fact_span_chunks: list[list[int]] = []
    pending_context: list[int] = []
    for seg in segments:
        if seg["type"] == "context":
            pending_context = seg["tokens"]
        elif seg["type"] == "fact_block":
            context_chunks.append(pending_context)
            fact_span_chunks.append(seg.get("fact_span_tokens", []))
            pending_context = []

    n_facts = min(len(context_chunks), len(annotations))
    return _SampleState(
        sample_id=sample_data["sample_id"],
        context_chunks=context_chunks[:n_facts],
        fact_span_chunks=fact_span_chunks[:n_facts],
        n_facts=n_facts,
        annotations=annotations[:n_facts],
        stripped_text=stripped_text,
    )


# ---------------------------------------------------------------------------
# Batched GPU forward pass + retrieval
# ---------------------------------------------------------------------------

def _build_sequence_to_fact_k(
        state: _SampleState,
        k: int,
        token_ids: RetrieverTokenIds,
) -> list[int]:
    """Build the full token sequence from start through the k-th <FACT> start token.

    Includes context and resolved answers for facts 0..k-1, then the context
    before fact k, ending with the <FACT> start token itself.
    Uses pre-cached tokenized answers to avoid redundant tokenizer.encode calls.
    """
    seq: list[int] = []
    for i in range(k):
        seq.extend(state.context_chunks[i])
        if i < len(state.drop_facts) and state.drop_facts[i]:
            # Dropped fact: emit only the fact span as plain context text
            seq.extend(state.fact_span_chunks[i])
        else:
            # v2 resolved-fact block: <FACT> answer_tokens </FACT> span
            seq.append(token_ids.fact_start)
            seq.extend(state.retrieved_answer_tokens[i])
            seq.append(token_ids.fact_end)
            seq.extend(state.fact_span_chunks[i])
    seq.extend(state.context_chunks[k])
    seq.append(token_ids.fact_start)
    return seq


def _process_fact_step_batched(
        model: torch.nn.Module,
        states: list[_SampleState],
        k: int,
        token_ids: RetrieverTokenIds,
        device: torch.device,
        max_seq_length: int,
) -> np.ndarray:
    """Batched forward pass: extract query vectors at fact k for all states.

    Builds full sequences (left-padded to the same length), runs one batched
    forward pass without KV cache, and extracts the hidden state at the last
    token position (<FACT>_k) for each sample.

    Returns query vectors as a numpy array of shape [n, dim].
    """
    sequences = []
    for state in states:
        seq = _build_sequence_to_fact_k(state, k, token_ids)
        if len(seq) > max_seq_length:
            seq = seq[-max_seq_length:]  # truncate from the left
        sequences.append(seq)

    # Left-pad all sequences to the same length
    max_len = max(len(s) for s in sequences)
    n = len(sequences)
    batch_input_ids = torch.zeros(n, max_len, dtype=torch.long, device=device)
    attention_mask = torch.zeros(n, max_len, dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        start = max_len - len(seq)
        batch_input_ids[i, start:] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, start:] = 1

    with torch.no_grad():
        outputs = model(
            input_ids=batch_input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

    # The last token of each (left-padded) sequence is always <FACT>_k
    last_hidden = outputs.hidden_states[-1][:, -1, :]  # [n, hidden_dim]

    return last_hidden.float().cpu().numpy()


def _store_retrieval_results(
        batch: list[_SampleState],
        batch_results: list[list],
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        drop_below_threshold: bool = False,
) -> None:
    """Store retrieval results and cache tokenized answers for each sample."""
    for state, results in zip(batch, batch_results):
        answer = results[0].text_value if results else ""
        state.retrieved_answers.append(answer)
        state.retrieved_answer_tokens.append(
            tokenizer.encode(answer, add_special_tokens=False) if answer else []
        )
        state.drop_facts.append(not results and drop_below_threshold)


def _collect_retrieval_results(
        future: Future,
        batch: list[_SampleState],
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        drop_below_threshold: bool = False,
) -> None:
    """Block until a background retrieval future completes and store the answers."""
    try:
        batch_results = future.result()
    except Exception as e:
        logger.warning(f"Batched FAISS search failed: {e}")
        for state in batch:
            state.retrieved_answers.append("")
            state.retrieved_answer_tokens.append([])
            state.drop_facts.append(False)
        return

    _store_retrieval_results(batch, batch_results, tokenizer, drop_below_threshold)


def process_all_samples_batched(
        checkpoint: RetrieverCheckpoint,
        all_sample_data: list[dict],
        index: SearchableIndex,
        config: BatchedRetrieverDynamicReplaceConfig,
        device: torch.device,
) -> list[Optional[str]]:
    """Process all samples with truly batched GPU forward passes and FAISS queries.

    For each fact step k, collects all samples with a k-th fact, then iterates
    over sub-batches. A background thread runs the FAISS search for sub-batch i
    concurrently with the GPU forward pass for sub-batch i+1, so the GPU and
    index are kept busy in parallel.

    Returns list of reconstructed annotated texts (None if failed).
    """
    model = checkpoint.model
    tokenizer = checkpoint.tokenizer
    token_ids = checkpoint.token_ids

    states: list[Optional[_SampleState]] = []
    for sample_data in tqdm(all_sample_data, desc="Parsing samples"):
        states.append(_parse_sample(sample_data, tokenizer, token_ids, config))

    valid_states = [s for s in states if s is not None]
    if not valid_states:
        return [None] * len(states)

    max_facts = max(s.n_facts for s in valid_states)
    logger.info(f"Parsed {len(valid_states)}/{len(states)} samples. Max facts per sample: {max_facts}")

    # When the FAISS index is on GPU, skip async retrieval: both FAISS and the
    # model would compete for the same device, and StandardGpuResources is not
    # thread-safe.  Run FAISS search synchronously instead.
    use_async_retrieval = not config.index.use_gpu

    logger.info(f"Running inference on device: {device}")

    with ThreadPoolExecutor(max_workers=1) as retrieval_executor:
        for k in tqdm(range(max_facts), desc="Processing fact steps"):
            active = [s for s in valid_states if not s.failed and k < s.n_facts]
            if not active:
                continue

            if use_async_retrieval:
                # CPU index: overlap FAISS search with next sub-batch's forward pass
                pending_future: Optional[Future] = None
                pending_batch: Optional[list[_SampleState]] = None

                for batch_start in range(0, len(active), config.batch_size):
                    batch = active[batch_start:batch_start + config.batch_size]

                    try:
                        query_matrix = _process_fact_step_batched(
                            model, batch, k, token_ids, device, config.max_seq_length,
                        )
                    except Exception as e:
                        logger.warning(f"Batched forward pass failed at fact step k={k}: {e}")
                        for state in batch:
                            state.failed = True
                        continue

                    if pending_future is not None:
                        _collect_retrieval_results(pending_future, pending_batch, tokenizer,
                                                   config.drop_below_threshold_facts)

                    pending_future = retrieval_executor.submit(
                        index.search,
                        query_matrix,
                        top_k=config.retrieval_top_k,
                        similarity_threshold=config.similarity_threshold,
                    )
                    pending_batch = batch

                if pending_future is not None:
                    _collect_retrieval_results(pending_future, pending_batch, tokenizer,
                                               config.drop_below_threshold_facts)

            else:
                # GPU index: run all forward passes back-to-back, then one
                # batched FAISS search to keep the GPU saturated with compute.
                all_query_matrices: list[np.ndarray] = []
                all_batches: list[list[_SampleState]] = []

                for batch_start in range(0, len(active), config.batch_size):
                    batch = active[batch_start:batch_start + config.batch_size]

                    try:
                        query_matrix = _process_fact_step_batched(
                            model, batch, k, token_ids, device, config.max_seq_length,
                        )
                    except Exception as e:
                        logger.warning(f"Batched forward pass failed at fact step k={k}: {e}")
                        for state in batch:
                            state.failed = True
                        continue

                    all_query_matrices.append(query_matrix)
                    all_batches.append(batch)

                if all_query_matrices:
                    combined_queries = np.concatenate(all_query_matrices, axis=0)
                    try:
                        all_results = index.search(
                            combined_queries,
                            top_k=config.retrieval_top_k,
                            similarity_threshold=config.similarity_threshold,
                        )
                        offset = 0
                        for query_matrix, batch in zip(all_query_matrices, all_batches):
                            n = query_matrix.shape[0]
                            _store_retrieval_results(
                                batch, all_results[offset:offset + n], tokenizer, config.drop_below_threshold_facts,
                            )
                            offset += n
                    except Exception as e:
                        logger.warning(f"Batched FAISS search failed: {e}")
                        for batch in all_batches:
                            for state in batch:
                                state.retrieved_answers.append("")
                                state.retrieved_answer_tokens.append([])
                                state.drop_facts.append(False)

    # Reconstruct outputs
    output_texts: list[Optional[str]] = []
    for state in states:
        if state is None or state.failed:
            output_texts.append(None)
            continue
        try:
            result_annotations = [
                {
                    "question": state.annotations[i].annotation_question if i < len(state.annotations) else None,
                    "answer": state.retrieved_answers[i] if i < len(state.retrieved_answers) else "",
                    "fact_span": state.annotations[i].annotated_text if i < len(state.annotations) else "",
                    "drop_fact": state.drop_facts[i] if i < len(state.drop_facts) else False,
                }
                for i in range(state.n_facts)
            ]
            output_texts.append(
                _reconstruct_annotated_text(state.stripped_text, state.annotations, result_annotations)
            )
        except Exception as e:
            logger.warning(f"Failed to reconstruct sample {state.sample_id}: {e}")
            output_texts.append(None)

    return output_texts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: BatchedRetrieverDynamicReplaceConfig) -> None:
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Dataset path: {config.dataset_path}")
    logger.info(f"Index path: {config.index_path}")

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    torch_dtype = _get_torch_dtype(config.torch_dtype)

    checkpoint = load_retriever_checkpoint(
        checkpoint_path=config.model_path,
        torch_dtype=torch_dtype,
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
        device=device,
    )
    logger.info(f"Retriever model loaded. Parameters: {checkpoint.model.num_parameters():,}")

    logger.info(f"Loading index from {config.index_path}")
    index = load_index(config.index_path, config.index)
    logger.info(f"Index loaded: {index.total_vectors:,} vectors")

    logger.info(f"Loading dataset from {config.dataset_path}")
    df = load_generative_dataset(config.dataset_path)
    logger.info(f"Loaded {len(df)} samples")

    all_samples: list[dict] = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        annotated_text = row[config.annotated_text_column]
        original_text = row.get(config.text_column, "")
        sample_id = str(row.get("id", idx))
        if not annotated_text:
            continue
        all_samples.append({
            "sample_id": sample_id,
            "annotated_text": annotated_text,
            "original_text": original_text,
        })
    logger.info(f"Prepared {len(all_samples)} samples")

    output = ShardedAnnotationsOutput(output_dir=config.output_path)
    output.save_llm_details({
        "mode": "retriever_batched",
        "model_path": config.model_path,
        "index_path": str(config.index_path),
    })

    result_texts = process_all_samples_batched(
        checkpoint=checkpoint,
        all_sample_data=all_samples,
        index=index,
        config=config,
        device=device,
    )

    new_annotations: dict[str, dict] = {}
    num_processed = 0
    num_failed = 0
    for sample_data, new_text in zip(all_samples, result_texts):
        sample_id = sample_data["sample_id"]
        original_text = sample_data["original_text"]
        if new_text is not None:
            new_annotations[sample_id] = {
                "text": original_text,
                "annotated_text": new_text,
            }
            num_processed += 1
        else:
            num_failed += 1

        if len(new_annotations) >= 100:
            output.save_annotations(new_annotations)
            new_annotations = {}

    if new_annotations:
        output.save_annotations(new_annotations)

    logger.info(f"Processing complete: {num_processed} succeeded, {num_failed} failed")
    logger.info(f"Output saved to {config.output_path}")


if __name__ == "__main__":
    main()
