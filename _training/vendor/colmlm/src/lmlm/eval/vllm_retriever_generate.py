"""vLLM-based batched text generation with retrieval for LMLM-retriever models.

Uses vLLM for efficient batched text generation, stopping at <FACT> tokens.
When <FACT> is generated, a HuggingFace model performs a forward pass over the
current sequence to extract the hidden state at the <FACT> position, which is
used as the retrieval query vector. Retrieval runs concurrently in background
threads while other prompts continue generating on the GPU.

Architecture:
- vLLM handles all text generation (efficient batched inference with KV caching).
- A separate HF model (can be on the same or a different GPU) runs single forward
  passes to extract hidden states at <FACT> positions.
- A ThreadPoolExecutor runs retrieval queries concurrently with GPU work.

GPU memory allocation:
- When both models share a GPU, set vllm_gpu_memory_utilization < 1.0 (e.g. 0.5)
  to leave room for the HF model.
- When two GPUs are available, set vllm_device="cuda:0" and hf_device="cuda:1".

Usage:
    uv run python -m lmlm.eval.vllm_retriever_generate --config_path path/to/config.yaml
"""

import json
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyrallis
import torch
from loguru import logger
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from lmlm.modeling_format import (
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    QUESTION_END_TOKEN,
)
from common import register_pyrallis_encoders
from lmlm.eval._utils import count_content_tokens, decode_continuation, load_prompts
from lmlm.eval.fact_aware_logits import (
    FactAwareRepetitionLogitsProcessor,
    fact_penalty_sampling_kwargs,
)
from lmlm.index.core import SearchResult
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.loader import load_index
from lmlm.index.searchable import SearchableIndex
from lmlm.colmlm.checkpoint import (
    RetrieverCheckpoint,
    load_retriever_checkpoint,
)

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# Configuration & result
# ---------------------------------------------------------------------------

@dataclass
class VLLMRetrieverGenerateConfig:
    model_path: str
    index_path: Path
    prompts_path: Path
    output_path: Optional[Path]

    # vLLM engine
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.5
    max_model_len: Optional[int] = None
    seed: int = 42
    trust_remote_code: bool = False

    # HF model for hidden state extraction
    hf_device: str = "cuda:0"
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "flash_attention_2"

    # Generation
    max_new_tokens: int = 512
    temperature: float = 1.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    # Retrieval
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None
    max_retrievals: Optional[int] = None

    # Index loading
    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)

    # Loop safety
    max_turns: int = 32
    batch_size: int = 64

    # Concurrent retrieval
    retrieval_workers: int = 4

    # Ablation: generate without any retrieval (forbids all annotation tokens)
    no_retrieval: bool = False

    # Variant: force a retrieval at the very start of every prompt
    enforce_lookup: bool = False

    # Variant: apply the repetition penalty in a fact-aware way — tokens inside
    # <FACT>...</FACT> spans and LMLM structural tokens are exempt, so retrieved
    # facts can be copied verbatim. No effect when repetition_penalty == 1.0.
    fact_aware_repetition_penalty: bool = True

    # enforce_eager: disable vLLM CUDA graphs / torch.compile. Eager brings the raw
    # forward numerically closer to HF (bf16); the compiled path produces
    # near-identical output and is faster. Default off; set True only to minimize
    # HF-vs-vLLM numerical divergence.
    enforce_eager: bool = False


@dataclass
class VLLMRetrieverGenerationResult:
    """Output of a single generation call."""
    prompt: str
    text: str
    num_retrievals: int = 0
    retrieved_entries: list[SearchResult] = field(default_factory=list)
    failed_retrievals: int = 0
    # Inference-efficiency metrics. With batch_size=1 these are per-prompt,
    # end-to-end (vLLM gen + HF forward + retrieval + injection); with
    # batch_size>1 gen_time_s is the wall time of the whole batch.
    total_tokens: int = 0
    valid_tokens: int = 0
    gen_time_s: float = 0.0
    # Per-phase latency decomposition (batch-level wall; per-record at
    # batch_size=1). NOTE: t_encode_s here is the vLLM full-sequence shadow
    # HF forward used to extract the <FACT> hidden state — an implementation
    # artifact of the vLLM path (native Co-LMLM gets the hidden state for free
    # from the decode step). Use the HF-native pipeline's t_encode_s as the
    # architecturally faithful number. gen_decoded_tokens is the model-decoded
    # token count (incl rolled-back) — denominator for a per-token rate.
    t_generate_s: float = 0.0
    t_encode_s: float = 0.0
    t_search_s: float = 0.0
    gen_decoded_tokens: int = 0


def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_str]


# ---------------------------------------------------------------------------
# HF forward pass for hidden state extraction
# ---------------------------------------------------------------------------

def _extract_fact_hidden_state(
        text: str,
        checkpoint: RetrieverCheckpoint,
        device: torch.device,
) -> Optional[np.ndarray]:
    """Tokenize the full text, forward through HF model, extract hidden state at last <FACT>.

    Returns the query vector as a numpy array, or None if <FACT> not found.
    """
    model = checkpoint.model
    tokenizer = checkpoint.tokenizer
    token_ids_obj = checkpoint.token_ids

    encoding = tokenizer(text, return_tensors="pt", add_special_tokens=True)
    input_ids = encoding["input_ids"].to(device)

    # Find the last <FACT> position
    fact_start_id = token_ids_obj.fact_start
    positions = (input_ids[0] == fact_start_id).nonzero(as_tuple=True)[0]
    if len(positions) == 0:
        return None
    fact_pos = positions[-1].item()

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            output_hidden_states=True,
            use_cache=False,
        )

    hidden_state = outputs.hidden_states[-1][0, fact_pos, :]  # [D]

    return hidden_state.float().cpu().numpy()


# ---------------------------------------------------------------------------
# No-retrieval batch generation (ablation)
# ---------------------------------------------------------------------------

def generate_no_retrieval_batch(
        llm: LLM,
        prompts: list[str],
        config: VLLMRetrieverGenerateConfig,
) -> list[VLLMRetrieverGenerationResult]:
    """Generate text without retrieval by forbidding all annotation tokens."""
    tokenizer = llm.get_tokenizer()

    # Skip tokens that don't map to a real id — unknown tokens come back as
    # either None or as the tokenizer's UNK id, and banning UNK would forbid
    # every out-of-vocab token during generation.
    unk_id = getattr(tokenizer, "unk_token_id", None)
    annotation_tokens = (
        FACT_START_TOKEN, FACT_END_TOKEN, QUESTION_END_TOKEN,
    )
    logit_bias: dict[int, float] = {}
    for tok in annotation_tokens:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is None or tid == unk_id:
            continue
        logit_bias[tid] = -100.0

    params = SamplingParams(
        n=1,
        temperature=config.temperature if config.temperature > 0 else 0.0,
        top_p=config.top_p,
        repetition_penalty=config.repetition_penalty,
        max_tokens=config.max_new_tokens,
        logit_bias=logit_bias,
    )

    batch_start_time = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=params)
    batch_elapsed = time.perf_counter() - batch_start_time

    return [
        VLLMRetrieverGenerationResult(
            prompt=prompts[i],
            text=prompts[i] + decode_continuation(
                tokenizer, list(output.outputs[0].token_ids),
            ),
            total_tokens=len(output.outputs[0].token_ids),
            valid_tokens=len(output.outputs[0].token_ids),
            gen_time_s=batch_elapsed,
        )
        for i, output in enumerate(outputs)
    ]


# ---------------------------------------------------------------------------
# Batched generation with retrieval
# ---------------------------------------------------------------------------

def generate_batch(
        llm: LLM,
        checkpoint: RetrieverCheckpoint,
        prompts: list[str],
        index: SearchableIndex,
        config: VLLMRetrieverGenerateConfig,
        executor: ThreadPoolExecutor,
) -> list[VLLMRetrieverGenerationResult]:
    """Run batched vLLM generation with retriever-based retrieval.

    The generation loop:
    1. Generate for all active prompts until <FACT> or EOS.
    2. For prompts that hit <FACT>, run an HF forward pass to extract the
       hidden state, then submit retrieval to a background thread.
    3. Collect retrieval results (from previous rounds), inject
       ``{retrieved_answer}</FACT>`` (the model then freely decodes the in-text
       fact span after ``</FACT>``), and continue.
    4. While retrieval is pending for some prompts, other prompts continue
       generating.

    Args:
        llm: Initialized vLLM LLM instance.
        checkpoint: HF retriever model for hidden state extraction.
        prompts: List of text prompts.
        index: RetrieverIndex for search.
        config: Generation configuration.
        executor: Thread pool for concurrent retrieval.

    Returns:
        List of VLLMRetrieverGenerationResult, one per input prompt.
    """
    tokenizer = llm.get_tokenizer()
    hf_device = torch.device(config.hf_device)

    fact_start_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
    fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)
    question_end_id = tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN)
    eos_id = tokenizer.eos_token_id

    # Fact-aware repetition penalty: route through extra_args (built-in disabled)
    # when enabled; otherwise use vLLM's built-in penalty unchanged.
    rep_penalty, fact_extra = fact_penalty_sampling_kwargs(
        config.repetition_penalty,
        config.fact_aware_repetition_penalty,
        fact_start_id,
        fact_end_id,
        [fact_start_id, fact_end_id, question_end_id],
    )

    stop_token_ids = [eos_id, fact_start_id]

    # No always-forbidden tokens. Forbidding </QUESTION> (to keep the retriever
    # out of the asker structure) has no benefit — the retriever doesn't emit
    # questions — and is unsafe: </QUESTION> is not in the retriever vocab, so
    # tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN) returns the UNK id,
    # which ALIASES to EOS/BOS (<|endoftext|> == id 0) in these checkpoints. A
    # -100 logit bias on that id would prevent the model from ever emitting EOS,
    # so it would never terminate (ran to budget).
    always_forbidden: dict[int, float] = {}

    n = len(prompts)
    batch_start_time = time.perf_counter()
    # Per-phase latency accumulators (batch-level; per-record at batch_size=1).
    # t_encode: vLLM shadow HF forward for the <FACT> hidden state (artifact).
    # t_search: raw faiss search wall (returned from the retrieval thread).
    t_generate = 0.0
    t_encode = 0.0
    t_search = 0.0
    gen_decoded_tokens = 0

    # Per-prompt state
    active = [True] * n
    current_texts = list(prompts)
    # Parallel token-space state (authoritative for generation): the model's ACTUAL
    # generated ids + injected ids, fed back each turn via TokensPrompt and never
    # round-tripped through text. Re-encoding the decoded string would canonicalize the
    # model's non-canonical BPE tokens into a different sequence it never produced
    # (off-distribution -> degeneration); feeding token ids matches the HF KV-cache loop.
    # Kept in sync with current_texts at every mutation site so extraction/output
    # (text-based) stay consistent.
    token_ids: list[list[int]] = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]

    def _rollback_tokens(idx: int) -> None:
        """Crop token_ids[idx] to just before its last <FACT> (mirrors the
        current_texts rfind/slice rollback)."""
        seq = token_ids[idx]
        for j in range(len(seq) - 1, -1, -1):
            if seq[j] == fact_start_id:
                del seq[j:]
                return

    def _gen_prompt(idx: int):
        """Generation input for a slot: the accumulated token ids (no re-tokenization)."""
        return TokensPrompt(prompt_token_ids=token_ids[idx])
    total_new_tokens = [0] * n   # all tokens including <FACT>/</FACT> overhead (safety ceiling)
    content_tokens = [0] * n     # tokens outside fact spans (checked vs max_new_tokens)
    num_retrievals = [0] * n
    failed_retrievals = [0] * n
    retrieved_entries: list[list[SearchResult]] = [[] for _ in range(n)]
    temp_forbidden: list[set[int]] = [set() for _ in range(n)]

    # Pending retrieval futures: idx -> (Future, query_vector)
    pending: dict[int, Future] = {}

    # enforce_lookup: prepend <FACT> to every prompt and kick off retrieval
    # before the first generation turn.
    if config.enforce_lookup:
        for i in range(n):
            current_texts[i] += FACT_START_TOKEN
            token_ids[i].append(fact_start_id)
            total_new_tokens[i] += 1
            _e0 = time.perf_counter()
            query_vector = _extract_fact_hidden_state(current_texts[i], checkpoint, hf_device)
            t_encode += time.perf_counter() - _e0
            if query_vector is None:
                logger.warning(f"Prompt {i}: enforce_lookup failed to extract <FACT> hidden state")
                failed_retrievals[i] += 1
                current_texts[i] = current_texts[i][: -len(FACT_START_TOKEN)]
                if token_ids[i] and token_ids[i][-1] == fact_start_id:
                    token_ids[i].pop()
                total_new_tokens[i] -= 1
                temp_forbidden[i].add(fact_start_id)
                continue

            def _search_single(qv, tk, st):
                _s0 = time.perf_counter()
                r = index.search(qv, top_k=tk, similarity_threshold=st)
                return (r[0] if r else []), time.perf_counter() - _s0

            pending[i] = executor.submit(
                _search_single,
                query_vector,
                config.retrieval_top_k,
                config.similarity_threshold,
            )

    for turn in range(config.max_turns):
        # Phase 0: Collect completed retrievals from previous round
        completed_indices = []
        for idx, future in list(pending.items()):
            if future.done():
                completed_indices.append(idx)

        for idx in completed_indices:
            future = pending.pop(idx)
            try:
                results, _search_s = future.result()
                t_search += _search_s
            except Exception as e:
                logger.warning(f"Retrieval failed for prompt {idx}: {e}")
                results = []

            if results:
                top_result = results[0]
                num_retrievals[idx] += 1
                retrieved_entries[idx].append(top_result)

                injection = f"{top_result.text_value}{FACT_END_TOKEN}"
                inject_ids = tokenizer.encode(top_result.text_value, add_special_tokens=False) + [fact_end_id]
                current_texts[idx] += injection
                token_ids[idx].extend(inject_ids)
                total_new_tokens[idx] += len(inject_ids)
                # injection is overhead — content_tokens[idx] unchanged
            else:
                # Failed retrieval — rollback <FACT>
                failed_retrievals[idx] += 1
                pos = current_texts[idx].rfind(FACT_START_TOKEN)
                if pos >= 0:
                    removed = current_texts[idx][pos:]
                    removed_tokens = len(tokenizer.encode(removed, add_special_tokens=False))
                    current_texts[idx] = current_texts[idx][:pos]
                    _rollback_tokens(idx)
                    total_new_tokens[idx] = max(0, total_new_tokens[idx] - removed_tokens)
                    # <FACT> was overhead, content_tokens[idx] unchanged
                temp_forbidden[idx].add(fact_start_id)

        # Phase 1: Identify prompts ready for generation (not pending retrieval)
        gen_indices: list[int] = []
        gen_prompts: list[str] = []
        gen_params: list[SamplingParams] = []

        for i in range(n):
            if not active[i] or i in pending:
                continue

            remaining_content = config.max_new_tokens - content_tokens[i]
            if remaining_content <= 0:
                active[i] = False
                continue

            logit_bias = dict(always_forbidden)
            for tid in temp_forbidden[i]:
                logit_bias[tid] = -100.0
            if (config.max_retrievals is not None
                    and num_retrievals[i] >= config.max_retrievals):
                logit_bias[fact_start_id] = -100.0

            # If temp_forbidden is non-empty, we just had a failed retrieval.
            # Only generate 1 token with retrieval disabled, then re-enable.
            effective_max_tokens = 1 if temp_forbidden[i] else remaining_content

            params = SamplingParams(
                n=1,
                temperature=config.temperature if config.temperature > 0 else 0.0,
                top_p=config.top_p,
                repetition_penalty=rep_penalty,
                max_tokens=effective_max_tokens,
                stop_token_ids=stop_token_ids,
                logit_bias=logit_bias if logit_bias else None,
                extra_args=fact_extra,
            )
            gen_indices.append(i)
            gen_prompts.append(_gen_prompt(i))
            gen_params.append(params)

        # If nothing to generate and nothing pending, we're done
        if not gen_prompts and not pending:
            break

        # Phase 2: Generate (only if there are prompts to generate for)
        if gen_prompts:
            _g0 = time.perf_counter()
            outputs = llm.generate(gen_prompts, sampling_params=gen_params, use_tqdm=False)
            t_generate += time.perf_counter() - _g0
            gen_decoded_tokens += sum(len(o.outputs[0].token_ids) for o in outputs)

            for idx, output in zip(gen_indices, outputs):
                gen_output = output.outputs[0]

                if not gen_output.token_ids:
                    active[idx] = False
                    continue

                generated_text = decode_continuation(tokenizer, list(gen_output.token_ids))
                num_new = len(gen_output.token_ids)
                total_new_tokens[idx] += num_new
                content_tokens[idx] += num_new  # all vLLM-generated tokens are content
                current_texts[idx] += generated_text
                token_ids[idx].extend(list(gen_output.token_ids))
                temp_forbidden[idx].clear()

                finish_reason = gen_output.finish_reason
                stop_reason = gen_output.stop_reason

                # EOS → done. vLLM v1 reports a natural EOS as finish_reason="stop"
                # with stop_reason=None (NOT eos_id); only the <FACT> stop token sets
                # stop_reason. stop_token_ids is [eos_id, fact_start_id] and length
                # stops report finish_reason="length", so any "stop" that isn't <FACT>
                # is the EOS terminator.
                if finish_reason == "stop" and stop_reason != fact_start_id:
                    active[idx] = False
                    continue

                # Trigger: <FACT>
                if finish_reason == "stop" and stop_reason == fact_start_id:
                    # Ensure <FACT> is in the text (<FACT> is overhead, not content)
                    if not current_texts[idx].endswith(FACT_START_TOKEN):
                        current_texts[idx] += FACT_START_TOKEN
                        total_new_tokens[idx] += 1
                    if not token_ids[idx] or token_ids[idx][-1] != fact_start_id:
                        token_ids[idx].append(fact_start_id)

                    # Extract hidden state via HF forward pass
                    _e0 = time.perf_counter()
                    query_vector = _extract_fact_hidden_state(
                        current_texts[idx], checkpoint, hf_device,
                    )
                    t_encode += time.perf_counter() - _e0

                    if query_vector is None:
                        logger.warning(f"Prompt {idx}: failed to extract <FACT> hidden state")
                        failed_retrievals[idx] += 1
                        pos = current_texts[idx].rfind(FACT_START_TOKEN)
                        if pos >= 0:
                            current_texts[idx] = current_texts[idx][:pos]
                            _rollback_tokens(idx)
                        temp_forbidden[idx].add(fact_start_id)
                        continue

                    # Submit retrieval to background thread
                    def _search_single(qv, tk, st):
                        _s0 = time.perf_counter()
                        r = index.search(qv, top_k=tk, similarity_threshold=st)
                        return (r[0] if r else []), time.perf_counter() - _s0

                    future = executor.submit(
                        _search_single,
                        query_vector,
                        config.retrieval_top_k,
                        config.similarity_threshold,
                    )
                    pending[idx] = future

                if content_tokens[idx] >= config.max_new_tokens:
                    active[idx] = False

        # If only pending items remain and no generation happened, wait for one
        if not gen_prompts and pending:
            # Block on the first pending future to make progress
            first_idx = next(iter(pending))
            pending[first_idx].result()  # Will be collected next iteration

    # Collect any remaining pending retrievals.  These are prompts whose FAISS
    # search finished after the main loop's max_turns ceiling.  Inject results
    # then generate one final continuation batch (retrieval forbidden, since we
    # can't handle <FACT> triggers outside the loop).
    drain_indices: list[int] = []
    for idx, future in pending.items():
        try:
            results, _search_s = future.result()
            t_search += _search_s
        except Exception:
            results = []

        if results:
            top_result = results[0]
            num_retrievals[idx] += 1
            retrieved_entries[idx].append(top_result)
            injection = f"{top_result.text_value}{FACT_END_TOKEN}"
            current_texts[idx] += injection
            token_ids[idx].extend(tokenizer.encode(top_result.text_value, add_special_tokens=False) + [fact_end_id])
        else:
            failed_retrievals[idx] += 1
            pos = current_texts[idx].rfind(FACT_START_TOKEN)
            if pos >= 0:
                current_texts[idx] = current_texts[idx][:pos]
                _rollback_tokens(idx)

        if active[idx]:
            drain_indices.append(idx)

    if drain_indices:
        logger.info(f"[drain] generating continuations for {len(drain_indices)} slow-retrieval samples")
        drain_prompts: list[str] = []
        drain_params: list[SamplingParams] = []
        drain_valid: list[int] = []
        forbidden_all = dict(always_forbidden)
        forbidden_all[fact_start_id] = -100.0  # no further retrievals outside the loop
        for idx in drain_indices:
            remaining_content = config.max_new_tokens - content_tokens[idx]
            if remaining_content <= 0:
                continue
            drain_params.append(SamplingParams(
                n=1,
                temperature=config.temperature if config.temperature > 0 else 0.0,
                top_p=config.top_p,
                repetition_penalty=rep_penalty,
                max_tokens=remaining_content,
                stop_token_ids=stop_token_ids,
                logit_bias=forbidden_all,
                extra_args=fact_extra,
            ))
            drain_prompts.append(_gen_prompt(idx))
            drain_valid.append(idx)

        if drain_prompts:
            _g0 = time.perf_counter()
            outputs = llm.generate(drain_prompts, sampling_params=drain_params, use_tqdm=False)
            t_generate += time.perf_counter() - _g0
            gen_decoded_tokens += sum(len(o.outputs[0].token_ids) for o in outputs)
            for idx, output in zip(drain_valid, outputs):
                gen_out = output.outputs[0]
                if gen_out.token_ids:
                    current_texts[idx] += decode_continuation(
                        tokenizer, list(gen_out.token_ids),
                    )
                    token_ids[idx].extend(list(gen_out.token_ids))
                    content_tokens[idx] += len(gen_out.token_ids)

    batch_elapsed = time.perf_counter() - batch_start_time
    return [
        VLLMRetrieverGenerationResult(
            prompt=prompts[i],
            text=current_texts[i],
            num_retrievals=num_retrievals[i],
            retrieved_entries=retrieved_entries[i],
            failed_retrievals=failed_retrievals[i],
            total_tokens=total_new_tokens[i],
            valid_tokens=content_tokens[i],
            gen_time_s=batch_elapsed,
            t_generate_s=t_generate,
            t_encode_s=t_encode,
            t_search_s=t_search,
            gen_decoded_tokens=gen_decoded_tokens,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: VLLMRetrieverGenerateConfig) -> None:
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Prompts: {config.prompts_path}")
    logger.info(f"Index: {config.index_path}")
    logger.info(f"vLLM GPU utilization: {config.gpu_memory_utilization}")
    logger.info(f"HF device: {config.hf_device}")

    # Load prompts
    prompts = load_prompts(config.prompts_path)
    logger.info(f"Loaded {len(prompts)} prompts")

    # Initialize vLLM (for text generation)
    llm_kwargs = {}
    if config.fact_aware_repetition_penalty:
        # Register the batch-level processor; it is a no-op for requests that
        # don't pass the fact-penalty extra_args.
        llm_kwargs["logits_processors"] = [FactAwareRepetitionLogitsProcessor]
    llm = LLM(
        model=config.model_path,
        tokenizer=config.model_path,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.seed,
        trust_remote_code=config.trust_remote_code,
        enforce_eager=config.enforce_eager,
        **llm_kwargs,
    )
    logger.info("vLLM engine initialized")

    checkpoint = None
    index = None
    if config.no_retrieval:
        logger.info("No-retrieval ablation: skipping HF model and index loading")
    else:
        # Load HF model (for hidden state extraction)
        hf_device = torch.device(config.hf_device)
        torch_dtype = _get_torch_dtype(config.torch_dtype)
        checkpoint = load_retriever_checkpoint(
            checkpoint_path=config.model_path,
            torch_dtype=torch_dtype,
            trust_remote_code=config.trust_remote_code,
            attn_implementation=config.attn_implementation,
            device=hf_device,
        )
        logger.info(f"HF retriever model loaded on {config.hf_device}")

        # Load index
        index = load_index(config.index_path, config.index)
        logger.info(f"Index loaded: {index.total_vectors:,} vectors")

    # Process in batches
    if config.output_path:
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: list[VLLMRetrieverGenerationResult] = []

    if config.no_retrieval:
        for batch_start in tqdm(
                range(0, len(prompts), config.batch_size), desc="Generating (no retrieval)",
        ):
            batch_prompts = prompts[batch_start:batch_start + config.batch_size]
            all_results.extend(generate_no_retrieval_batch(llm, batch_prompts, config))
    else:
        with ThreadPoolExecutor(max_workers=config.retrieval_workers) as executor:
            for batch_start in tqdm(
                    range(0, len(prompts), config.batch_size), desc="Generating",
            ):
                batch_prompts = prompts[batch_start:batch_start + config.batch_size]
                batch_results = generate_batch(
                    llm=llm,
                    checkpoint=checkpoint,
                    prompts=batch_prompts,
                    index=index,
                    config=config,
                    executor=executor,
                )
                all_results.extend(batch_results)

    # Recompute valid_tokens content-only. v2 format closes the retrieval
    # scaffolding with </FACT> (not </ANSWER>), so skip <FACT>...</FACT> ranges;
    # the in-text fact span after </FACT> is counted as content. The rule is
    # symmetric with the asker for cross-method comparability.
    tokenizer = llm.get_tokenizer()
    fact_start_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
    fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)
    for result in all_results:
        suffix = result.text[len(result.prompt):]
        suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
        result.valid_tokens = count_content_tokens(
            suffix_ids, fact_start_id=fact_start_id, fact_end_id=fact_end_id,
        )

    # Save results
    if config.output_path:
        with config.output_path.open("w") as f:
            for result in all_results:
                record = {
                    "prompt": result.prompt,
                    "text": result.text,
                    "num_retrievals": result.num_retrievals,
                    "failed_retrievals": result.failed_retrievals,
                    "retrieval_scores": [r.score for r in result.retrieved_entries],
                    "total_tokens": result.total_tokens,
                    "valid_tokens": result.valid_tokens,
                    "gen_time_s": result.gen_time_s,
                    "t_generate_s": result.t_generate_s,
                    "t_encode_s": result.t_encode_s,
                    "t_search_s": result.t_search_s,
                    "gen_decoded_tokens": result.gen_decoded_tokens,
                }
                f.write(json.dumps(record) + "\n")
        logger.info(f"Output saved to {config.output_path}")
    else:
        logger.info(f"Outputs: \n******************\n{all_results}\n******************\n")

    total_retrievals = sum(r.num_retrievals for r in all_results)
    total_failures = sum(r.failed_retrievals for r in all_results)
    logger.info(
        f"Done: {len(all_results)} prompts, "
        f"{total_retrievals} retrievals, {total_failures} failures"
    )


if __name__ == "__main__":
    main()
