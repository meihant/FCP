"""vLLM-based batched text generation with retrieval for LMLM-asker models.

Uses vLLM for efficient batched text generation. When the model generates
a trigger token (</QUESTION>), generation pauses for that prompt, the
question is extracted, retrieval is performed, and the answer is injected
before generation resumes.

Only supports LMLM-asker mode. LMLM-retriever requires access to model
hidden states which vLLM does not expose — use vllm_retriever_generate.py instead.

Index types: works with any ``SearchableIndex``. When the index is an
``AskerIndex``, its built-in sentence-transformer encoder is used to
embed questions. For a ``LargeScaleIndex`` (or any other index type
without a built-in encoder), the encoder spec is resolved in this order:
explicit ``encoder`` config block > encoder spec persisted alongside
the index (``asker_encoder.json``).

Inspired by TRL's GRPO trainer tool-call generation loop:
https://github.com/huggingface/trl/blob/6648832dfc20172d1ab1863db528a2f04cce66df/trl/trainer/grpo_trainer.py#L1358

Usage:
    uv run python -m lmlm.eval.vllm_asker_generate --config_path path/to/config.yaml
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pyrallis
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
from lmlm.eval._asker_search import SearchQuestionFn, build_search_question_fn
from lmlm.eval._utils import count_content_tokens, decode_continuation
from lmlm.eval.fact_aware_logits import (
    FactAwareRepetitionLogitsProcessor,
    fact_penalty_sampling_kwargs,
)
from lmlm.index.core import SearchResult
from lmlm.index.encoder_config import AskerEmbeddingConfig
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.loader import load_index

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# Configuration & result
# ---------------------------------------------------------------------------

@dataclass
class VLLMGenerateConfig:
    model_path: str
    index_path: Path
    prompts_path: Path
    output_path: Path

    # vLLM engine
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    seed: int = 42
    trust_remote_code: bool = False
    dtype: str = "bfloat16"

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

    # External sentence-transformer encoder for indices without a built-in
    # encoder (e.g. ``LargeScaleIndex``).  Three resolution paths:
    #   1. AskerIndex -- this field is ignored; the bundled encoder is used.
    #   2. Set explicitly here -- takes precedence over the persisted spec.
    #   3. Left as None -- the loader's persisted ``asker_encoder.json``
    #      (when present) is used; ``encoder_device`` may be supplied here
    #      to override the device while still reusing the persisted spec.
    encoder: Optional[AskerEmbeddingConfig] = None
    encoder_device: Optional[str] = None
    """Device override applied to the persisted-encoder fallback (path 3)."""

    # Loop safety: max generation rounds per prompt before giving up
    max_turns: int = 32

    # How many prompts to process in one vLLM batch
    batch_size: int = 64

    # Force the first generated token to be <FACT> (like enforce_lookup in lmlm_baseline)
    enforce_lookup: bool = False

    # Fact-aware repetition penalty: exempt <FACT>...</FACT> spans + structural
    # tokens so retrieved facts can be copied verbatim. No effect when
    # repetition_penalty == 1.0.
    fact_aware_repetition_penalty: bool = True

    # use_logit_bias: add an additive positive bias (logit_bias_strength) to the
    # opening <FACT> token to make the asker trigger retrieval more often. Mirrors
    # the structured baseline's db-token bias. DEFAULT off (no bias); strength 4 was
    # the best setting in the asker logit-bias sweep (PopQA 27.7 -> 36.1).
    use_logit_bias: bool = False
    logit_bias_strength: float = 4.0


@dataclass
class VLLMGenerationResult:
    """Output of a single vLLM generation call."""
    prompt: str
    text: str
    num_retrievals: int = 0
    retrieved_entries: list[SearchResult] = field(default_factory=list)
    failed_retrievals: int = 0
    # Inference-efficiency metrics. With batch_size=1 these are per-prompt,
    # end-to-end (model gen + retrieval + injection); with batch_size>1
    # gen_time_s is the wall time of the whole batch and is not per-prompt.
    total_tokens: int = 0
    valid_tokens: int = 0
    gen_time_s: float = 0.0
    # Per-phase latency decomposition (batch-level wall; per-record only at
    # batch_size=1). gen_decoded_tokens is the model-decoded token count
    # (including rolled-back tokens) — the denominator for a per-token rate.
    t_generate_s: float = 0.0
    t_encode_s: float = 0.0
    t_search_s: float = 0.0
    gen_decoded_tokens: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_last_question(text: str) -> Optional[str]:
    """Extract the last question (v2): walk from </QUESTION> back to <FACT>."""
    end_pos = text.rfind(QUESTION_END_TOKEN)
    if end_pos < 0:
        return None
    start_pos = text.rfind(FACT_START_TOKEN, 0, end_pos)
    if start_pos < 0:
        return None
    question = text[start_pos + len(FACT_START_TOKEN):end_pos].strip()
    return question if question else None


def _find_rollback_position(text: str) -> int:
    """Find position to truncate to on failed retrieval (before last <FACT>)."""
    pos = text.rfind(FACT_START_TOKEN)
    if pos >= 0:
        return pos
    logger.warning("Could not find <FACT> for rollback; no truncation applied")
    return len(text)


def _resolve_token_ids(
        tokenizer,
) -> tuple[int, int, int]:
    """Resolve annotation special token IDs.

    Returns:
        (question_end_id, fact_start_id, eos_id)
    """
    question_end_id = tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN)
    fact_start_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
    eos_id = tokenizer.eos_token_id
    return question_end_id, fact_start_id, eos_id


# ---------------------------------------------------------------------------
# Batched generation with retrieval
# ---------------------------------------------------------------------------


def generate_batch(
        llm: LLM,
        prompts: list[str],
        search_question: SearchQuestionFn,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        repetition_penalty: float = 1.0,
        retrieval_top_k: int = 1,
        similarity_threshold: Optional[float] = None,
        max_retrievals: Optional[int] = None,
        max_turns: int = 32,
        enforce_lookup: bool = False,
        fact_aware_repetition_penalty: bool = True,
        use_logit_bias: bool = False,
        logit_bias_strength: float = 4.0,
) -> list[VLLMGenerationResult]:
    """Run batched vLLM generation with retrieval for a list of prompts.

    The generation loop processes all prompts simultaneously:
    1. Generate for all active prompts until a stop token (</QUESTION> or EOS).
    2. For prompts that hit </QUESTION>, extract the question, perform
       retrieval, and inject ``{retrieved_answer}</FACT>`` (the model then
       freely decodes the in-text fact span after ``</FACT>``).
    3. On failed retrieval, rollback to before <FACT> and temporarily forbid
       trigger tokens.
    4. Repeat until all prompts are done or max_turns is reached.

    Args:
        llm: Initialized vLLM LLM instance.
        prompts: List of text prompts.
        search_question: Callable ``(question, top_k, threshold) -> [SearchResult]``
            that handles encoding (if needed) and index lookup.
        max_new_tokens: Max content tokens (model-generated only, excluding injected answers).
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        retrieval_top_k: Top-k for retrieval.
        similarity_threshold: Minimum similarity for retrieval results.
        max_retrievals: Max retrieval operations per prompt.
        max_turns: Max generation rounds per prompt.

    Returns:
        List of VLLMGenerationResult, one per input prompt.
    """
    tokenizer = llm.get_tokenizer()
    # v2 token set (no answer-open/close tokens); eval's bos_id handling kept.
    question_end_id, _fact_start_id, eos_id = _resolve_token_ids(tokenizer)
    fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)
    bos_id = tokenizer.bos_token_id

    # Fact-aware repetition penalty: route through extra_args (built-in disabled)
    # when enabled; otherwise use vLLM's built-in penalty unchanged.
    rep_penalty, fact_extra = fact_penalty_sampling_kwargs(
        repetition_penalty,
        fact_aware_repetition_penalty,
        _fact_start_id,
        fact_end_id,
        [_fact_start_id, fact_end_id, question_end_id],
    )

    stop_token_ids = [eos_id, question_end_id]
    if bos_id is not None and bos_id != eos_id:
        stop_token_ids.append(bos_id)

    # v2 has no answer-open/close tokens left to forbid.
    always_forbidden_bias: dict[int, float] = {}

    n = len(prompts)
    batch_start_time = time.perf_counter()
    # Per-phase latency accumulators (batch-level; per-record at batch_size=1).
    t_generate = 0.0
    t_encode = 0.0
    t_search = 0.0
    gen_decoded_tokens = 0

    # Per-prompt state
    active = [True] * n
    current_texts = list(prompts)
    # Parallel token-space state (authoritative for generation): the model's ACTUAL
    # generated ids + injected ids, fed back each turn via TokensPrompt and never
    # round-tripped through text (re-encoding the decoded string would canonicalize the
    # model's non-canonical BPE tokens into a sequence it never produced). Matches the HF
    # KV-cache loop.
    token_ids: list[list[int]] = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]

    def _rollback_tokens(idx: int) -> None:
        """Crop token_ids[idx] to just before its last <FACT> (mirrors the text rollback)."""
        seq = token_ids[idx]
        for j in range(len(seq) - 1, -1, -1):
            if seq[j] == _fact_start_id:
                del seq[j:]
                return

    def _gen_prompt(idx: int):
        return TokensPrompt(prompt_token_ids=token_ids[idx])

    if enforce_lookup:
        prefix = FACT_START_TOKEN
        prefix_tokens = len(tokenizer.encode(prefix, add_special_tokens=False))
        for i in range(n):
            current_texts[i] = current_texts[i] + prefix
            token_ids[i].append(_fact_start_id)
        # enforce_lookup prefix is overhead — content_tokens unchanged

    # content_tokens: model-generated tokens only (excludes injected <ANSWER> overhead).
    # Used to check against max_new_tokens so retrieval overhead doesn't shrink the budget.
    content_tokens = [0] * n
    total_new_tokens = [0] * n  # safety ceiling: content + overhead
    if enforce_lookup:
        total_new_tokens = [prefix_tokens] * n
    num_retrievals = [0] * n
    failed_retrievals = [0] * n
    retrieved_entries: list[list[SearchResult]] = [[] for _ in range(n)]
    temp_forbidden: list[set[int]] = [set() for _ in range(n)]

    for turn in range(max_turns):
        # Collect active prompts
        active_indices = [i for i in range(n) if active[i]]
        if not active_indices:
            break

        # Build per-prompt generation requests
        gen_indices: list[int] = []
        gen_prompts: list[str] = []
        gen_params: list[SamplingParams] = []

        for i in active_indices:
            remaining_content = max_new_tokens - content_tokens[i]
            if remaining_content <= 0:
                active[i] = False
                continue

            # Per-prompt logit bias: always-forbidden + temporary
            logit_bias = dict(always_forbidden_bias)
            # Optional additive bias on the <FACT> trigger to encourage retrieval.
            if use_logit_bias:
                logit_bias[_fact_start_id] = logit_bias_strength
            for tid in temp_forbidden[i]:
                logit_bias[tid] = -100.0  # structural forbids override the +bias
            retrievals_exhausted = max_retrievals is not None and num_retrievals[i] >= max_retrievals
            if retrievals_exhausted:
                logit_bias[question_end_id] = -100.0
                if bos_id is not None:
                    logit_bias[bos_id] = -100.0

            # After a failed retrieval temp_forbidden is set: generate only 1 token to
            # step past the suppression window (mirrors lmlm_baseline behaviour).
            if temp_forbidden[i]:
                effective_max_tokens = 1
            elif retrievals_exhausted:
                effective_max_tokens = remaining_content
            else:
                effective_max_tokens = remaining_content + 128

            params = SamplingParams(
                n=1,
                temperature=temperature if temperature > 0 else 0.0,
                top_p=top_p,
                repetition_penalty=rep_penalty,
                max_tokens=effective_max_tokens,
                stop_token_ids=stop_token_ids,
                logit_bias=logit_bias if logit_bias else None,
                extra_args=fact_extra,
            )
            gen_indices.append(i)
            gen_prompts.append(_gen_prompt(i))
            gen_params.append(params)

        if not gen_prompts:
            break

        # Batch generate
        _g0 = time.perf_counter()
        outputs = llm.generate(gen_prompts, sampling_params=gen_params, use_tqdm=False)
        t_generate += time.perf_counter() - _g0
        gen_decoded_tokens += sum(len(o.outputs[0].token_ids) for o in outputs)

        # Process outputs
        for idx, output in zip(gen_indices, outputs):
            gen_output = output.outputs[0]

            if not gen_output.token_ids:
                active[idx] = False
                continue

            generated_text = decode_continuation(tokenizer, list(gen_output.token_ids))
            num_new = len(gen_output.token_ids)
            total_new_tokens[idx] += num_new
            current_texts[idx] += generated_text
            token_ids[idx].extend(list(gen_output.token_ids))
            temp_forbidden[idx].clear()

            # Use finish_reason / stop_reason for robust detection
            # (vLLM may or may not include stop tokens in token_ids)
            finish_reason = gen_output.finish_reason
            stop_reason = gen_output.stop_reason

            # EOS → done; all generated tokens are content
            if finish_reason == "stop" and stop_reason == eos_id:
                content_tokens[idx] += num_new
                active[idx] = False
                continue

            # Trigger: </QUESTION>
            if finish_reason == "stop" and stop_reason == question_end_id:
                # Ensure the trigger token text is in the prompt.
                # Use rstrip() in case the tokenizer emits trailing whitespace.
                if not current_texts[idx].rstrip().endswith(QUESTION_END_TOKEN):
                    current_texts[idx] += QUESTION_END_TOKEN
                    total_new_tokens[idx] += 1
                if not token_ids[idx] or token_ids[idx][-1] != question_end_id:
                    token_ids[idx].append(question_end_id)

                # Tokens generated before the <FACT> query opener are content;
                # the query itself (v2: <FACT>...question...</QUESTION>) is
                # overhead and does not count.
                query_start = generated_text.rfind(FACT_START_TOKEN)
                if query_start >= 0:
                    content_part = generated_text[:query_start]
                    content_tokens[idx] += len(
                        tokenizer.encode(content_part, add_special_tokens=False)
                    ) if content_part.strip() else 0
                # If <FACT> isn't in generated_text (edge case: stop token
                # was included in token_ids by vLLM), count all as content.
                else:
                    content_tokens[idx] += num_new

                question_text = _extract_last_question(current_texts[idx])

                if question_text is None:
                    logger.warning(f"Prompt {idx}: could not extract question")
                    rollback_pos = _find_rollback_position(current_texts[idx])
                    removed_text = current_texts[idx][rollback_pos:]
                    removed_tokens = len(tokenizer.encode(removed_text, add_special_tokens=False))
                    current_texts[idx] = current_texts[idx][:rollback_pos]
                    _rollback_tokens(idx)
                    content_tokens[idx] = max(0, content_tokens[idx] - removed_tokens)
                    total_new_tokens[idx] = max(0, total_new_tokens[idx] - removed_tokens)
                    failed_retrievals[idx] += 1
                    temp_forbidden[idx].add(question_end_id)
                    continue

                results = search_question(
                    question_text, retrieval_top_k, similarity_threshold,
                )
                # Encode vs faiss-search split (set by build_search_question_fn).
                t_encode += getattr(search_question, "last_encode_s", 0.0)
                t_search += getattr(search_question, "last_search_s", 0.0)

                if results:
                    top_result = results[0]
                    num_retrievals[idx] += 1
                    retrieved_entries[idx].append(top_result)

                    # v2 injection: answer + </FACT>; the model then resumes
                    # free decoding of the in-text fact span. Overhead only,
                    # does not count as content.
                    injection = f"{top_result.text_value}{FACT_END_TOKEN}"
                    inject_ids = tokenizer.encode(top_result.text_value, add_special_tokens=False) + [fact_end_id]
                    current_texts[idx] += injection
                    token_ids[idx].extend(inject_ids)
                    total_new_tokens[idx] += len(inject_ids)
                else:
                    # Failed retrieval → rollback to before last <FACT>
                    failed_retrievals[idx] += 1
                    rollback_pos = _find_rollback_position(current_texts[idx])
                    removed_text = current_texts[idx][rollback_pos:]
                    removed_tokens = len(tokenizer.encode(removed_text, add_special_tokens=False))
                    current_texts[idx] = current_texts[idx][:rollback_pos]
                    _rollback_tokens(idx)
                    content_tokens[idx] = max(0, content_tokens[idx] - removed_tokens)
                    total_new_tokens[idx] = max(0, total_new_tokens[idx] - removed_tokens)
                    temp_forbidden[idx].add(question_end_id)
            else:
                # Length stop or unexpected stop (e.g. BOS) — all tokens are content
                content_tokens[idx] += num_new
                if finish_reason == "stop":
                    active[idx] = False
                    continue

            # Budget exhausted
            if content_tokens[idx] >= max_new_tokens:
                active[idx] = False

    batch_elapsed = time.perf_counter() - batch_start_time
    return [
        VLLMGenerationResult(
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


def generate_no_retrieval_batch(
        llm: LLM,
        prompts: list[str],
        max_new_tokens: int,
        temperature: float,
        top_p: float,
) -> list[VLLMGenerationResult]:
    """Generate text without retrieval by forbidding all annotation tokens.

    Args:
        llm: Initialized vLLM LLM instance.
        prompts: List of text prompts.
        max_new_tokens: Max new tokens per prompt.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.

    Returns:
        List of VLLMGenerationResult (no retrieval metadata).
    """
    tokenizer = llm.get_tokenizer()
    question_end_id, fact_start_id, _ = _resolve_token_ids(tokenizer)

    # Resolve all annotation token IDs (v2 set).
    fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)

    all_annotation_ids = {fact_start_id, fact_end_id, question_end_id}
    logit_bias = {tid: -100.0 for tid in all_annotation_ids}

    params = SamplingParams(
        n=1,
        temperature=temperature if temperature > 0 else 0.0,
        top_p=top_p,
        max_tokens=max_new_tokens,
        logit_bias=logit_bias,
    )

    batch_start_time = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=params)
    batch_elapsed = time.perf_counter() - batch_start_time

    results = []
    for i, output in enumerate(outputs):
        gen_output = output.outputs[0]
        generated_text = decode_continuation(tokenizer, list(gen_output.token_ids))
        num_new = len(gen_output.token_ids)
        results.append(VLLMGenerationResult(
            prompt=prompts[i],
            text=prompts[i] + generated_text,
            total_tokens=num_new,
            valid_tokens=num_new,
            gen_time_s=batch_elapsed,
        ))
    return results


# ---------------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------------

def _load_prompts(prompts_path: Path) -> list[str]:
    """Load prompts from a JSONL file. Each line: {"prompt": "..."}."""
    prompts = []
    with prompts_path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                prompts.append(data["prompt"])
    return prompts


@pyrallis.wrap()
def main(config: VLLMGenerateConfig) -> None:
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Prompts: {config.prompts_path}")
    logger.info(f"Index: {config.index_path}")

    # Load prompts
    prompts = _load_prompts(config.prompts_path)
    logger.info(f"Loaded {len(prompts)} prompts")

    # Initialize vLLM
    llm_kwargs = {}
    if config.fact_aware_repetition_penalty:
        llm_kwargs["logits_processors"] = [FactAwareRepetitionLogitsProcessor]
    llm = LLM(
        model=config.model_path,
        tokenizer=config.model_path,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.seed,
        trust_remote_code=config.trust_remote_code,
        dtype=config.dtype,
        **llm_kwargs,
    )
    logger.info("vLLM engine initialized")

    # Load index
    index = load_index(config.index_path, config.index)
    logger.info(
        f"Index loaded: {type(index).__name__} ({index.total_vectors:,} vectors)"
    )

    # Build the search callable.  AskerIndex bundles its own encoder; for
    # any other SearchableIndex (e.g. LargeScaleIndex) we load a
    # sentence-transformer separately based on ``config.encoder``, falling
    # back to the encoder spec persisted with the index.
    search_question = build_search_question_fn(
        index, config.encoder, config.encoder_device,
    )

    # Process in batches
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: list[VLLMGenerationResult] = []

    for batch_start in tqdm(range(0, len(prompts), config.batch_size), desc="Generating"):
        batch_prompts = prompts[batch_start:batch_start + config.batch_size]
        batch_results = generate_batch(
            llm=llm,
            prompts=batch_prompts,
            search_question=search_question,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
            retrieval_top_k=config.retrieval_top_k,
            similarity_threshold=config.similarity_threshold,
            max_retrievals=config.max_retrievals,
            max_turns=config.max_turns,
            enforce_lookup=config.enforce_lookup,
            fact_aware_repetition_penalty=config.fact_aware_repetition_penalty,
            use_logit_bias=config.use_logit_bias,
            logit_bias_strength=config.logit_bias_strength,
        )
        all_results.extend(batch_results)

    # Recompute valid_tokens content-only. v2 format closes the retrieval
    # scaffolding with </FACT> (not </ANSWER>), so skip <FACT>...</FACT> ranges;
    # the in-text fact span after </FACT> is counted as content.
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
    with config.output_path.open("w") as f:
        for result in all_results:
            record = {
                "prompt": result.prompt,
                "text": result.text,
                "num_retrievals": result.num_retrievals,
                "failed_retrievals": result.failed_retrievals,
                "total_tokens": result.total_tokens,
                "valid_tokens": result.valid_tokens,
                "gen_time_s": result.gen_time_s,
                "t_generate_s": result.t_generate_s,
                "t_encode_s": result.t_encode_s,
                "t_search_s": result.t_search_s,
                "gen_decoded_tokens": result.gen_decoded_tokens,
            }
            f.write(json.dumps(record) + "\n")

    total_retrievals = sum(r.num_retrievals for r in all_results)
    total_failures = sum(r.failed_retrievals for r in all_results)
    logger.info(
        f"Done: {len(all_results)} prompts, "
        f"{total_retrievals} retrievals, {total_failures} failures"
    )
    logger.info(f"Output saved to {config.output_path}")


if __name__ == "__main__":
    main()
