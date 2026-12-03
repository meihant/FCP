"""vLLM-based batched dynamic replacement for **LMLM-asker** models only.

Replaces annotated questions/answers with generated questions and retrieved
answers, using vLLM for efficient batched question generation.

Force-decodes context tokens (via prompt prefilling), generates questions at
<FACT> tokens using vLLM, and retrieves answers from an AskerIndex. Question
generation is batched across samples for GPU efficiency.

LMLM-retriever is NOT supported here because it requires access to model hidden
states at <FACT> positions, which vLLM does not expose. Use
batched_retriever_dynamic_replace.py for retriever (Co-LMLM) mode.

Usage:
    uv run python -m lmlm.eval.vllm_asker_dynamic_replace --config_path path/to/config.yaml
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pyrallis
from loguru import logger
from tqdm import tqdm
from vllm import LLM, SamplingParams

from annotation.annotate.sharded_cache import ShardedAnnotationsOutput
from annotation.common import extract_annotations
from annotation.training.dataset_utils import load_generative_dataset
from lmlm.modeling_format import (
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    QUESTION_END_TOKEN,
    to_llm_format,
)
from common import register_pyrallis_encoders
from lmlm.eval._asker_search import SearchQuestionFn, build_search_question_fn
from lmlm.index.encoder_config import AskerEmbeddingConfig
from lmlm.index.index_loading_config import IndexLoadConfig
from lmlm.index.loader import load_index

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class VLLMAskerDynamicReplaceConfig:
    model_path: str
    dataset_path: Path
    index_path: Path
    output_path: Path

    annotated_text_column: str = "annotated_text"
    text_column: str = "text"
    max_seq_length: int = 2048

    # vLLM engine
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    seed: int = 42
    trust_remote_code: bool = False

    # Generation config (for question generation)
    max_question_tokens: int = 64
    temperature: float = 1.0
    top_p: float = 1.0

    # Retrieval config
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None

    # Index loading
    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)

    # External sentence-transformer encoder for indices without a built-in
    # encoder (e.g. ``LargeScaleIndex``).  Three resolution paths:
    #   1. AskerIndex -- this field is ignored; the bundled encoder is used.
    #   2. Set explicitly here -- takes precedence over the persisted spec.
    #   3. Left as None -- the loader's persisted ``asker_encoder.yaml``
    #      (when present) is used; ``encoder_device`` may be supplied here
    #      to override the device while still reusing the persisted spec.
    encoder: Optional[AskerEmbeddingConfig] = None
    encoder_device: Optional[str] = None
    """Device override applied to the persisted-encoder fallback (path 3)."""

    # How many samples to process simultaneously
    batch_size: int = 64


# ---------------------------------------------------------------------------
# Segment parsing
# ---------------------------------------------------------------------------

@dataclass
class ContextSegment:
    """A segment of context text to be prefilled."""
    text: str


@dataclass
class FactBlock:
    """A <FACT> block where a question must be generated and answer retrieved."""
    fact_span_text: str
    original_question: Optional[str]
    original_fact_span: str


@dataclass
class ParsedSample:
    """A parsed annotated text sample split into segments."""
    sample_id: str
    original_text: str
    stripped_text: str
    original_annotations: list
    segments: list  # list of ContextSegment | FactBlock


def _truncate_llm_text(llm_text: str, tokenizer, max_seq_length: int) -> str:
    """Truncate v2 LLM-format text to max_seq_length tokens, avoiding mid-block cuts.

    Tokenizes with truncation, decodes back, then drops any trailing incomplete
    ``<FACT>...`` block (one whose ``<FACT>`` has no matching ``</FACT>``).
    In v2 the in-text fact span sits AFTER ``</FACT>``, so we keep everything
    up to the next incomplete ``<FACT>``.
    """
    token_ids = tokenizer(
        llm_text, truncation=True, max_length=max_seq_length, add_special_tokens=True,
    )["input_ids"]
    truncated = tokenizer.decode(token_ids, skip_special_tokens=False)

    # If tokenization didn't truncate, return original to avoid decode artifacts
    full_ids = tokenizer(llm_text, truncation=False, add_special_tokens=True)["input_ids"]
    if len(token_ids) >= len(full_ids):
        return llm_text

    last_fact_start = truncated.rfind(FACT_START_TOKEN)
    last_fact_end = truncated.rfind(FACT_END_TOKEN)
    if last_fact_start > last_fact_end:
        # Incomplete trailing block: cut before its <FACT>.
        return truncated[:last_fact_start]
    return truncated


def _parse_sample_into_segments(
        sample_id: str,
        annotated_text: str,
        original_text: str,
        tokenizer=None,
        max_seq_length: Optional[int] = None,
) -> ParsedSample:
    """Parse annotated text into alternating context/fact-block segments.

    Converts to LLM format first, then splits on <FACT>...</FACT> blocks.
    Each ContextSegment contains raw text (including annotation tokens for
    already-resolved prior facts). Each FactBlock contains the fact span
    text and original question/answer metadata.

    If tokenizer and max_seq_length are provided, the LLM text is truncated
    to fit within max_seq_length tokens before parsing.
    """
    annotations, stripped_text = extract_annotations(annotated_text)
    llm_text = to_llm_format(annotated_text, include_answers=True)

    if tokenizer is not None and max_seq_length is not None:
        llm_text = _truncate_llm_text(llm_text, tokenizer, max_seq_length)

    segments: list = []
    fact_idx = 0
    pos = 0

    while pos < len(llm_text):
        # Find next <FACT>
        fact_start_pos = llm_text.find(FACT_START_TOKEN, pos)

        if fact_start_pos < 0:
            # No more facts — rest is context
            remaining = llm_text[pos:]
            if remaining:
                segments.append(ContextSegment(text=remaining))
            break

        # Context before this <FACT>
        if fact_start_pos > pos:
            segments.append(ContextSegment(text=llm_text[pos:fact_start_pos]))

        # Parse the v2 fact block: <FACT>q?</QUESTION>a</FACT>span
        # The in-text fact span sits AFTER </FACT>, up to the NEXT <FACT>
        # or end-of-text.
        fact_end_pos = llm_text.find(FACT_END_TOKEN, fact_start_pos)
        if fact_end_pos < 0:
            # Malformed — treat rest as context
            segments.append(ContextSegment(text=llm_text[fact_start_pos:]))
            break

        span_start = fact_end_pos + len(FACT_END_TOKEN)
        # The in-text span ends at the next <FACT> (if any) or end-of-text.
        next_fact = llm_text.find(FACT_START_TOKEN, span_start)
        span_end = next_fact if next_fact >= 0 else len(llm_text)
        fact_span_text = llm_text[span_start:span_end]

        original_question = None
        original_fact_span = ""
        if fact_idx < len(annotations):
            original_question = annotations[fact_idx].annotation_question
            original_fact_span = annotations[fact_idx].annotated_text

        segments.append(FactBlock(
            fact_span_text=fact_span_text,
            original_question=original_question,
            original_fact_span=original_fact_span,
        ))
        fact_idx += 1
        pos = span_end

    return ParsedSample(
        sample_id=sample_id,
        original_text=original_text,
        stripped_text=stripped_text,
        original_annotations=annotations,
        segments=segments,
    )


# ---------------------------------------------------------------------------
# Batched dynamic replacement
# ---------------------------------------------------------------------------

@dataclass
class _SampleState:
    """Mutable state for a single sample during batched processing."""
    parsed: ParsedSample
    seg_idx: int = 0
    prompt: str = ""
    result_annotations: list = None
    active: bool = True
    needs_generation: bool = False

    def __post_init__(self):
        if self.result_annotations is None:
            self.result_annotations = []


def _reconstruct_annotated_text(
        stripped_text: str,
        original_annotations: list,
        result_annotations: list[dict],
) -> str:
    """Reconstruct annotated text with dynamically retrieved answers.

    Builds the standard <FACT q="..." a="...">content</FACT> format.
    """
    result = ""
    last_end = 0

    for orig_ann, res_ann in zip(original_annotations, result_annotations):
        result += stripped_text[last_end:orig_ann.span_start]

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


def process_samples_batch(
        llm: LLM,
        samples: list[ParsedSample],
        search_question: SearchQuestionFn,
        config: VLLMAskerDynamicReplaceConfig,
) -> list[Optional[str]]:
    """Process a batch of samples with vLLM-batched question generation.

    Iterates through samples' segments in lockstep. At each round:
    1. Advance all samples through context segments (no generation needed,
       just accumulate prompt text).
    2. Collect samples that have reached a FactBlock (need question generation).
    3. Batch-generate questions with vLLM.
    4. Perform retrieval for each generated question.
    5. Inject ``{answer}</FACT>{fact_span}`` (v2: span sits AFTER ``</FACT>``)
       and continue.

    vLLM's automatic prefix caching ensures that the accumulated context
    (which grows as we process more facts) is only computed once.

    Args:
        llm: Initialized vLLM LLM instance.
        samples: Pre-parsed samples.
        search_question: Callable ``(question, top_k, threshold) -> [SearchResult]``
            used to retrieve answers for generated questions.
        config: Dynamic replacement configuration.

    Returns:
        List of reconstructed annotated texts (None if processing failed).
    """
    tokenizer = llm.get_tokenizer()

    # Resolve forbidden token IDs for question generation (v2).
    fact_start_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
    fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)
    question_end_id = tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN)

    # </QUESTION> is the stop token; do not forbid it.
    forbidden_during_question = {
        fact_start_id: -100.0,
        fact_end_id: -100.0,
    }

    question_gen_params = SamplingParams(
        n=1,
        temperature=config.temperature if config.temperature > 0 else 0.0,
        top_p=config.top_p,
        max_tokens=config.max_question_tokens,
        stop_token_ids=[question_end_id],
        logit_bias=forbidden_during_question,
    )

    states = [_SampleState(parsed=s) for s in samples]
    max_rounds = max((
        sum(1 for seg in s.segments if isinstance(seg, FactBlock))
        for s in samples
    ), default=0) + 1

    for _round in range(max_rounds):
        # Phase 1: Advance through context segments
        for state in states:
            if not state.active:
                continue
            state.needs_generation = False

            while state.seg_idx < len(state.parsed.segments):
                seg = state.parsed.segments[state.seg_idx]

                if isinstance(seg, ContextSegment):
                    state.prompt += seg.text
                    state.seg_idx += 1
                elif isinstance(seg, FactBlock):
                    # Reached a fact block — seed with <FACT> only (v2 has no
                    # open <QUESTION>; the model emits the question directly
                    # after <FACT> and stops on </QUESTION>).
                    state.prompt += FACT_START_TOKEN
                    state.needs_generation = True
                    break
            else:
                # All segments processed
                state.active = False

        # Phase 2: Batch-generate questions for all samples that need it
        gen_indices = [i for i, s in enumerate(states) if s.needs_generation]
        if not gen_indices:
            break

        gen_prompts = [states[i].prompt for i in gen_indices]

        outputs = llm.generate(
            gen_prompts, sampling_params=question_gen_params, use_tqdm=False,
        )

        # Phase 3: Process generated questions and perform retrieval
        for idx, output in zip(gen_indices, outputs):
            state = states[idx]
            seg = state.parsed.segments[state.seg_idx]
            assert isinstance(seg, FactBlock)

            gen_output = output.outputs[0]
            generated_text = tokenizer.decode(
                list(gen_output.token_ids), skip_special_tokens=False,
            ) if gen_output.token_ids else ""

            # Extract question text (strip </QUESTION> if present)
            question_text = generated_text
            if question_text.endswith(QUESTION_END_TOKEN):
                question_text = question_text[:-len(QUESTION_END_TOKEN)]
            question_text = question_text.strip()

            if not question_text:
                question_text = None

            # Append question + </QUESTION> to prompt
            state.prompt += generated_text
            if not generated_text.endswith(QUESTION_END_TOKEN):
                state.prompt += QUESTION_END_TOKEN

            # Perform retrieval
            retrieved_answer = ""
            if question_text is not None:
                results = search_question(
                    question_text,
                    config.retrieval_top_k,
                    config.similarity_threshold,
                )
                if results:
                    retrieved_answer = results[0].text_value

            # v2 injection: answer + </FACT> + fact span (span sits OUTSIDE the block)
            state.prompt += (
                f"{retrieved_answer}{FACT_END_TOKEN}{seg.fact_span_text}"
            )

            state.result_annotations.append({
                "question": question_text,
                "answer": retrieved_answer,
                "fact_span": seg.original_fact_span,
            })

            state.seg_idx += 1
            state.needs_generation = False

    # Reconstruct annotated texts
    results: list[Optional[str]] = []
    for state in states:
        try:
            text = _reconstruct_annotated_text(
                state.parsed.stripped_text,
                state.parsed.original_annotations,
                state.result_annotations,
            )
            results.append(text)
        except Exception as e:
            logger.warning(f"Failed to reconstruct sample {state.parsed.sample_id}: {e}")
            results.append(None)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_vllm_asker_dynamic_replace(config: VLLMAskerDynamicReplaceConfig) -> None:
    """Run vLLM-based batched dynamic replacement for LMLM-asker models.

    Initialises the vLLM engine, loads the index and dataset, performs batched
    question generation + retrieval, and saves the output dataset.
    """
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Dataset path: {config.dataset_path}")
    logger.info(f"Index path: {config.index_path}")

    # Initialize vLLM
    llm = LLM(
        model=config.model_path,
        tokenizer=config.model_path,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.seed,
        trust_remote_code=config.trust_remote_code,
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

    # Load dataset
    logger.info(f"Loading dataset from {config.dataset_path}")
    df = load_generative_dataset(config.dataset_path)
    logger.info(f"Loaded {len(df)} samples")

    # Parse all samples
    parsed_samples: list[ParsedSample] = []
    sample_indices: list[int] = []  # Maps parsed index -> df row index
    for idx in range(len(df)):
        row = df.iloc[idx]
        annotated_text = row[config.annotated_text_column]
        original_text = row.get(config.text_column, "")
        sample_id = str(row.get("id", idx))

        if not annotated_text:
            continue

        try:
            parsed = _parse_sample_into_segments(
                sample_id, annotated_text, original_text,
                tokenizer=llm.get_tokenizer(),
                max_seq_length=config.max_seq_length,
            )
            parsed_samples.append(parsed)
            sample_indices.append(idx)
        except Exception as e:
            logger.warning(f"Failed to parse sample {sample_id}: {e}")

    logger.info(f"Parsed {len(parsed_samples)} samples")

    # Process in batches
    output = ShardedAnnotationsOutput(output_dir=config.output_path)
    output.save_llm_details({
        "mode": "asker_vllm",
        "model_path": config.model_path,
        "index_path": str(config.index_path),
    })

    new_annotations: dict[str, dict] = {}
    num_processed = 0
    num_failed = 0

    for batch_start in tqdm(
            range(0, len(parsed_samples), config.batch_size),
            desc="Processing batches",
    ):
        batch_parsed = parsed_samples[batch_start:batch_start + config.batch_size]
        batch_df_indices = sample_indices[batch_start:batch_start + config.batch_size]

        try:
            batch_results = process_samples_batch(
                llm=llm,
                samples=batch_parsed,
                search_question=search_question,
                config=config,
            )
        except Exception as e:
            logger.warning(f"Batch starting at {batch_start} failed: {e}")
            num_failed += len(batch_parsed)
            continue

        for parsed, new_text, df_idx in zip(batch_parsed, batch_results, batch_df_indices):
            row = df.iloc[df_idx]
            sample_id = parsed.sample_id
            original_text = row.get(config.text_column, "")

            if new_text is not None:
                new_annotations[sample_id] = {
                    "text": original_text,
                    "annotated_text": new_text,
                }
                num_processed += 1
            else:
                num_failed += 1

        # Flush periodically
        if len(new_annotations) >= 100:
            output.save_annotations(new_annotations)
            new_annotations = {}

    # Flush remaining
    if new_annotations:
        output.save_annotations(new_annotations)

    logger.info(f"Processing complete: {num_processed} succeeded, {num_failed} failed")
    logger.info(f"Output saved to {config.output_path}")


@pyrallis.wrap()
def main(config: VLLMAskerDynamicReplaceConfig) -> None:
    run_vllm_asker_dynamic_replace(config)


if __name__ == "__main__":
    main()
