"""
Document splitting for question generator training.

Splits annotated documents into chunks to reduce the distance between fact spans
and their corresponding question prompts. Each chunk's facts get prompts that are
closer in position IDs to the relevant text.

For chunk i, the training context is: C_1 + C_2 + ... + C_i + buffer_from_C_{i+1}
Only facts from chunk C_i generate training prompts.
"""

import bisect
import re
from dataclasses import dataclass
from typing import Callable

import pysbd
from datasets import Dataset
from loguru import logger
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from annotation.training.question_generator.dataset_utils import (
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    FACT_ID_TOKEN,
)

_FACT_ID_PATTERN = re.compile(
    rf'{re.escape(FACT_START_TOKEN)}(\d+){re.escape(FACT_ID_TOKEN)}'
)


@dataclass
class _Segment:
    """A sentence-level text unit that never splits a fact span."""
    text: str
    token_count: int
    fact_ids: list[int]


def _segment_preserving_facts(
        text: str,
        count_tokens_fn: Callable[[str], int],
) -> list[_Segment]:
    """
    Segment text into sentence-level units, merging segments that would split fact spans.

    Uses pysbd for sentence segmentation (preserving separators so ''.join(segments) == text).
    Tracks <FACT>/</FACT> nesting depth to merge sentences that cross fact boundaries.
    """
    segmenter = pysbd.Segmenter(language="en", clean=False)
    raw_segments = segmenter.segment(text)

    merged: list[_Segment] = []
    current_parts: list[str] = []
    depth = 0

    for seg in raw_segments:
        current_parts.append(seg)
        depth += seg.count(FACT_START_TOKEN) - seg.count(FACT_END_TOKEN)
        if depth <= 0:
            merged_text = ''.join(current_parts)
            fact_ids = [int(m.group(1)) for m in _FACT_ID_PATTERN.finditer(merged_text)]
            merged.append(_Segment(
                text=merged_text,
                token_count=count_tokens_fn(merged_text),
                fact_ids=fact_ids,
            ))
            current_parts = []
            depth = 0

    if current_parts:
        merged_text = ''.join(current_parts)
        fact_ids = [int(m.group(1)) for m in _FACT_ID_PATTERN.finditer(merged_text)]
        merged.append(_Segment(
            text=merged_text,
            token_count=count_tokens_fn(merged_text),
            fact_ids=fact_ids,
        ))

    return merged


def _group_segments_into_chunks(
        segments: list[_Segment],
        max_fact_to_end_tokens: int,
) -> list[list[_Segment]]:
    """
    Group segments into chunks where the token distance from the first fact
    to the end of the chunk is at most max_fact_to_end_tokens.

    Segments before the first fact in a chunk (preamble) are unlimited and
    don't count toward the budget.  This bounds the distance between any
    fact and its prompt while allowing chunks to carry more shared context
    and pack more facts.

    Rules:
    - Only start counting tokens once the first fact span is encountered.
    - Each chunk must contain at least one fact span.
    - Trailing factless segments are merged into the last chunk.
    """
    if not segments:
        return []

    chunks: list[list[_Segment]] = []
    current: list[_Segment] = []
    tokens_since_first_fact = 0
    current_has_fact = False

    for seg in segments:
        if current_has_fact and tokens_since_first_fact + seg.token_count > max_fact_to_end_tokens and current:
            chunks.append(current)
            current = []
            tokens_since_first_fact = 0
            current_has_fact = False

        current.append(seg)
        if current_has_fact or seg.fact_ids:
            tokens_since_first_fact += seg.token_count
        if seg.fact_ids:
            current_has_fact = True

    if current:
        chunks.append(current)

    return chunks


def _compute_buffer_text(
        next_chunk_segments: list[_Segment],
        max_buffer_tokens: int,
) -> str:
    """
    Extract the first whole segments from the next chunk up to max_buffer_tokens.

    Segments are already fact-boundary-safe, so taking whole segments guarantees
    we never split in the middle of a fact span.
    """
    if max_buffer_tokens <= 0 or not next_chunk_segments:
        return ""

    buffer_parts: list[str] = []
    buffer_tokens = 0

    for seg in next_chunk_segments:
        if buffer_tokens + seg.token_count > max_buffer_tokens and buffer_parts:
            break
        buffer_parts.append(seg.text)
        buffer_tokens += seg.token_count

    return ''.join(buffer_parts)


def split_document_into_chunk_samples(
        context_with_ids: str,
        facts_info: list[tuple[int, str, str]],
        max_fact_to_end_tokens: int,
        next_chunk_buffer_tokens: int,
        count_tokens_fn: Callable[[str], int],
) -> list[tuple[int, list[int], list[str]]]:
    """
    Split a document into chunks and produce per-chunk training data.

    For chunk i the training context is C_1 + ... + C_i + buffer_from_C_{i+1}.
    Only facts belonging to chunk C_i are included.

    Chunks are sized so that the distance from the first fact in a chunk to the
    end of the chunk is at most max_fact_to_end_tokens. Text before the first
    fact in a chunk is unlimited.

    Each chunk's context is always a prefix of context_with_ids, so we return
    the character end position instead of the full text. The caller can recover
    the text via context_with_ids[:char_end].

    Args:
        context_with_ids: Document with <FACT>N<FACT_ID>content</FACT> tags.
        facts_info: (fact_id, content, question) tuples from add_fact_ids_to_annotated_text.
        max_fact_to_end_tokens: Max tokens from the first fact in a chunk to the chunk end.
        next_chunk_buffer_tokens: Tokens to include from next chunk as context buffer (K).
        count_tokens_fn: Callable that returns token count for a string.

    Returns:
        List of (context_char_end, fact_ids, questions) per chunk that has questions.
        context_char_end is a character offset such that
        context_with_ids[:context_char_end] == chunk context.
    """
    fact_questions = {fid: q for fid, _, q, *_ in facts_info}

    segments = _segment_preserving_facts(context_with_ids, count_tokens_fn)
    chunks = _group_segments_into_chunks(segments, max_fact_to_end_tokens)

    if not chunks:
        return []

    results: list[tuple[int, list[int], list[str]]] = []
    accumulated_len = 0

    for i, chunk_segs in enumerate(chunks):
        chunk_text = ''.join(seg.text for seg in chunk_segs)
        accumulated_len += len(chunk_text)

        buffer = ""
        if i + 1 < len(chunks):
            buffer = _compute_buffer_text(chunks[i + 1], next_chunk_buffer_tokens)

        context_char_end = accumulated_len + len(buffer)

        chunk_fids: list[int] = []
        for seg in chunk_segs:
            chunk_fids.extend(seg.fact_ids)

        fids_with_q = [fid for fid in chunk_fids if fid in fact_questions]
        qs = [fact_questions[fid] for fid in fids_with_q]

        if fids_with_q:
            results.append((context_char_end, fids_with_q, qs))

    return results


def _char_end_to_token_end(
        char_end: int,
        token_starts: list[int],
) -> int:
    """Map a character end position to the corresponding token end index.

    Returns the number of tokens whose start position is < char_end,
    i.e. every token that contains at least one character from the chunk.
    """
    return bisect.bisect_left(token_starts, char_end)


def apply_document_chunking(
        dataset: Dataset,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        max_fact_to_end_tokens: int,
        next_chunk_buffer_tokens: int,
        enable_logging: bool = False,
        num_proc: int | None = None,
) -> Dataset:
    """
    Split documents into chunks for reduced fact-to-prompt position distance.

    Transforms the compact dataset (one row per document) into a chunked dataset
    (one row per chunk) with columns:
        id, context_with_ids (full doc text), fact_ids, questions,
        _original_doc_idx (row index in input dataset for dedup),
        chunk_token_end (token boundary for this chunk, -1 = full doc).

    Each document is tokenized only once (for offset mapping). The actual token
    arrays are NOT stored per chunk — only the boundary index. Downstream code
    (PreTokenizedQGDataset) deduplicates by _original_doc_idx, tokenizes each
    unique document once, and slices at chunk_token_end during __getitem__.
    Boundary tokens that straddle the split point are included in full.

    max_fact_to_end_tokens bounds the token distance from the first fact in a
    chunk to the end of the chunk (i.e. the max distance between a fact and its prompt).
    """

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    def chunk_doc(batch: dict[str, list], indices: list[int]) -> dict[str, list]:
        original_idx = indices[0]
        sample_id = batch['id'][0]
        context = batch['context_with_ids'][0]
        fact_ids = batch['fact_ids'][0]
        questions = batch['questions'][0]
        answers = batch['answers'][0] if 'answers' in batch else [None] * len(fact_ids)

        facts_info = [(fid, "", q) for fid, q in zip(fact_ids, questions)]

        chunk_samples = split_document_into_chunk_samples(
            context_with_ids=context,
            facts_info=facts_info,
            max_fact_to_end_tokens=max_fact_to_end_tokens,
            next_chunk_buffer_tokens=next_chunk_buffer_tokens,
            count_tokens_fn=count_tokens,
        )

        if not chunk_samples:
            return {
                'id': [sample_id],
                'context_with_ids': [context],
                'fact_ids': [fact_ids],
                'questions': [questions],
                'answers': [answers],
                '_original_doc_idx': [original_idx],
                'chunk_token_end': [-1],
            }

        # Tokenize the full document once with offset mapping
        encoding = tokenizer(context, add_special_tokens=False, return_offsets_mapping=True)
        token_starts = [s for s, _e in encoding["offset_mapping"]]

        # Build a mapping from fact_id to answer for lookup
        fid_to_answer = {fid: a for fid, a in zip(fact_ids, answers)}

        out_ids, out_ctx, out_fids, out_qs, out_ans = [], [], [], [], []
        out_orig_idx, out_token_end = [], []

        for i, (char_end, fids, qs) in enumerate(chunk_samples):
            token_end = _char_end_to_token_end(char_end, token_starts)

            out_ids.append(f"{sample_id}_chunk{i}")
            out_ctx.append(context)
            out_fids.append(fids)
            out_qs.append(qs)
            out_ans.append([fid_to_answer.get(fid) for fid in fids])
            out_orig_idx.append(original_idx)
            out_token_end.append(token_end)

        return {
            'id': out_ids,
            'context_with_ids': out_ctx,
            'fact_ids': out_fids,
            'questions': out_qs,
            'answers': out_ans,
            '_original_doc_idx': out_orig_idx,
            'chunk_token_end': out_token_end,
        }

    original_doc_count = len(dataset)

    result = dataset.map(
        chunk_doc,
        batched=True,
        batch_size=1,
        remove_columns=dataset.column_names,
        num_proc=num_proc,
        with_indices=True,
        desc="Splitting documents into chunks",
    )

    if enable_logging:
        total_questions = sum(len(qs) for qs in result['questions'])
        logger.info(
            f"Document chunking: {original_doc_count} docs -> {len(result)} chunk samples, "
            f"{total_questions} total questions"
        )

    return result
