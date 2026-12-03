"""Shared embedding extraction for LMLM index building and large-scale embedding.

Provides two main functions:
- extract_asker_embeddings: Extract question embeddings using a sentence-transformer.
- extract_retriever_embeddings: Extract fact embeddings using an LMLM-retriever model
  (keys on ``<FACT>`` hidden states over document context).

All functions take sample IDs and annotated texts, and return embeddings + typed
entry objects that can be either saved to disk or used to build an index.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np
import pysbd
import torch
from loguru import logger
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from annotation.common import extract_annotations, FACT_OPEN_TAG_PATTERN, FACT_TAG_PATTERN
from lmlm.index.asker_index import AskerIndexEntry
from lmlm.index.retriever_index import RetrieverIndexEntry
from lmlm.colmlm.tokenizer_utils import parse_annotated_text

if TYPE_CHECKING:
    from lmlm.colmlm.checkpoint import RetrieverCheckpoint

# ---------------------------------------------------------------------------
# Document chunking for retriever (sliding window over long documents)
# ---------------------------------------------------------------------------

_FACT_CLOSE_TAG = "</FACT>"


@dataclass
class _AnnotatedSegment:
    """A sentence-level text unit that never splits a fact span."""
    text: str
    token_count: int
    fact_count: int


def _segment_annotated_text(
        annotated_text: str,
        count_tokens_fn: Callable[[str], int],
) -> list[_AnnotatedSegment]:
    """Segment annotated text into sentence-level units, merging those that split fact spans.

    Uses pysbd for sentence segmentation.  Tracks ``<FACT …>`` / ``</FACT>``
    nesting depth so that sentences falling inside a fact span are merged with
    the preceding sentence.
    """
    segmenter = pysbd.Segmenter(language="en", clean=False)
    raw_segments = segmenter.segment(annotated_text)

    merged: list[_AnnotatedSegment] = []
    current_parts: list[str] = []
    depth = 0

    for seg in raw_segments:
        current_parts.append(seg)
        depth += len(FACT_OPEN_TAG_PATTERN.findall(seg)) - seg.count(_FACT_CLOSE_TAG)
        if depth <= 0:
            merged_text = ''.join(current_parts)
            fact_count = len(FACT_TAG_PATTERN.findall(merged_text))
            merged.append(_AnnotatedSegment(
                text=merged_text,
                token_count=count_tokens_fn(merged_text),
                fact_count=fact_count,
            ))
            current_parts = []
            depth = 0

    if current_parts:
        merged_text = ''.join(current_parts)
        fact_count = len(FACT_TAG_PATTERN.findall(merged_text))
        merged.append(_AnnotatedSegment(
            text=merged_text,
            token_count=count_tokens_fn(merged_text),
            fact_count=fact_count,
        ))

    return merged


def _merge_segments_to_target_size(
        segments: list[_AnnotatedSegment],
        target_tokens: int,
) -> list[_AnnotatedSegment]:
    """Merge consecutive small segments until each reaches approximately *target_tokens*."""
    if not segments:
        return []

    result: list[_AnnotatedSegment] = []
    parts: list[str] = []
    tokens = 0
    facts = 0

    for seg in segments:
        if tokens + seg.token_count > target_tokens and parts:
            result.append(_AnnotatedSegment(
                text=''.join(parts), token_count=tokens, fact_count=facts,
            ))
            parts, tokens, facts = [], 0, 0
        parts.append(seg.text)
        tokens += seg.token_count
        facts += seg.fact_count

    if parts:
        result.append(_AnnotatedSegment(
            text=''.join(parts), token_count=tokens, fact_count=facts,
        ))

    return result


def _create_chunks_with_overlap(
        segments: list[_AnnotatedSegment],
        max_tokens: int,
) -> list[tuple[str, int]]:
    """Create chunks from segments with sliding-window overlap.

    Greedily packs segments into chunks whose total token count stays below
    *max_tokens*.  For every chunk after the first, the last segment of the
    preceding chunk is prepended as context-only (its facts are not indexed).

    Returns a list of *(chunk_text, context_only_fact_count)* tuples.
    """
    if not segments:
        return []

    chunks: list[tuple[str, int]] = []
    i = 0
    prev_last_seg: _AnnotatedSegment | None = None

    while i < len(segments):
        chunk_segs: list[_AnnotatedSegment] = []
        chunk_tokens = 0
        context_only_facts = 0

        if prev_last_seg is not None:
            chunk_segs.append(prev_last_seg)
            chunk_tokens += prev_last_seg.token_count
            context_only_facts = prev_last_seg.fact_count

        added_new = False
        while i < len(segments):
            seg = segments[i]
            if chunk_tokens + seg.token_count > max_tokens and added_new:
                break
            chunk_segs.append(seg)
            chunk_tokens += seg.token_count
            added_new = True
            i += 1

        prev_last_seg = segments[i - 1]

        chunk_text = ''.join(s.text for s in chunk_segs)
        chunks.append((chunk_text, context_only_facts))

    return chunks


def expand_documents_for_retriever(
        sample_ids: list[str],
        annotated_texts: list[str],
        tokenizer,
        max_seq_length: int,
        num_proc: int | None,
) -> dict[str, list]:
    """Expand long documents into overlapping chunks using ``datasets.map``.

    Short documents (≤ *max_seq_length* tokens) pass through unchanged.
    Long documents are split into segments of ~1/4 *max_seq_length*, then
    merged into chunks of < *max_seq_length* with sliding-window overlap.

    Returns a dict with keys: ``sample_id``, ``original_sample_id``,
    ``annotated_text``, ``context_only_fact_count``, ``fact_offset``.
    """
    from datasets import Dataset as HFDataset

    ds = HFDataset.from_dict({
        "sample_id": sample_ids,
        "annotated_text": annotated_texts,
    })

    segment_target = max_seq_length // 4

    def expand_row(batch: dict[str, list]) -> dict[str, list]:
        sample_id = batch["sample_id"][0]
        annotated_text = batch["annotated_text"][0]

        out: dict[str, list] = {
            "sample_id": [], "original_sample_id": [], "annotated_text": [],
            "context_only_fact_count": [], "fact_offset": [],
        }

        if not annotated_text:
            return out

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        total_tokens = count_tokens(annotated_text)

        if total_tokens <= max_seq_length:
            out["sample_id"].append(sample_id)
            out["original_sample_id"].append(sample_id)
            out["annotated_text"].append(annotated_text)
            out["context_only_fact_count"].append(0)
            out["fact_offset"].append(0)
            return out

        fine_segments = _segment_annotated_text(annotated_text, count_tokens)
        segments = _merge_segments_to_target_size(fine_segments, segment_target)
        chunks = _create_chunks_with_overlap(segments, max_seq_length)

        if len(chunks) == 1:
            out["sample_id"].append(sample_id)
            out["original_sample_id"].append(sample_id)
            out["annotated_text"].append(chunks[0][0])
            out["context_only_fact_count"].append(0)
            out["fact_offset"].append(0)
            return out

        fact_offset = 0
        for chunk_idx, (chunk_text, ctx_facts) in enumerate(chunks):
            total_facts = len(FACT_TAG_PATTERN.findall(chunk_text))
            new_facts = total_facts - ctx_facts

            out["sample_id"].append(f"{sample_id}_chunk{chunk_idx}")
            out["original_sample_id"].append(sample_id)
            out["annotated_text"].append(chunk_text)
            out["context_only_fact_count"].append(ctx_facts)
            out["fact_offset"].append(fact_offset)

            fact_offset += new_facts

        return out

    effective_num_proc = num_proc if num_proc and num_proc > 1 else None
    expanded = ds.map(
        expand_row,
        batched=True,
        batch_size=1,
        remove_columns=ds.column_names,
        num_proc=effective_num_proc,
        desc="Expanding long documents into chunks",
    )

    logger.info(
        f"Document expansion: {len(ds)} documents -> {len(expanded)} chunks"
    )

    return expanded


# ---------------------------------------------------------------------------
# Retriever dataset (module-level for multiprocessing pickling)
# ---------------------------------------------------------------------------

class RetrieverDataset(Dataset):
    """PyTorch Dataset that tokenizes annotated texts for retriever embedding."""

    def __init__(
            self,
            sample_ids: list[str],
            original_sample_ids: list[str],
            annotated_texts: list[str],
            tokenizer,
            fact_start_token_id: int,
            max_seq_length: int,
            context_only_fact_counts: list[int],
            fact_offsets: list[int],
    ):
        self.sample_ids = sample_ids
        self.original_sample_ids = original_sample_ids
        self.annotated_texts = annotated_texts
        self.tokenizer = tokenizer
        self.fact_start_token_id = fact_start_token_id
        self.max_seq_length = max_seq_length
        self.context_only_fact_counts = context_only_fact_counts
        self.fact_offsets = fact_offsets

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Optional[dict]:
        annotated_text = self.annotated_texts[idx]
        if not annotated_text:
            return None

        parsed = parse_annotated_text(annotated_text)
        encoding = self.tokenizer(
            parsed.clean_text_with_fact_tokens,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            return_attention_mask=True,
        )
        input_ids = encoding["input_ids"]
        fact_positions = [i for i, tid in enumerate(input_ids) if tid == self.fact_start_token_id]
        if not fact_positions:
            return None

        return {
            "sample_id": self.sample_ids[idx],
            "original_sample_id": self.original_sample_ids[idx],
            "parsed": parsed,
            "input_ids": input_ids,
            "attention_mask": encoding["attention_mask"],
            "fact_positions": fact_positions,
            "context_only_fact_count": self.context_only_fact_counts[idx],
            "fact_offset": self.fact_offsets[idx],
        }


def collate_retriever_batch(items: list[Optional[dict]], pad_token_id: int) -> Optional[dict]:
    """Collate function for RetrieverDataset batches."""
    items = [item for item in items if item is not None]
    if not items:
        return None

    max_len = max(len(item["input_ids"]) for item in items)
    padded_ids = [item["input_ids"] + [pad_token_id] * (max_len - len(item["input_ids"])) for item in items]
    padded_mask = [item["attention_mask"] + [0] * (max_len - len(item["attention_mask"])) for item in items]

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long),
        "attention_mask": torch.tensor(padded_mask, dtype=torch.long),
        "sample_ids": [item["sample_id"] for item in items],
        "original_sample_ids": [item["original_sample_id"] for item in items],
        "parsed_list": [item["parsed"] for item in items],
        "fact_positions_list": [item["fact_positions"] for item in items],
        "context_only_fact_counts": [item["context_only_fact_count"] for item in items],
        "fact_offsets": [item["fact_offset"] for item in items],
    }


# ---------------------------------------------------------------------------
# Asker: parallel entry extraction
# ---------------------------------------------------------------------------

def extract_asker_entries_from_row(
        args: tuple[str, str],
) -> tuple[list[AskerIndexEntry], int]:
    """Extract AskerIndexEntry objects from a single annotated text row.

    Returns (entries, skipped_count).
    """
    sample_id, annotated_text = args
    annotations, _stripped = extract_annotations(annotated_text)
    entries: list[AskerIndexEntry] = []
    skipped = 0
    for fact_idx, ann in enumerate(annotations):
        if ann.annotation_question is None:
            skipped += 1
            continue
        entries.append(AskerIndexEntry(
            id=f"{sample_id}_fact{fact_idx}",
            question=ann.annotation_question,
            fact_span=ann.annotated_text,
            metadata={"sample_id": sample_id, "fact_idx": fact_idx},
        ))
    return entries, skipped


# ---------------------------------------------------------------------------
# Top-level embedding extraction functions
# ---------------------------------------------------------------------------

def extract_asker_embeddings(
        sample_ids: list[str],
        annotated_texts: list[str],
        encoder,
        encoder_batch_size: int = 256,
        num_workers: int = 4,
) -> tuple[np.ndarray, list[AskerIndexEntry]]:
    """Extract asker embeddings: questions encoded with a sentence-transformer.

    Extracts question/fact-span entries from annotated texts in parallel,
    then encodes all questions into vectors with the given encoder.

    Args:
        sample_ids: One ID per sample.
        annotated_texts: Corresponding annotated texts (may contain empty strings).
        encoder: A loaded SentenceTransformer instance.
        encoder_batch_size: Batch size for sentence-transformer encoding.
        num_workers: Number of processes for parallel entry extraction.

    Returns:
        Tuple of (vectors [N, D], entries) where *vectors* are the encoded
        question embeddings and *entries* are AskerIndexEntry objects with
        id, question, fact_span, and metadata fields.
    """
    inputs = [(sid, text) for sid, text in zip(sample_ids, annotated_texts) if text]

    all_entries: list[AskerIndexEntry] = []
    total_skipped = 0

    if num_workers > 1:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            for entries, skipped in tqdm(
                    pool.map(extract_asker_entries_from_row, inputs, chunksize=256),
                    total=len(inputs),
                    desc="Extracting asker entries",
            ):
                all_entries.extend(entries)
                total_skipped += skipped
    else:
        for inp in tqdm(inputs, desc="Extracting asker entries"):
            entries, skipped = extract_asker_entries_from_row(inp)
            all_entries.extend(entries)
            total_skipped += skipped

    logger.info(f"Extracted {len(all_entries)} asker entries ({total_skipped} skipped, no question)")

    if not all_entries:
        return np.empty((0, 0), dtype=np.float32), []

    questions = [e.question for e in all_entries]
    vectors = encoder.encode(
        questions,
        batch_size=encoder_batch_size,
        show_progress_bar=len(questions) > 1000,
        normalize_embeddings=False,
    )

    return vectors, all_entries


def extract_retriever_embeddings(
        sample_ids: list[str],
        annotated_texts: list[str],
        ckpt: RetrieverCheckpoint,
        max_seq_length: int,
        batch_size: int,
        num_workers: int,
) -> list[RetrieverIndexEntry]:
    """Extract retriever embeddings: hidden states at <FACT> token positions.

    Expands long documents into overlapping chunks, runs the LMLM-retriever
    forward pass, extracts the hidden state at each
    <FACT> position, and returns typed entries with pre-computed vectors.

    Args:
        sample_ids: One ID per sample.
        annotated_texts: Corresponding annotated texts (may contain empty strings).
        ckpt: A loaded RetrieverCheckpoint (model, tokenizer, token_ids).
        max_seq_length: Maximum sequence length for the model.
        batch_size: Batch size for the forward pass.
        num_workers: Number of DataLoader workers for parallel tokenization.

    Returns:
        List of RetrieverIndexEntry, each with a pre-computed vector (float32 numpy).
    """
    device = next(ckpt.model.parameters()).device

    # Expand long documents into overlapping chunks
    expanded = expand_documents_for_retriever(
        sample_ids=sample_ids,
        annotated_texts=annotated_texts,
        tokenizer=ckpt.tokenizer,
        max_seq_length=max_seq_length,
        num_proc=num_workers,
    )

    if len(expanded) == 0:
        return []

    # Build DataLoader
    pad_token_id = ckpt.tokenizer.pad_token_id or ckpt.tokenizer.eos_token_id
    dataset = RetrieverDataset(
        sample_ids=expanded["sample_id"],
        original_sample_ids=expanded["original_sample_id"],
        annotated_texts=expanded["annotated_text"],
        tokenizer=ckpt.tokenizer,
        fact_start_token_id=ckpt.token_ids.fact_start,
        max_seq_length=max_seq_length,
        context_only_fact_counts=expanded["context_only_fact_count"],
        fact_offsets=expanded["fact_offset"],
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(collate_retriever_batch, pad_token_id=pad_token_id),
        pin_memory=(device.type == "cuda"),
    )

    # Extract fact embeddings
    entries: list[RetrieverIndexEntry] = []

    for batch in tqdm(loader, desc="Extracting fact embeddings"):
        if batch is None:
            continue

        input_ids_t = batch["input_ids"].to(device, non_blocking=True)
        attention_mask_t = batch["attention_mask"].to(device, non_blocking=True)

        with torch.no_grad():
            outputs = ckpt.model(
                input_ids=input_ids_t,
                attention_mask=attention_mask_t,
                output_hidden_states=True,
            )
            last_hidden = outputs.hidden_states[-1]  # [B, L, D]

            for sample_idx, (original_sample_id, parsed, fact_positions, ctx_fact_count, fact_offset) in enumerate(zip(
                    batch["original_sample_ids"], batch["parsed_list"], batch["fact_positions_list"],
                    batch["context_only_fact_counts"], batch["fact_offsets"],
            )):
                for local_fact_idx, pos in enumerate(fact_positions):
                    if local_fact_idx < ctx_fact_count:
                        continue
                    if local_fact_idx >= len(parsed.facts):
                        break

                    global_fact_idx = fact_offset + (local_fact_idx - ctx_fact_count)
                    hidden_state = last_hidden[sample_idx, pos, :]  # [D]

                    vector = hidden_state.float().cpu().numpy()

                    entries.append(RetrieverIndexEntry(
                        id=f"{original_sample_id}_fact{global_fact_idx}",
                        vector=vector,
                        fact_span=parsed.facts[local_fact_idx].span_text,
                        metadata={"sample_id": original_sample_id, "fact_idx": global_fact_idx},
                    ))

    logger.info(f"Extracted {len(entries)} retriever embeddings")
    return entries
