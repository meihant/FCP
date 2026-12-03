"""Streaming dataset, packing, and data collator for LMLM retriever pretraining.

Handles loading sharded JSONL data in streaming mode, tokenizing annotated text,
BFD sequence packing (contexts + associated questions), and collating batches with
text and questions.

Architecture:
  LMLMRetrieverStreamingDataset  – extends BaseStreamingDataset; yields flat dicts.
  pack_lmlm_dataset              – BFD packing for contexts + their questions.
  LMLMDataCollator               – collates into padded or padding-free tensors.
"""

import math
from collections import defaultdict, deque
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.types
import torch
from datasets import IterableDataset as HFIterableDataset
from trl.data_utils import _SegmentTree

from lmlm.dataset_base import BaseStreamingDataset
from lmlm.colmlm.tokenizer_utils import (
    tokenize_sample,
)

# Position sentinel for PyArrow schema inference in fact-less samples.
# Must exceed any realistic max_seq_length so that packing (pos >= ctx_len)
# and the padded collator (fact_pos >= max_text_len) filter it out.
_PYARROW_SENTINEL_POS = 2**30


# ---------------------------------------------------------------------------
# Mask names for the context — used by the collator and trainer
# ---------------------------------------------------------------------------

CONTEXT_MASK_NAMES = [
    "fact_start_label_mask", "answer_content_mask", "rest_mask",
]


class LMLMRetrieverStreamingDataset(BaseStreamingDataset):
    """Streaming dataset for LMLM retriever pretraining from sharded JSONL files.

    Extends :class:`BaseStreamingDataset` and adds LMLM-retriever-specific
    tokenization logic including question tokenization.

    Each yielded sample is a flat dict with all the fields needed for packing
    or direct collation (truncation is applied here, not in the collator).
    """

    def __init__(
            self,
            *,
            fact_start_id: int,
            fact_end_id: int,
            fact_q_id: int,
            max_question_length: int,
            mask_question_prefix: bool = False,
            question_prompt_template: Optional[str] = None,
            **kwargs,
    ):
        super().__init__(**kwargs)
        self.fact_start_id = fact_start_id
        self.fact_end_id = fact_end_id
        self.fact_q_id = fact_q_id
        self.max_question_length = max_question_length
        self.mask_question_prefix = mask_question_prefix
        self.question_prompt_template = question_prompt_template

    # ------------------------------------------------------------------
    # Sample processing (implements abstract method from BaseStreamingDataset)
    # ------------------------------------------------------------------

    def _process_raw_sample(self, raw_sample: dict) -> dict | None:
        """Tokenize a single raw sample.

        Called via the base class iteration path (``_process_shards``) or from
        ``as_hf_iterable_dataset_in_memory`` which processes samples
        individually without shard context.

        Returns a flat dict with all fields needed by the collator, or None
        if the sample should be skipped.  Truncation to max_seq_length is
        applied here so the collator does not need to handle it.
        """
        annotated_text = raw_sample.get(self.annotated_text_column)
        if annotated_text is None:
            return None

        sample_id = str(raw_sample.get(self.id_column, ""))

        tokenized = tokenize_sample(
            annotated_text=annotated_text,
            sample_id=sample_id,
            tokenizer=self.tokenizer,
            fact_start_id=self.fact_start_id,
            fact_end_id=self.fact_end_id,
            fact_q_id=self.fact_q_id,
            max_seq_length=self.max_seq_length,
            max_question_length=self.max_question_length,
            mask_question_prefix=self.mask_question_prefix,
            question_prompt_template=self.question_prompt_template,
        )

        if tokenized is None:
            return None

        # Truncate to max_seq_length and remove facts that were truncated out.
        # Samples with zero surviving facts are still yielded — NTP loss trains on
        # their tokens and the contrastive loss naturally skips them.
        max_len = self.max_seq_length
        input_ids = tokenized.input_ids[:max_len]
        seq_len = len(input_ids)

        kept_facts = [i for i, pos in enumerate(tokenized.fact_positions) if pos < seq_len]
        fact_positions = [tokenized.fact_positions[i] for i in kept_facts]

        # Collect questions for surviving facts
        question_input_ids: list[list[int]] = []
        question_attention_masks: list[list[int]] = []
        question_fact_q_positions: list[int] = []
        fact_to_question_idx: list[int] = []

        q_idx = 0
        for fact_local_idx in kept_facts:
            # Positive question
            if (
                    fact_local_idx < len(tokenized.question_input_ids)
                    and len(tokenized.question_input_ids[fact_local_idx]) > 0
            ):
                question_input_ids.append(tokenized.question_input_ids[fact_local_idx])
                question_attention_masks.append(tokenized.question_attention_masks[fact_local_idx])
                question_fact_q_positions.append(tokenized.question_fact_q_positions[fact_local_idx])
                fact_to_question_idx.append(q_idx)
                q_idx += 1
            else:
                fact_to_question_idx.append(-1)

        # Sentinel-entry trick for PyArrow schema inference.  Fact-less samples
        # need at least one typed element per list column to prevent the batch
        # being inferred as list<null>.  A sentinel position far beyond any
        # valid sequence length is filtered out during packing (pos >= ctx_len)
        # and in the padded collator (fact_pos >= max_text_len), so no dummy
        # fact embedding ever reaches the trainer.  The accompanying dummy
        # question ([[0]]) does survive as an orphan negative — one extra
        # near-random column in the forward similarity matrix — but the cost
        # is negligible (~log(N+1)/log(N) overhead).
        if not fact_positions:
            fact_positions = [_PYARROW_SENTINEL_POS]
            fact_to_question_idx = [-1]

        if not question_input_ids:
            question_input_ids = [[0]]
            question_attention_masks = [[0]]
            question_fact_q_positions = [0]

        result = {
            "input_ids": input_ids,
            "labels": tokenized.labels[:seq_len],
            "fact_start_label_mask": tokenized.fact_start_label_mask[:seq_len],
            "answer_content_mask": tokenized.answer_content_mask[:seq_len],
            "rest_mask": tokenized.rest_mask[:seq_len],
            # Per-sample fact info (variable-length lists, handled by collator)
            "fact_positions": fact_positions,
            "fact_to_question_idx": fact_to_question_idx,
            # Questions (flat lists for this sample)
            "question_input_ids": question_input_ids,
            "question_attention_masks": question_attention_masks,
            "question_fact_q_positions": question_fact_q_positions,
        }

        if self.debug:
            result["debug_id"] = self._make_debug_id_sequence(raw_sample, seq_len)

        return result


# ---------------------------------------------------------------------------
# BFD Packing for LMLM Retriever
# ---------------------------------------------------------------------------

def pack_lmlm_dataset(
        dataset: HFIterableDataset,
        max_seq_length: int,
        **map_kwargs,
) -> HFIterableDataset:
    """Pack an LMLM retriever dataset using Best-Fit Decreasing (BFD) bin packing.

    Adapts TRL's ``pack_dataset`` / ``_pack_bfd`` approach: uses
    ``dataset.map(batched=True)`` with a custom packing function that operates
    on batches of samples (dict-of-lists). The BFD algorithm packs contexts
    by length into bins of ``max_seq_length``, and simultaneously packs the
    associated questions alongside them.

    Packed samples contain:
      - Concatenated context fields with ``seq_lengths`` for document boundaries.
      - Concatenated question fields with ``question_seq_lengths``.
      - Updated fact positions and mappings with offsets.

    Args:
        dataset: HuggingFace IterableDataset yielding flat sample dicts.
        max_seq_length: Maximum packed context sequence length.

    Returns:
        HuggingFace IterableDataset yielding packed sample dicts.
    """
    dataset = dataset.with_format("arrow")
    dataset = dataset.map(
        _pack_bfd_lmlm,
        batched=True,
        fn_kwargs={"max_seq_length": max_seq_length},
        **map_kwargs,
    )
    dataset = dataset.with_format(None)
    return dataset


def _pack_bfd_lmlm(
        examples: pa.Table,
        max_seq_length: int,
) -> pa.Table:
    """BFD bin packing for a batch of LMLM retriever samples.

    Adapts TRL's ``_pack_bfd`` algorithm (segment-tree best-fit decreasing)
    to the LMLM retriever column layout. Context columns (``input_ids``,
    ``labels``, masks) are packed using pyarrow offset manipulation matching
    TRL exactly. LMLM-specific columns (questions, fact metadata) are merged
    per bin via :func:`_merge_lmlm_columns_into_packed`.
    """
    # --- Identify and prepare context columns (matching TRL) ---
    context_col_names = ["input_ids", "labels"] + list(CONTEXT_MASK_NAMES)
    lmlm_col_names = [n for n in examples.column_names if n not in context_col_names]

    columns = []
    list_column_idx = None
    for idx, column in enumerate(examples.columns):
        if isinstance(column, pa.ChunkedArray):
            column = column.combine_chunks()
        name = examples.column_names[idx]
        if name in context_col_names:
            if not (pyarrow.types.is_list(column.type) or pyarrow.types.is_large_list(column.type)):
                raise TypeError(f"Context column '{name}' must be list-like.")
            if list_column_idx is None:
                list_column_idx = idx
        columns.append(column)

    assert list_column_idx is not None
    list_column = columns[list_column_idx]
    offsets = np.asarray(list_column.offsets)
    values = list_column.values

    # --- Fragment / clamp (requeue_truncated_sequences=False, matching TRL) ---
    frag_lengths: list[int] = []
    frag_info: list[tuple[int, int, int]] = []  # (row_idx, split_start, frag_len)
    for row_idx, (row_start, row_end) in enumerate(zip(offsets[:-1], offsets[1:], strict=False)):
        length = row_end - row_start
        frag_len = min(max_seq_length, length)
        frag_lengths.append(frag_len)
        frag_info.append((row_idx, 0, frag_len))

    # Rebuild context columns with clamped fragments
    offsets_type = list_column.offsets.type
    new_offsets = np.empty(len(frag_lengths) + 1, dtype=offsets_type.to_pandas_dtype())
    new_offsets[0] = 0
    new_offsets[1:] = np.cumsum(frag_lengths, dtype=offsets_type.to_pandas_dtype())
    new_offsets_array = pa.array(new_offsets, type=offsets_type)

    for idx, column in enumerate(columns):
        name = examples.column_names[idx]
        if name not in context_col_names:
            continue
        col_offsets = np.asarray(column.offsets)
        col_values = column.values
        slices = [
            col_values.slice(int(col_offsets[row_idx]) + split_start, frag_len)
            for row_idx, split_start, frag_len in frag_info
        ]
        new_values = pa.concat_arrays(slices)
        columns[idx] = type(column).from_arrays(new_offsets_array, new_values)

    # Build context table with seq_lengths for sorting (matching TRL)
    ctx_arrays = [columns[examples.column_names.index(n)] for n in context_col_names]
    ctx_table = pa.Table.from_arrays(ctx_arrays, names=context_col_names)
    ids = np.arange(len(ctx_table))
    lengths = pc.list_value_length(ctx_table["input_ids"]).combine_chunks()
    ctx_table = ctx_table.append_column("seq_lengths", lengths)
    lengths = pc.make_struct(lengths, ids)
    lengths = lengths.sort("descending", by=0)

    # --- Greedy BFD binning using a segment tree (matching TRL exactly) ---
    segment_tree = _SegmentTree(max_seq_length)
    segment_tree.add(max_seq_length)  # the max bin is always available
    space_to_bin = defaultdict(deque)

    # Bin is represented as a dict (of example ids and sum of their lengths) to allow in-place updates
    bins: list[dict] = []
    for length, idx in zip(lengths.field(0).to_numpy(), lengths.field(1).to_numpy(), strict=True):
        space = segment_tree.search(length)

        if space < max_seq_length:
            # Use existing bin with exactly this amount of space
            bin = space_to_bin[space].popleft()
        else:
            # Create a new bin
            bin = {"ids": [], "length": 0}
            bins.append(bin)

        bin["ids"].append(idx)
        bin["length"] += length
        if space < max_seq_length and not space_to_bin[space]:
            segment_tree.remove(space)

        space = space - length
        space_to_bin[space].append(bin)
        if space > 0:
            segment_tree.add(space)

    # --- Reorder and merge context columns (matching TRL exactly) ---
    ctx_table = pc.take(ctx_table, [id_ for bin in bins for id_ in bin["ids"]])
    bin_offsets = np.cumsum([0] + [bin["length"] for bin in bins])

    assert all(
        column.num_chunks == 1 for column in ctx_table.columns
    )  # `pc.take` returns a ChunkedArray with a single chunk

    reordered_lengths = ctx_table["seq_lengths"].chunks[0]
    ctx_table = ctx_table.drop_columns("seq_lengths")
    seq_lengths = pa.ListArray.from_arrays(
        np.cumsum([0] + [len(bin["ids"]) for bin in bins], dtype=np.int32),
        reordered_lengths,
    )

    merged_ctx_columns = []
    for column in ctx_table.columns:
        column = column.chunks[0]
        if pa.types.is_list(column.type) or pa.types.is_large_list(column.type):
            dtype = column.offsets.type.to_pandas_dtype()
            column = type(column).from_arrays(bin_offsets.astype(dtype), column.values)
        merged_ctx_columns.append(column)

    # --- Merge LMLM-specific columns (custom per-bin logic) ---
    lmlm_data = {}
    for name in lmlm_col_names:
        pylist = examples[name].to_pylist()
        lmlm_data[name] = [v if v is not None else [] for v in pylist]

    # Check if debug_id is present in any sample
    has_debug_id = "debug_id" in lmlm_data

    packed_lmlm: dict[str, list] = {k: [] for k in [
        "fact_positions", "fact_to_question_idx",
        "question_input_ids", "question_attention_masks", "question_fact_q_positions",
        "question_seq_lengths",
    ]}
    if has_debug_id:
        packed_lmlm["debug_id"] = []

    for bin in bins:
        samples = [{name: lmlm_data[name][i] for name in lmlm_col_names} for i in bin["ids"]]
        ctx_lengths = [frag_lengths[i] for i in bin["ids"]]
        merged = _merge_lmlm_columns_into_packed(samples, ctx_lengths)
        for k, v in merged.items():
            packed_lmlm[k].append(v)
        # Handle debug_id separately (concatenate from context columns)
        if has_debug_id:
            debug_ids_for_bin: list[int] = []
            for i, ctx_len in zip(bin["ids"], ctx_lengths):
                sample_debug_id = lmlm_data["debug_id"][i]
                debug_ids_for_bin.extend(sample_debug_id[:ctx_len])
            packed_lmlm["debug_id"].append(debug_ids_for_bin)

    _list_int64 = pa.list_(pa.int64())
    lmlm_arrays = [pa.array(packed_lmlm[k], type=_list_int64) for k in packed_lmlm]
    lmlm_names = list(packed_lmlm.keys())

    return pa.Table.from_arrays(
        merged_ctx_columns + [seq_lengths] + lmlm_arrays,
        names=ctx_table.column_names + ["seq_lengths"] + lmlm_names,
    )


def _merge_lmlm_columns_into_packed(samples: list[dict], ctx_lengths: list[int]) -> dict:
    """Merge LMLM-specific columns for samples within a single bin.

    Context columns are handled separately via pyarrow offset manipulation
    (matching TRL). This function only merges fact positions and question
    columns, adjusting offsets to account for context packing.

    Args:
        samples: List of sample dicts containing LMLM-specific column data.
        ctx_lengths: Truncated context length for each sample in the bin.
    """
    # Fact tracking across packed documents
    all_fact_positions: list[int] = []
    all_fact_to_question_idx: list[int] = []

    # Questions (concatenated flat)
    all_q_input_ids: list[int] = []
    all_q_fact_q_positions: list[int] = []
    question_seq_lengths: list[int] = []

    context_offset = 0
    q_count_offset = 0
    q_token_offset = 0

    for sample, ctx_len in zip(samples, ctx_lengths):
        # Adjust fact positions with context offset
        for pos in sample["fact_positions"]:
            if pos < ctx_len:
                all_fact_positions.append(pos + context_offset)

        # Adjust fact-to-question mapping with question count offset
        for fi, q_idx in enumerate(sample["fact_to_question_idx"]):
            fact_pos = sample["fact_positions"][fi] if fi < len(sample["fact_positions"]) else ctx_len
            if fact_pos >= ctx_len:
                continue
            if q_idx >= 0:
                all_fact_to_question_idx.append(q_idx + q_count_offset)
            else:
                all_fact_to_question_idx.append(-1)

        # Concatenate questions (flat, with seq_lengths tracking each question's length)
        for q_ids in sample["question_input_ids"]:
            all_q_input_ids.extend(q_ids)
            question_seq_lengths.append(len(q_ids))
        for qi, q_pos in enumerate(sample["question_fact_q_positions"]):
            q_len = len(sample["question_input_ids"][qi])
            all_q_fact_q_positions.append(q_pos + q_token_offset)
            q_token_offset += q_len

        context_offset += ctx_len
        q_count_offset += len(sample["question_input_ids"])

    return {
        "fact_positions": all_fact_positions,
        "fact_to_question_idx": all_fact_to_question_idx,
        # Questions (flat concatenated with seq_lengths)
        "question_input_ids": all_q_input_ids,
        "question_attention_masks": [],  # unused in packing mode
        "question_fact_q_positions": all_q_fact_q_positions,
        "question_seq_lengths": question_seq_lengths,
    }


# ---------------------------------------------------------------------------
# Data Collator
# ---------------------------------------------------------------------------

class LMLMDataCollator:
    """Collator for LMLM retriever training batches.

    Handles both padded (standard) and padding-free (packed) modes.

    In **padded** mode: pads text to the longest in the batch, pads questions,
    and builds index mappings for contrastive loss.

    In **padding-free** mode: concatenates all packed samples into a single
    flat sequence with ``position_ids`` for flash attention. Questions are
    still padded into [N_q, L_q] tensors.
    """

    def __init__(
            self,
            pad_token_id: int,
            max_seq_length: int,
            max_question_length: int,
            pad_to_multiple_of: Optional[int],
            padding_free: bool = False,
    ):
        self.pad_token_id = pad_token_id
        self.max_seq_length = max_seq_length
        self.max_question_length = max_question_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.padding_free = padding_free

    def __call__(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        if self.padding_free:
            return self._collate_padding_free(samples)
        return self._collate_padded(samples)

    # ------------------------------------------------------------------
    # Padded collation (standard mode)
    # ------------------------------------------------------------------

    def _collate_padded(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        max_text_len = max(len(s["input_ids"]) for s in samples)
        max_text_len = min(max_text_len, self.max_seq_length)
        if self.pad_to_multiple_of is not None:
            max_text_len = math.ceil(max_text_len / self.pad_to_multiple_of) * self.pad_to_multiple_of

        text_input_ids = []
        text_labels = []
        text_attention_mask = []
        text_masks: dict[str, list] = {name: [] for name in CONTEXT_MASK_NAMES}
        batch_debug_id: list[list[int]] | None = [] if "debug_id" in samples[0] else None

        # Fact position tracking: (batch_idx, position_in_sequence)
        fact_batch_indices: list[int] = []
        fact_seq_positions: list[int] = []
        fact_to_question_idx: list[int] = []

        # Questions
        all_question_ids: list[list[int]] = []
        all_question_masks: list[list[int]] = []
        all_question_fact_q_pos: list[int] = []

        q_offset = 0

        for batch_idx, sample in enumerate(samples):
            seq_len = len(sample["input_ids"])
            pad_len = max(max_text_len - seq_len, 0)
            trunc_len = min(seq_len, max_text_len)

            text_input_ids.append(sample["input_ids"][:trunc_len] + [self.pad_token_id] * pad_len)
            text_labels.append(sample["labels"][:trunc_len] + [-100] * pad_len)
            text_attention_mask.append([1] * trunc_len + [0] * pad_len)
            for name in CONTEXT_MASK_NAMES:
                text_masks[name].append(sample[name][:trunc_len] + [0] * pad_len)
            if batch_debug_id is not None:
                batch_debug_id.append(sample["debug_id"][:trunc_len] + [0] * pad_len)

            # Process facts for this sample
            sample_fact_positions = sample["fact_positions"]
            sample_f2q = sample["fact_to_question_idx"]

            for fi, fact_pos in enumerate(sample_fact_positions):
                if fact_pos >= max_text_len:
                    break  # Truncated out

                fact_batch_indices.append(batch_idx)
                fact_seq_positions.append(fact_pos)

                local_q_idx = sample_f2q[fi]
                if local_q_idx >= 0:
                    fact_to_question_idx.append(local_q_idx + q_offset)
                else:
                    fact_to_question_idx.append(-1)

            # Collect questions
            all_question_ids.extend(sample["question_input_ids"])
            all_question_masks.extend(sample["question_attention_masks"])
            all_question_fact_q_pos.extend(sample["question_fact_q_positions"])

            q_offset += len(sample["question_input_ids"])

        # === Build tensors ===
        result = {
            "input_ids": torch.tensor(text_input_ids, dtype=torch.long),
            "labels": torch.tensor(text_labels, dtype=torch.long),
            "attention_mask": torch.tensor(text_attention_mask, dtype=torch.long),
        }
        for name in CONTEXT_MASK_NAMES:
            result[name] = torch.tensor(text_masks[name], dtype=torch.bool)

        result["fact_batch_indices"] = torch.tensor(fact_batch_indices, dtype=torch.long)
        result["fact_seq_positions"] = torch.tensor(fact_seq_positions, dtype=torch.long)
        result["fact_to_question_idx"] = torch.tensor(fact_to_question_idx, dtype=torch.long)
        result["num_facts"] = torch.tensor(len(fact_batch_indices), dtype=torch.long)

        # Pad and add questions
        result.update(self._pad_question_tensors(
            all_question_ids, all_question_masks, all_question_fact_q_pos,
            prefix="question",
        ))

        if batch_debug_id is not None:
            result["debug_id"] = torch.tensor(batch_debug_id, dtype=torch.long)

        return result

    # ------------------------------------------------------------------
    # Padding-free collation (packed mode)
    # ------------------------------------------------------------------

    def _collate_padding_free(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        all_input_ids: list[int] = []
        all_labels: list[int] = []
        all_position_ids: list[int] = []
        all_masks: dict[str, list[int]] = {name: [] for name in CONTEXT_MASK_NAMES}
        all_debug_id: list[int] | None = [] if "debug_id" in samples[0] else None

        # Fact tracking across packed batch
        fact_seq_positions: list[int] = []
        fact_to_question_idx: list[int] = []

        # Questions (flat concatenated)
        all_q_input_ids: list[int] = []
        all_q_position_ids: list[int] = []
        all_q_fact_q_pos: list[int] = []

        global_offset = 0
        q_offset = 0
        q_token_offset = 0

        for sample in samples:
            all_input_ids.extend(sample["input_ids"])
            all_labels.extend(sample["labels"])
            for name in CONTEXT_MASK_NAMES:
                all_masks[name].extend(sample[name])
            if all_debug_id is not None:
                all_debug_id.extend(sample["debug_id"])

            # Build position_ids from seq_lengths (packed) or sample length
            if "seq_lengths" in sample:
                for length in sample["seq_lengths"]:
                    all_position_ids.extend(range(length))
            else:
                all_position_ids.extend(range(len(sample["input_ids"])))

            # Fact positions adjusted by global offset
            for pos in sample["fact_positions"]:
                fact_seq_positions.append(pos + global_offset)

            for q_idx in sample["fact_to_question_idx"]:
                if q_idx >= 0:
                    fact_to_question_idx.append(q_idx + q_offset)
                else:
                    fact_to_question_idx.append(-1)

            # Questions: concatenate flat and build position_ids from seq_lengths
            if "question_seq_lengths" in sample:
                all_q_input_ids.extend(sample["question_input_ids"])
                for q_len in sample["question_seq_lengths"]:
                    all_q_position_ids.extend(range(q_len))
                # Positions are already accumulated within the packed sample;
                # just add the cross-sample token offset
                for q_pos in sample["question_fact_q_positions"]:
                    all_q_fact_q_pos.append(q_pos + q_token_offset)
                q_token_offset += len(sample["question_input_ids"])
            else:
                for qi, q_ids in enumerate(sample["question_input_ids"]):
                    all_q_input_ids.extend(q_ids)
                    all_q_position_ids.extend(range(len(q_ids)))
                for qi, q_pos in enumerate(sample["question_fact_q_positions"]):
                    q_len = len(sample["question_input_ids"][qi])
                    all_q_fact_q_pos.append(q_pos + q_token_offset)
                    q_token_offset += q_len

            global_offset += len(sample["input_ids"])
            q_offset += len(sample.get("question_seq_lengths", sample["question_input_ids"]))

        # Build tensors — shape [1, total_tokens] for padding-free
        result = {
            "input_ids": torch.tensor([all_input_ids], dtype=torch.long),
            "labels": torch.tensor([all_labels], dtype=torch.long),
            "position_ids": torch.tensor([all_position_ids], dtype=torch.long),
        }
        for name in CONTEXT_MASK_NAMES:
            result[name] = torch.tensor([all_masks[name]], dtype=torch.bool)

        # Fact info — flat 1D
        result["fact_batch_indices"] = torch.zeros(len(fact_seq_positions), dtype=torch.long)
        result["fact_seq_positions"] = torch.tensor(fact_seq_positions, dtype=torch.long)
        result["fact_to_question_idx"] = torch.tensor(fact_to_question_idx, dtype=torch.long)
        result["num_facts"] = torch.tensor(len(fact_seq_positions), dtype=torch.long)

        # Questions — padding-free: [1, total_q_tokens] with position_ids
        if all_q_input_ids:
            result["question_input_ids"] = torch.tensor([all_q_input_ids], dtype=torch.long)
            result["question_position_ids"] = torch.tensor([all_q_position_ids], dtype=torch.long)
            result["question_fact_q_positions"] = torch.tensor(all_q_fact_q_pos, dtype=torch.long)
        else:
            result["question_input_ids"] = torch.zeros((0, 1), dtype=torch.long)
            result["question_position_ids"] = torch.zeros((0, 1), dtype=torch.long)
            result["question_fact_q_positions"] = torch.zeros(0, dtype=torch.long)

        if all_debug_id is not None:
            result["debug_id"] = torch.tensor([all_debug_id], dtype=torch.long)

        return result

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _pad_question_tensors(
            self,
            all_ids: list[list[int]],
            all_masks: list[list[int]],
            all_fact_q_pos: list[int],
            prefix: str,
    ) -> dict[str, torch.Tensor]:
        """Pad question sequences into tensors."""
        if all_ids:
            max_q_len = min(
                max(len(q) for q in all_ids), self.max_question_length
            )
            if self.pad_to_multiple_of is not None:
                max_q_len = math.ceil(max_q_len / self.pad_to_multiple_of) * self.pad_to_multiple_of
            padded_ids = []
            padded_masks = []
            for q_ids, q_mask in zip(all_ids, all_masks):
                pad_len = max_q_len - len(q_ids)
                padded_ids.append(q_ids[:max_q_len] + [self.pad_token_id] * max(pad_len, 0))
                padded_masks.append(q_mask[:max_q_len] + [0] * max(pad_len, 0))

            return {
                f"{prefix}_input_ids": torch.tensor(padded_ids, dtype=torch.long),
                f"{prefix}_attention_mask": torch.tensor(padded_masks, dtype=torch.long),
                f"{prefix}_fact_q_positions": torch.tensor(all_fact_q_pos, dtype=torch.long),
            }
        else:
            return {
                f"{prefix}_input_ids": torch.zeros((0, 1), dtype=torch.long),
                f"{prefix}_attention_mask": torch.zeros((0, 1), dtype=torch.long),
                f"{prefix}_fact_q_positions": torch.zeros(0, dtype=torch.long),
            }
