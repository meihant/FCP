"""Streaming dataset and data collator for LM Baseline training.

Reads sharded JSONL data in streaming mode, strips fact annotations to produce
plain text, tokenizes, and builds a per-token fact_span_mask so that loss can
be reported separately for fact-span tokens vs. the rest.

The fact span positions are determined via character offset mapping from the
tokenizer, following the same approach as the MLM annotator's
process_batch_for_token_classification.
"""

import math
from typing import Optional

import torch

from annotation.common import extract_annotations
from lmlm.dataset_base import BaseStreamingDataset


def _build_fact_span_mask(
        offsets: list[tuple[int, int]],
        spans: list[tuple[int, int]],
) -> list[bool]:
    """Build a boolean mask marking tokens that overlap with fact spans.

    Uses efficient cursor-based traversal since spans are non-overlapping and sorted.

    Args:
        offsets: List of (char_start, char_end) for each token from tokenizer.
        spans: Sorted list of (start, end) character spans of fact annotations.

    Returns:
        Boolean list of same length as offsets; True for tokens inside fact spans.
    """
    mask = [False] * len(offsets)
    span_idx = 0
    num_spans = len(spans)

    for tok_idx, (token_start, token_end) in enumerate(offsets):
        if token_start == token_end == 0:
            # Special token (CLS, SEP, etc.)
            continue

        # Advance past spans that end before this token starts
        while span_idx < num_spans and spans[span_idx][1] <= token_start:
            span_idx += 1

        if span_idx >= num_spans:
            continue

        span_start, span_end = spans[span_idx]

        # Token overlaps with the current span
        if token_start < span_end and token_end > span_start:
            mask[tok_idx] = True

    return mask


class LMBaselineStreamingDataset(BaseStreamingDataset):
    """Streaming dataset for LM Baseline training from sharded JSONL files.

    Reads annotated text samples, strips the annotations to produce plain text,
    tokenizes, and yields dicts with input_ids, labels, and a fact_span_mask
    indicating which tokens belong to fact spans.
    """

    def _process_raw_sample(self, raw_sample: dict) -> dict | None:
        """Tokenize a single raw sample. Returns None if sample should be skipped."""
        annotated_text = raw_sample.get(self.annotated_text_column)
        if annotated_text is None:
            return None

        # Strip annotations → plain text + character spans of facts
        annotations, stripped_text = extract_annotations(annotated_text)
        char_spans = [(a.span_start, a.span_end) for a in annotations]

        # Tokenize the stripped (plain) text with offset mapping
        encoding = self.tokenizer(
            stripped_text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            return_attention_mask=False,
            return_offsets_mapping=True,
        )

        input_ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"]

        # Append a trained EOS at the natural end of content. Llama/SmolLM-style
        # tokenizers don't add EOS via add_special_tokens, and pad_token == eos_token,
        # so without this the model never sees an EOS with a non--100 label. Skip
        # when the tokenizer already appended one. Offset (0, 0) marks a special
        # token, which _build_fact_span_mask skips.
        if (
                len(input_ids) < self.max_seq_length
                and self.tokenizer.eos_token_id is not None
                and (len(input_ids) == 0 or input_ids[-1] != self.tokenizer.eos_token_id)
        ):
            input_ids = list(input_ids) + [self.tokenizer.eos_token_id]
            offsets = list(offsets) + [(0, 0)]

        # Standard causal LM labels (all tokens trained)
        labels = list(input_ids)

        # Build fact span mask using character offsets
        fact_span_mask = _build_fact_span_mask(offsets, char_spans)

        result = {
            "input_ids": input_ids,
            "labels": labels,
            "fact_span_mask": fact_span_mask,
        }

        if self.debug:
            result["debug_id"] = self._make_debug_id_sequence(raw_sample, len(input_ids))

        return result


MASK_NAMES = ["fact_span"]


class LMBaselineDataCollator:
    """Collator that pads sequences and stacks the fact_span_mask into tensors.

    When *padding_free* is ``True``, all samples in a batch are concatenated
    into a single flat sequence (shape ``[1, total_tokens]``).  Instead of an
    ``attention_mask``, ``position_ids`` are returned so that Flash-Attention
    can distinguish individual documents inside the packed row.
    """

    def __init__(
            self,
            pad_token_id: int,
            max_seq_length: int,
            pad_to_multiple_of: Optional[int],
            padding_free: bool = False,
    ):
        self.pad_token_id = pad_token_id
        self.max_seq_length = max_seq_length
        self.pad_to_multiple_of = pad_to_multiple_of
        self.padding_free = padding_free

    def __call__(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        if self.padding_free:
            return self._collate_padding_free(samples)
        return self._collate_padded(samples)

    def _collate_padded(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        max_len = min(
            max(len(s["input_ids"]) for s in samples),
            self.max_seq_length,
        )
        if self.pad_to_multiple_of is not None:
            max_len = math.ceil(max_len / self.pad_to_multiple_of) * self.pad_to_multiple_of

        batch_input_ids = []
        batch_labels = []
        batch_attention_mask = []
        batch_fact_span_mask = []
        batch_debug_id = [] if "debug_id" in samples[0] else None

        for s in samples:
            seq_len = len(s["input_ids"])
            pad_len = max_len - seq_len

            batch_input_ids.append(s["input_ids"][:max_len] + [self.pad_token_id] * max(pad_len, 0))
            batch_labels.append(s["labels"][:max_len] + [-100] * max(pad_len, 0))
            batch_attention_mask.append([1] * min(seq_len, max_len) + [0] * max(pad_len, 0))
            batch_fact_span_mask.append(s["fact_span_mask"][:max_len] + [False] * max(pad_len, 0))
            if batch_debug_id is not None:
                batch_debug_id.append(s["debug_id"][:max_len] + [0] * max(pad_len, 0))

        result = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "mask_fact_span": torch.tensor(batch_fact_span_mask, dtype=torch.bool),
        }
        if batch_debug_id is not None:
            result["debug_id"] = torch.tensor(batch_debug_id, dtype=torch.long)

        return result

    def _collate_padding_free(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        all_input_ids: list[int] = []
        all_labels: list[int] = []
        all_fact_span_mask: list[bool] = []
        all_position_ids: list[int] = []
        all_debug_id: list[int] = [] if "debug_id" in samples[0] else None

        for s in samples:
            all_input_ids.extend(s["input_ids"])
            all_labels.extend(s["labels"])
            all_fact_span_mask.extend(s["fact_span_mask"])
            if all_debug_id is not None:
                all_debug_id.extend(s["debug_id"])

            # seq_lengths comes from pack_dataset (packed samples contain
            # multiple documents); for unpacked samples fall back to the
            # full sample length.
            if "seq_lengths" in s:
                for length in s["seq_lengths"]:
                    all_position_ids.extend(range(length))
            else:
                all_position_ids.extend(range(len(s["input_ids"])))

        result = {
            "input_ids": torch.tensor([all_input_ids], dtype=torch.long),
            "labels": torch.tensor([all_labels], dtype=torch.long),
            "position_ids": torch.tensor([all_position_ids], dtype=torch.long),
            "mask_fact_span": torch.tensor([all_fact_span_mask], dtype=torch.bool),
        }
        if all_debug_id is not None:
            result["debug_id"] = torch.tensor([all_debug_id], dtype=torch.long)

        return result
