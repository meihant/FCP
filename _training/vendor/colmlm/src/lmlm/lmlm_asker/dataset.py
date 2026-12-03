"""Streaming dataset and data collator for LMLM Asker training.

Reads sharded JSONL data in streaming mode, converts annotated text to
v2 LLM modeling format (<FACT>question</QUESTION>answer</FACT>span),
tokenizes, and builds per-token role masks for fine-grained loss control.

Token roles (used for masking and metric logging):
- fact_start: <FACT> tokens
- question_end: </QUESTION> tokens
- question_content: tokens between <FACT> and </QUESTION>
- answer_content: tokens between </QUESTION> and </FACT> (masked from loss)
- rest: every other text token (including the in-text fact span after </FACT>)

</FACT> tokens are force-decoded by the generation system at inference, so
their training labels are set to -100 and they are not classified under any
explicit role mask.
"""

import math
from typing import Optional

import torch

from lmlm.modeling_format import (
    to_llm_format,
)
from lmlm.dataset_base import BaseStreamingDataset


def build_labels_and_masks(
        input_ids: list[int],
        fact_start_id: int,
        fact_end_id: int,
        question_end_id: int,
) -> tuple[list[int], dict[str, list[bool]]]:
    """Build causal LM labels and per-token role masks (v2 layout).

    v2 asker layout per fact: <FACT> question </QUESTION> answer </FACT> span
    - tokens between <FACT> and </QUESTION>: question_content (trained)
    - </QUESTION>: trained (question_end)
    - tokens between </QUESTION> and </FACT>: answer_content (labels=-100)
    - </FACT>: ignored in loss (labels=-100). The token is force-decoded by
      the generation system, so training it is wasted optimization signal.
    - every other token (in-text fact span + tokens outside any fact block):
      trained, logged by the trainer under "rest"

    A fact with no question (degenerate case) takes the retriever shape
    <FACT> answer </FACT> span. The state machine treats post-<FACT> tokens
    as question_content (trained) until a </QUESTION> or </FACT> is seen,
    which is acceptable for this rare case in asker data.

    Returns:
        (labels, masks_dict) where masks_dict maps role names to boolean lists.
    """
    seq_len = len(input_ids)
    labels = list(input_ids)

    fact_start_mask = [False] * seq_len
    question_end_mask = [False] * seq_len
    question_content_mask = [False] * seq_len
    answer_content_mask = [False] * seq_len

    # State: one of "rest", "in_question", "in_answer".
    state = "rest"

    for i, token_id in enumerate(input_ids):
        if token_id == fact_start_id:
            fact_start_mask[i] = True
            state = "in_question"
        elif token_id == question_end_id:
            question_end_mask[i] = True
            state = "in_answer"
        elif token_id == fact_end_id:
            labels[i] = -100  # </FACT> is force-decoded at inference; don't train it
            state = "rest"
        elif state == "in_question":
            question_content_mask[i] = True
        elif state == "in_answer":
            answer_content_mask[i] = True
            labels[i] = -100  # Do not train on the teacher-forced retrieved answer
        # else: state == "rest" — nothing to mark, labels stay as-is.

    masks = {
        "fact_start": fact_start_mask,
        "question_end": question_end_mask,
        "question_content": question_content_mask,
        "answer_content": answer_content_mask,
    }
    return labels, masks


class LMLMAskerStreamingDataset(BaseStreamingDataset):
    """Streaming dataset for LMLM Asker training from sharded JSONL files.

    Reads annotated text samples, converts to v2 LLM modeling format
    (<FACT>q</QUESTION>a</FACT>span), tokenizes, and yields dicts with
    input_ids, labels, and per-token role masks.
    """

    def __init__(
            self,
            *,
            fact_start_id: int,
            fact_end_id: int,
            question_end_id: int,
            **kwargs,
    ):
        super().__init__(**kwargs)
        self.fact_start_id = fact_start_id
        self.fact_end_id = fact_end_id
        self.question_end_id = question_end_id

    def _process_raw_sample(self, raw_sample: dict) -> dict | None:
        """Tokenize a single raw sample. Returns None if sample should be skipped."""
        annotated_text = raw_sample.get(self.annotated_text_column)
        if annotated_text is None:
            return None

        # Convert <FACT q="..." a="...">content</FACT> to
        # <FACT>q</QUESTION>a</FACT>content  (v2 modeling format)
        llm_text = to_llm_format(annotated_text, include_answers=True)

        encoding = self.tokenizer(
            llm_text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            return_attention_mask=False,
        )

        input_ids = encoding["input_ids"]

        # Append a trained EOS at the natural end of content. Llama/SmolLM-style
        # tokenizers don't add EOS via add_special_tokens, and pad_token == eos_token,
        # so without this the model never sees an EOS with a non--100 label. Skip
        # when the tokenizer already appended one.
        if (
                len(input_ids) < self.max_seq_length
                and self.tokenizer.eos_token_id is not None
                and (len(input_ids) == 0 or input_ids[-1] != self.tokenizer.eos_token_id)
        ):
            input_ids = list(input_ids) + [self.tokenizer.eos_token_id]

        labels, masks = build_labels_and_masks(
            input_ids,
            self.fact_start_id,
            self.fact_end_id,
            self.question_end_id,
        )

        result = {
            "input_ids": input_ids,
            "labels": labels,
            **{f"mask_{k}": v for k, v in masks.items()},
        }

        if self.debug:
            result["debug_id"] = self._make_debug_id_sequence(raw_sample, len(input_ids))

        return result


MASK_NAMES = [
    "fact_start", "question_end",
    "question_content", "answer_content",
]


class LMLMAskerDataCollator:
    """Collator that pads sequences and stacks role masks into tensors.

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
        batch_masks = {name: [] for name in MASK_NAMES}
        batch_debug_id = [] if "debug_id" in samples[0] else None

        for s in samples:
            seq_len = len(s["input_ids"])
            pad_len = max_len - seq_len

            batch_input_ids.append(s["input_ids"][:max_len] + [self.pad_token_id] * max(pad_len, 0))
            batch_labels.append(s["labels"][:max_len] + [-100] * max(pad_len, 0))
            batch_attention_mask.append([1] * min(seq_len, max_len) + [0] * max(pad_len, 0))

            for name in MASK_NAMES:
                mask = s[f"mask_{name}"]
                batch_masks[name].append(mask[:max_len] + [False] * max(pad_len, 0))

            if batch_debug_id is not None:
                batch_debug_id.append(s["debug_id"][:max_len] + [0] * max(pad_len, 0))

        result = {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
        }
        for name in MASK_NAMES:
            result[f"mask_{name}"] = torch.tensor(batch_masks[name], dtype=torch.bool)

        if batch_debug_id is not None:
            result["debug_id"] = torch.tensor(batch_debug_id, dtype=torch.long)

        return result

    def _collate_padding_free(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        all_input_ids: list[int] = []
        all_labels: list[int] = []
        all_position_ids: list[int] = []
        all_masks: dict[str, list[bool]] = {name: [] for name in MASK_NAMES}
        all_debug_id: list[int] = [] if "debug_id" in samples[0] else None

        for s in samples:
            all_input_ids.extend(s["input_ids"])
            all_labels.extend(s["labels"])

            for name in MASK_NAMES:
                all_masks[name].extend(s[f"mask_{name}"])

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
        }
        for name in MASK_NAMES:
            result[f"mask_{name}"] = torch.tensor([all_masks[name]], dtype=torch.bool)

        if all_debug_id is not None:
            result["debug_id"] = torch.tensor([all_debug_id], dtype=torch.long)

        return result
