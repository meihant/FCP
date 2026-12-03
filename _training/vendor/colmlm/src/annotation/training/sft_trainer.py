"""Shared SFT trainer with masked-metrics tracking.

`CustomSFTTrainer` extends TRL's ``SFTTrainer`` to additionally report per-role
loss / perplexity over token masks (``<FACT>``, ``</FACT>``, question, answer
spans). It is used by the question-generator trainer.
"""

import math
from collections import defaultdict
from typing import Dict, Optional, NamedTuple

import torch
from accelerate import Accelerator
from trl import SFTTrainer


def create_token_masks(
    input_ids: torch.Tensor,
    token_ids: Dict[str, int],
) -> Dict[str, torch.Tensor]:
    """
    Create boolean masks for different token types.

    Uses the LLM-compatible format where questions are wrapped in <QUESTION>...</QUESTION> tags
    and answers in <ANSWER>...</ANSWER> tags.

    Returns masks for:
    - fact_start: <FACT> tokens
    - fact_end: </FACT> tokens
    - question: tokens between <QUESTION> and </QUESTION>
    - answer: tokens between <ANSWER> and </ANSWER>
    """
    batch_size, seq_len = input_ids.shape

    fact_start_mask = (input_ids == token_ids["fact_start"])
    fact_end_mask = (input_ids == token_ids["fact_end"])

    question_start_id = token_ids["question_start"]
    question_end_id = token_ids["question_end"]
    answer_start_id = token_ids["answer_start"]
    answer_end_id = token_ids["answer_end"]

    question_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    answer_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    for batch_idx in range(batch_size):
        seq = input_ids[batch_idx]
        inside_question = False
        inside_answer = False
        for i in range(seq_len):
            token_id = seq[i].item()
            if token_id == question_start_id:
                inside_question = True
            elif token_id == question_end_id:
                inside_question = False
            elif token_id == answer_start_id:
                inside_answer = True
            elif token_id == answer_end_id:
                inside_answer = False
            else:
                if inside_question:
                    question_mask[batch_idx, i] = True
                if inside_answer:
                    answer_mask[batch_idx, i] = True

    return {
        "fact_start": fact_start_mask,
        "fact_end": fact_end_mask,
        "question": question_mask,
        "answer": answer_mask,
    }


class ValueAndNumItems(NamedTuple):
    sum_value: float
    num_items: int
    is_loss_for_perplexity: bool = False


def compute_masked_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    masks: Dict[str, torch.Tensor],
    ignore_index: int = -100,
) -> dict[str, ValueAndNumItems]:
    """Compute loss and perplexity for different token masks."""
    metrics = {}

    shift_logits = logits[..., :-1, :].float().contiguous()
    shift_labels = labels[..., 1:].contiguous()
    loss_fct = torch.nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')
    per_token_loss = loss_fct(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1)
    ).view(shift_labels.shape)

    valid_mask = (shift_labels != ignore_index)

    if valid_mask.sum() > 0:
        overall_loss = per_token_loss[valid_mask].sum()
        overall_loss = overall_loss.item()
        cur_num_items = valid_mask.sum().item()
        metrics["loss2"] = ValueAndNumItems(overall_loss, cur_num_items, is_loss_for_perplexity=True)

    for mask_name, mask in masks.items():
        shift_mask = mask[..., 1:].contiguous() if mask.shape[-1] == labels.shape[-1] else mask
        combined_mask = valid_mask & shift_mask

        if combined_mask.sum() > 0:
            masked_loss = per_token_loss[combined_mask].sum()
            cur_num_items = combined_mask.sum().item()
            masked_loss = masked_loss.item()
            metrics[f"{mask_name}_loss"] = ValueAndNumItems(masked_loss, cur_num_items, is_loss_for_perplexity=True)

    return metrics


class CustomSFTTrainer(SFTTrainer):
    """Extended SFTTrainer with masked metrics computation."""

    def __init__(
        self,
        *args,
        token_ids: Dict[str, int] = None,
        accelerator: Accelerator = None,
            loss_masks_to_use: Optional[list[str]] = None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.token_ids = token_ids or {}
        self._accelerator = accelerator
        self._loss_masks_to_use = loss_masks_to_use
        self._accumulated_masked_metrics: list[dict[str, ValueAndNumItems]] = []

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """Compute loss with additional masked metrics tracking."""
        labels = inputs["labels"]
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        is_eval = not model.training
        if self.state.global_step % self.args.logging_steps == 0 or is_eval:
            with torch.no_grad():
                masks = create_token_masks(
                    inputs["input_ids"],
                    self.token_ids,
                )
                if self._loss_masks_to_use is not None:
                    masks = {k: v for k, v in masks.items() if k in self._loss_masks_to_use}
                masked_metrics = compute_masked_metrics(
                    outputs.logits,
                    labels,
                    masks,
                )
                if is_eval:
                    masked_metrics = self.add_prefix_to_dict_keys(masked_metrics, "eval_")
                self._accumulated_masked_metrics.append(masked_metrics)

        return (loss, outputs) if return_outputs else loss

    @staticmethod
    def add_prefix_to_dict_keys(d: dict, prefix: str):
        return {prefix + k: v for k, v in d.items()}

    def log(self, logs: Dict[str, float], start_time: float | None = None) -> None:
        """Override log to include masked metrics."""
        if self._accumulated_masked_metrics:
            avg_metrics = {}
            value_sum_for_key = defaultdict(int)
            num_items_for_key = defaultdict(int)
            perplexity_loss_keys = set()
            for metrics in self._accumulated_masked_metrics:
                for key, value in metrics.items():
                    value_sum_for_key[key] += value.sum_value
                    num_items_for_key[key] += value.num_items
                    if value.is_loss_for_perplexity:
                        perplexity_loss_keys.add(key)
            for key, value_sum in value_sum_for_key.items():
                avg_metrics[key] = value_sum / num_items_for_key[key]
                if key in perplexity_loss_keys:
                    ppl_key = key.replace('loss', 'perplexity')
                    avg_metrics[ppl_key] = math.exp(min(avg_metrics[key], 20))
            logs.update(avg_metrics)
            self._accumulated_masked_metrics = []

        super().log(logs, start_time)
