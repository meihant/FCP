"""Compute fact-span vs rest perplexity for a baseline LM on plain text.

Takes an annotated dataset (``<FACT>`` tagged) and evaluates a standard causal
LM on the *plain text* obtained by stripping the tags. The annotation
positions are used to identify which output tokens fall inside fact spans, so
three perplexities are reported on the same forward pass:

    - overall_perplexity:   all non-pad tokens
    - fact_span_perplexity: tokens inside annotated fact spans
    - rest_perplexity:      all other non-pad tokens

The fact span mask is built from the tokenizer's offset mapping via
``_build_fact_span_mask`` — the same logic used during ``lm_baseline``
training — so the metrics here are directly comparable to the training-time
``fact_span_loss`` / ``rest_loss`` numbers.

Usage:
    uv run python -m lmlm.eval.compute_fact_span_perplexity --config_path path/to/config.yaml
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis
import torch
import torch.nn.functional as F
from loguru import logger
from torch.utils.data import DataLoader, IterableDataset
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from annotation.common import extract_annotations
from annotation.training.dataset_utils import load_generative_dataset
from common import register_pyrallis_encoders
from lmlm.eval.compute_perplexity import _get_torch_dtype
from lmlm.lm_baseline.dataset import _build_fact_span_mask

register_pyrallis_encoders()


@dataclass
class FactSpanPerplexityConfig:
    model_path: str
    dataset_path: Path
    batch_size: int = 4
    max_seq_length: int = 2048
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    annotated_text_column: str = "annotated_text"
    num_workers: int = 0
    device: str = "cuda"
    output_path: Optional[Path] = None
    """If set, write the full results JSON to this file."""


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class FactSpanPerplexityDataset(IterableDataset):
    """Yields tokenized plain-text samples with a fact_span boolean mask.

    ``start_offset`` and ``stride`` let multiple ranks/workers share one
    dataset path without each processing every row. Each instance yields
    samples whose row index ``i`` satisfies ``i % stride == start_offset``.
    Defaults (``0`` / ``1``) preserve single-process behavior.
    """

    def __init__(
            self,
            dataset_path: Path,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            max_seq_length: int,
            annotated_text_column: str,
            start_offset: int = 0,
            stride: int = 1,
    ):
        if stride < 1 or not (0 <= start_offset < stride):
            raise ValueError(
                f"Invalid sharding (start_offset={start_offset}, stride={stride}); "
                f"require stride>=1 and 0<=start_offset<stride."
            )
        self.dataset_path = dataset_path
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.annotated_text_column = annotated_text_column
        self.start_offset = start_offset
        self.stride = stride

    def __iter__(self):
        df = load_generative_dataset(self.dataset_path)
        if self.stride > 1:
            df = df.iloc[self.start_offset::self.stride]

        for _, row in df.iterrows():
            annotated_text = row[self.annotated_text_column]
            if not annotated_text:
                continue

            annotations, plain_text = extract_annotations(annotated_text)
            char_spans = [(a.span_start, a.span_end) for a in annotations]

            encoding = self.tokenizer(
                plain_text,
                truncation=True,
                max_length=self.max_seq_length,
                add_special_tokens=True,
                return_attention_mask=True,
                return_offsets_mapping=True,
            )

            input_ids = encoding["input_ids"]
            attention_mask = encoding["attention_mask"]
            offsets = encoding["offset_mapping"]

            fact_span_mask = _build_fact_span_mask(offsets, char_spans)

            yield {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "fact_span_mask": fact_span_mask,
            }


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

class FactSpanPerplexityCollator:
    """Pads sequences and the fact_span boolean mask for batched evaluation."""

    def __init__(self, pad_token_id: int, max_seq_length: int):
        self.pad_token_id = pad_token_id
        self.max_seq_length = max_seq_length

    def __call__(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        max_len = min(
            max(len(s["input_ids"]) for s in samples),
            self.max_seq_length,
        )

        batch_input_ids = []
        batch_attention_mask = []
        batch_fact_span_mask = []

        for s in samples:
            seq_len = len(s["input_ids"])
            pad_len = max_len - seq_len
            batch_input_ids.append(
                s["input_ids"][:max_len] + [self.pad_token_id] * max(pad_len, 0)
            )
            batch_attention_mask.append(
                s["attention_mask"][:max_len] + [0] * max(pad_len, 0)
            )
            batch_fact_span_mask.append(
                s["fact_span_mask"][:max_len] + [False] * max(pad_len, 0)
            )

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "fact_span_mask": torch.tensor(batch_fact_span_mask, dtype=torch.bool),
        }


# ---------------------------------------------------------------------------
# Tokenizer setup
# ---------------------------------------------------------------------------

def _setup_tokenizer(
        model_path: str,
        trust_remote_code: bool,
) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
    """Load a plain causal-LM tokenizer (no FACT-token requirements)."""
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


# ---------------------------------------------------------------------------
# Perplexity computation
# ---------------------------------------------------------------------------

def _run_fact_span_perplexity_sums(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        config: FactSpanPerplexityConfig,
        device: torch.device,
        start_offset: int = 0,
        stride: int = 1,
        show_progress: bool = True,
) -> dict:
    """Compute the six running sums needed for the three perplexities.

    Returns a dict with raw sums (no division yet):
        total_overall_loss, total_overall_tokens,
        total_fact_loss, total_fact_tokens,
        total_rest_loss, total_rest_tokens,
        total_samples.

    A caller running across multiple processes can all-reduce these scalars
    and then call ``_finalize_fact_span_perplexity_dict``.
    """
    dataset = FactSpanPerplexityDataset(
        dataset_path=config.dataset_path,
        tokenizer=tokenizer,
        max_seq_length=config.max_seq_length,
        annotated_text_column=config.annotated_text_column,
        start_offset=start_offset,
        stride=stride,
    )

    collator = FactSpanPerplexityCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_seq_length=config.max_seq_length,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        collate_fn=collator,
        num_workers=config.num_workers,
    )

    total_overall_loss = 0.0
    total_overall_tokens = 0
    total_fact_loss = 0.0
    total_fact_tokens = 0
    total_rest_loss = 0.0
    total_rest_tokens = 0
    total_samples = 0

    iterator = tqdm(dataloader, desc="Computing fact-span perplexity") if show_progress else dataloader
    with torch.no_grad():
        for batch in iterator:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            fact_span_mask = batch["fact_span_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_input_ids = input_ids[..., 1:].contiguous()
            shift_attention = attention_mask[..., 1:].contiguous().bool()
            shift_fact = fact_span_mask[..., 1:].contiguous()

            per_token_ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_input_ids.view(-1),
                reduction="none",
            ).view(shift_input_ids.shape)

            if shift_attention.any():
                total_overall_loss += per_token_ce[shift_attention].sum().item()
                total_overall_tokens += shift_attention.sum().item()

            fact_mask = shift_attention & shift_fact
            if fact_mask.any():
                total_fact_loss += per_token_ce[fact_mask].sum().item()
                total_fact_tokens += fact_mask.sum().item()

            rest_mask = shift_attention & ~shift_fact
            if rest_mask.any():
                total_rest_loss += per_token_ce[rest_mask].sum().item()
                total_rest_tokens += rest_mask.sum().item()

            total_samples += input_ids.size(0)

    return {
        "total_overall_loss": total_overall_loss,
        "total_overall_tokens": total_overall_tokens,
        "total_fact_loss": total_fact_loss,
        "total_fact_tokens": total_fact_tokens,
        "total_rest_loss": total_rest_loss,
        "total_rest_tokens": total_rest_tokens,
        "total_samples": total_samples,
    }


def _finalize_fact_span_perplexity_dict(sums: dict) -> dict:
    """Convert the running sums into the reporting dict (with perplexities)."""
    overall_tokens = sums["total_overall_tokens"]
    fact_tokens = sums["total_fact_tokens"]
    rest_tokens = sums["total_rest_tokens"]

    avg_overall_loss = sums["total_overall_loss"] / max(overall_tokens, 1)
    avg_fact_loss = sums["total_fact_loss"] / max(fact_tokens, 1)
    avg_rest_loss = sums["total_rest_loss"] / max(rest_tokens, 1)

    return {
        "total_samples": sums["total_samples"],
        "overall_tokens": overall_tokens,
        "fact_span_tokens": fact_tokens,
        "rest_tokens": rest_tokens,
        "overall_perplexity": math.exp(min(avg_overall_loss, 20)),
        "overall_avg_loss": avg_overall_loss,
        "fact_span_perplexity": math.exp(min(avg_fact_loss, 20)),
        "fact_span_avg_loss": avg_fact_loss,
        "rest_perplexity": math.exp(min(avg_rest_loss, 20)),
        "rest_avg_loss": avg_rest_loss,
    }


def run_fact_span_perplexity(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        config: FactSpanPerplexityConfig,
        device: torch.device,
) -> dict:
    """Compute overall / fact-span / rest perplexity with a pre-loaded model.

    Returns a dict with keys: total_samples, overall_tokens, fact_span_tokens,
    rest_tokens, overall_perplexity, overall_avg_loss, fact_span_perplexity,
    fact_span_avg_loss, rest_perplexity, rest_avg_loss.
    """
    sums = _run_fact_span_perplexity_sums(model, tokenizer, config, device)
    return _finalize_fact_span_perplexity_dict(sums)


def run_fact_span_perplexity_sharded(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        config: FactSpanPerplexityConfig,
        device: torch.device,
        rank: int,
        world_size: int,
        show_progress: bool = False,
) -> dict:
    """Row-sharded perplexity computation with cross-rank sum reduction.

    Each rank processes rows ``rank, rank+world_size, rank+2*world_size, ...``
    of the dataset, then the running sums are SUM-reduced across the default
    ``torch.distributed`` group. Returns the same reporting dict as
    ``run_fact_span_perplexity`` on every rank.

    When ``world_size == 1`` or ``torch.distributed`` is not initialized, this
    degenerates to the single-process path.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must be in [0, world_size), got rank={rank} world_size={world_size}")

    sums = _run_fact_span_perplexity_sums(
        model, tokenizer, config, device,
        start_offset=rank, stride=world_size, show_progress=show_progress,
    )

    if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        packed = torch.tensor(
            [
                sums["total_overall_loss"],
                float(sums["total_overall_tokens"]),
                sums["total_fact_loss"],
                float(sums["total_fact_tokens"]),
                sums["total_rest_loss"],
                float(sums["total_rest_tokens"]),
                float(sums["total_samples"]),
            ],
            dtype=torch.float64,
            device=device,
        )
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        sums = {
            "total_overall_loss": packed[0].item(),
            "total_overall_tokens": int(packed[1].item()),
            "total_fact_loss": packed[2].item(),
            "total_fact_tokens": int(packed[3].item()),
            "total_rest_loss": packed[4].item(),
            "total_rest_tokens": int(packed[5].item()),
            "total_samples": int(packed[6].item()),
        }

    return _finalize_fact_span_perplexity_dict(sums)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: FactSpanPerplexityConfig) -> None:
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Dataset path: {config.dataset_path}")

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    torch_dtype = _get_torch_dtype(config.torch_dtype)

    # --- Tokenizer ---
    tokenizer = _setup_tokenizer(config.model_path, config.trust_remote_code)
    logger.info(f"Tokenizer loaded. Vocab size: {len(tokenizer)}")

    # --- Model ---
    model = AutoModelForCausalLM.from_pretrained(
        config.model_path,
        dtype=torch_dtype,
        trust_remote_code=config.trust_remote_code,
        attn_implementation=config.attn_implementation,
    )
    model.to(device)
    model.eval()
    logger.info(f"Model loaded. Parameters: {model.num_parameters():,}")

    # --- Compute ---
    results = run_fact_span_perplexity(model, tokenizer, config, device)

    logger.info(f"Total samples: {results['total_samples']}")
    logger.info(f"Overall tokens:    {results['overall_tokens']}")
    logger.info(f"Fact-span tokens:  {results['fact_span_tokens']}")
    logger.info(f"Rest tokens:       {results['rest_tokens']}")
    logger.info("")
    logger.info(
        f"Overall perplexity:    {results['overall_perplexity']:.4f}  (avg loss: {results['overall_avg_loss']:.6f})")
    logger.info(
        f"Fact-span perplexity:  {results['fact_span_perplexity']:.4f}  (avg loss: {results['fact_span_avg_loss']:.6f})")
    logger.info(
        f"Rest perplexity:       {results['rest_perplexity']:.4f}  (avg loss: {results['rest_avg_loss']:.6f})")

    full_results = {
        "model_path": config.model_path,
        "dataset_path": str(config.dataset_path),
        **results,
    }
    logger.info(f"Results JSON: {json.dumps(full_results, indent=2)}")

    if config.output_path is not None:
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(config.output_path, "w") as f:
            json.dump(full_results, f, indent=2)
        logger.info(f"Results written to {config.output_path}")


if __name__ == "__main__":
    main()
