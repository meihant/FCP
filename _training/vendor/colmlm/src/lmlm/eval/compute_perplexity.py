"""Compute static and normalized perplexities for LMLM and baseline LM models.

Supports three model types (v2 modeling format):
- lmlm_asker:    Annotated dataset with <FACT>q?</QUESTION>a</FACT>span
- colmlm: Annotated dataset with <FACT>a</FACT>span
- baseline_lm:   Strips annotations, evaluates plain text perplexity

Static perplexity:  Only original context tokens (the "rest" role, which now
                    covers the in-text fact span too) contribute.
Normalized perplexity: All tokens except answer content and </FACT> contribute
                       to the loss, but the denominator is the count of
                       original context tokens. </FACT> is excluded because v2
                       sets labels=-100 there (force-decoded at inference);
                       counting its CE would inflate normalized PPL by an
                       untrained-position cost the trainer never sees.
For baseline_lm, both perplexities equal the standard LM perplexity.

Usage:
    uv run python -m lmlm.eval.compute_perplexity --config_path path/to/config.yaml
"""

import json
import math
from dataclasses import dataclass
from enum import Enum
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
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from annotation.common import extract_annotations
from annotation.training.dataset_utils import load_generative_dataset
from lmlm.modeling_format import to_llm_format
from common import register_pyrallis_encoders
from lmlm.generate import AnnotationTokenIds
from lmlm.lmlm_asker.checkpoint import load_asker_tokenizer
from lmlm.colmlm.checkpoint import RetrieverTokenIds, load_retriever_tokenizer
from lmlm.colmlm.tokenizer_utils import parse_annotated_text

register_pyrallis_encoders()


class ModelType(str, Enum):
    LMLM_ASKER = "lmlm_asker"
    COLMLM = "colmlm"
    BASELINE_LM = "baseline_lm"


pyrallis.encode.register(ModelType, lambda x: x.name)


@dataclass
class PerplexityConfig:
    model_path: str
    dataset_path: Path
    model_type: ModelType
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
# Mask builders
# ---------------------------------------------------------------------------

def _build_asker_masks(
        input_ids: list[int],
        token_ids: AnnotationTokenIds,
) -> dict[str, list[bool]]:
    """Build per-token boolean masks for the v2 LMLM-asker format.

    v2 asker layout: ``<FACT> q </QUESTION> a </FACT> span ...``

    Token roles:
    - fact_start: <FACT>
    - question_end: </QUESTION>
    - question_content: tokens between <FACT> and </QUESTION>
    - answer_content: tokens between </QUESTION> and </FACT>
    - fact_end: </FACT>. Force-decoded at inference and labels=-100 during
      training; excluded from both static and normalized ppl so we don't
      penalize the model for an output it never learned to produce.
    - rest: every other token (including the in-text fact span after </FACT>).
      The in-text span has no closing tag so we don't try to demarcate it.

    For static ppl: rest (original context tokens).
    For normalized ppl: everything except answer_content and fact_end
    (loss) / (rest count).
    """
    seq_len = len(input_ids)
    fact_start_mask = [False] * seq_len
    question_end_mask = [False] * seq_len
    question_content_mask = [False] * seq_len
    answer_content_mask = [False] * seq_len
    fact_end_mask = [False] * seq_len
    rest_mask = [False] * seq_len

    # State: one of "rest", "in_question", "in_answer".
    state = "rest"

    for i, tid in enumerate(input_ids):
        if tid == token_ids.fact_start:
            fact_start_mask[i] = True
            state = "in_question"
        elif tid == token_ids.question_end:
            question_end_mask[i] = True
            state = "in_answer"
        elif tid == token_ids.fact_end:
            fact_end_mask[i] = True
            state = "rest"
        elif state == "in_question":
            question_content_mask[i] = True
        elif state == "in_answer":
            answer_content_mask[i] = True
        else:
            rest_mask[i] = True

    return {
        "fact_start": fact_start_mask,
        "question_end": question_end_mask,
        "question_content": question_content_mask,
        "answer_content": answer_content_mask,
        "fact_end": fact_end_mask,
        "rest": rest_mask,
    }


def _build_retriever_masks(
        input_ids: list[int],
        token_ids: RetrieverTokenIds,
) -> dict[str, list[bool]]:
    """Build per-token boolean masks for the v2 LMLM-retriever format.

    v2 retriever layout: ``<FACT> a </FACT> span ...``
    - tokens between <FACT> and </FACT>: answer_content
    - </FACT>: fact_end. Force-decoded at inference and labels=-100 during
      training; excluded from both static and normalized ppl so we don't
      penalize the model for an output it never learned to produce.
    - every other token (including the in-text fact span after </FACT>): rest.
      The in-text span has no closing tag so we don't try to demarcate it.
    """
    seq_len = len(input_ids)
    fact_start_mask = [False] * seq_len
    answer_content_mask = [False] * seq_len
    fact_end_mask = [False] * seq_len
    rest_mask = [False] * seq_len

    # State: one of "rest", "in_answer".
    state = "rest"

    for i, tid in enumerate(input_ids):
        if tid == token_ids.fact_start:
            fact_start_mask[i] = True
            state = "in_answer"
        elif tid == token_ids.fact_end:
            fact_end_mask[i] = True
            state = "rest"
        elif state == "in_answer":
            answer_content_mask[i] = True
        else:
            rest_mask[i] = True

    return {
        "fact_start": fact_start_mask,
        "answer_content": answer_content_mask,
        "fact_end": fact_end_mask,
        "rest": rest_mask,
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PerplexityDataset(IterableDataset):
    """Yields tokenized samples with masks for perplexity computation.

    ``start_offset`` and ``stride`` let multiple ranks/workers share one
    dataset path without each processing every row. Each instance yields
    samples whose row index ``i`` satisfies ``i % stride == start_offset``.
    Defaults (``0`` / ``1``) preserve single-process behavior.
    """

    def __init__(
            self,
            dataset_path: Path,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            model_type: ModelType,
            max_seq_length: int,
            annotated_text_column: str,
            token_ids: AnnotationTokenIds | RetrieverTokenIds | None,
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
        self.model_type = model_type
        self.max_seq_length = max_seq_length
        self.annotated_text_column = annotated_text_column
        self.token_ids = token_ids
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

            if self.model_type == ModelType.BASELINE_LM:
                yield from self._process_baseline(annotated_text)
            elif self.model_type == ModelType.LMLM_ASKER:
                yield from self._process_asker(annotated_text)
            elif self.model_type == ModelType.COLMLM:
                yield from self._process_retriever(annotated_text)

    def _process_baseline(self, annotated_text: str):
        """Strip annotations and tokenize plain text.

        For the baseline LM, static and normalized perplexities are identical
        to standard LM perplexity (all non-pad tokens are original context).
        """
        _annotations, plain_text = extract_annotations(annotated_text)

        encoding = self.tokenizer(
            plain_text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            return_attention_mask=True,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        # All non-pad tokens are original context
        all_tokens_mask = [a == 1 for a in attention_mask]

        yield {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "static_mask": all_tokens_mask,
            "normalized_mask": all_tokens_mask,
        }

    def _process_asker(self, annotated_text: str):
        """Convert to LLM asker format and tokenize."""
        llm_text = to_llm_format(annotated_text, include_answers=True)

        encoding = self.tokenizer(
            llm_text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            return_attention_mask=True,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        masks = _build_asker_masks(input_ids, self.token_ids)

        # Static: rest (= original context tokens, incl. in-text fact spans)
        static_mask = masks["rest"]
        # Normalized: everything except answer_content and fact_end. Both are
        # labels=-100 during training, so charging the model for predicting them
        # would inflate normalized PPL by an untrained-position cost the trainer
        # never sees.
        normalized_mask = [
            not (a or fe)
            for a, fe in zip(masks["answer_content"], masks["fact_end"])
        ]

        yield {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "static_mask": static_mask,
            "normalized_mask": normalized_mask,
        }

    def _process_retriever(self, annotated_text: str):
        """Convert to LLM retriever format and tokenize."""
        parsed = parse_annotated_text(annotated_text)
        text = parsed.clean_text_with_fact_tokens

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_seq_length,
            add_special_tokens=True,
            return_attention_mask=True,
        )

        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        masks = _build_retriever_masks(input_ids, self.token_ids)

        # Static: rest (= original context tokens, incl. in-text fact spans)
        static_mask = masks["rest"]
        # Normalized: everything except answer_content and fact_end. Both are
        # labels=-100 during training, so charging the model for predicting them
        # would inflate normalized PPL by an untrained-position cost the trainer
        # never sees.
        normalized_mask = [
            not (a or fe)
            for a, fe in zip(masks["answer_content"], masks["fact_end"])
        ]

        yield {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "static_mask": static_mask,
            "normalized_mask": normalized_mask,
        }


# ---------------------------------------------------------------------------
# Collator
# ---------------------------------------------------------------------------

class PerplexityCollator:
    """Pads sequences and boolean masks for batched perplexity computation."""

    def __init__(self, pad_token_id: int, max_seq_length: int):
        self.pad_token_id = pad_token_id
        self.max_seq_length = max_seq_length

    def __call__(self, samples: list[dict]) -> dict[str, torch.Tensor]:
        max_len = min(
            max(len(s["input_ids"]) for s in samples),
            self.max_seq_length,
        )

        batch = {
            "input_ids": [],
            "attention_mask": [],
            "static_mask": [],
            "normalized_mask": [],
        }

        for s in samples:
            seq_len = len(s["input_ids"])
            pad_len = max_len - seq_len

            batch["input_ids"].append(
                s["input_ids"][:max_len] + [self.pad_token_id] * max(pad_len, 0)
            )
            batch["attention_mask"].append(
                s["attention_mask"][:max_len] + [0] * max(pad_len, 0)
            )
            for mask_name in ("static_mask", "normalized_mask"):
                batch[mask_name].append(
                    s[mask_name][:max_len] + [False] * max(pad_len, 0)
                )

        return {
            "input_ids": torch.tensor(batch["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
            "static_mask": torch.tensor(batch["static_mask"], dtype=torch.bool),
            "normalized_mask": torch.tensor(batch["normalized_mask"], dtype=torch.bool),
        }


# ---------------------------------------------------------------------------
# Tokenizer setup
# ---------------------------------------------------------------------------

def _setup_tokenizer(
        model_path: str,
        model_type: ModelType,
        trust_remote_code: bool,
) -> tuple[PreTrainedTokenizer | PreTrainedTokenizerFast, AnnotationTokenIds | RetrieverTokenIds | None]:
    """Load tokenizer for the given model type.

    Delegates to per-model loaders which assert that special tokens are already
    baked into the checkpoint vocabulary. No tokens are added and no embedding
    resize is performed.
    """
    if model_type == ModelType.LMLM_ASKER:
        return load_asker_tokenizer(model_path, trust_remote_code)

    if model_type == ModelType.COLMLM:
        return load_retriever_tokenizer(model_path, trust_remote_code)

    # baseline_lm: load tokenizer without any special token requirements
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, None


# ---------------------------------------------------------------------------
# Dtype helper
# ---------------------------------------------------------------------------

def _get_torch_dtype(dtype_str: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype_str]


# ---------------------------------------------------------------------------
# Reusable perplexity computation
# ---------------------------------------------------------------------------

def _run_perplexity_sums(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        token_ids: AnnotationTokenIds | RetrieverTokenIds | None,
        config: PerplexityConfig,
        device: torch.device,
        start_offset: int = 0,
        stride: int = 1,
        show_progress: bool = True,
) -> dict:
    """Compute the four running sums needed for perplexity, optionally over a shard.

    Returns a dict with the raw sums (no division yet):
        total_static_loss, total_static_tokens,
        total_normalized_loss, total_samples.

    A caller running across multiple processes can all-reduce these four
    scalars and then call ``_finalize_perplexity_dict`` to recover the
    standard reporting dict.
    """
    dataset = PerplexityDataset(
        dataset_path=config.dataset_path,
        tokenizer=tokenizer,
        model_type=config.model_type,
        max_seq_length=config.max_seq_length,
        annotated_text_column=config.annotated_text_column,
        token_ids=token_ids,
        start_offset=start_offset,
        stride=stride,
    )

    collator = PerplexityCollator(
        pad_token_id=tokenizer.pad_token_id,
        max_seq_length=config.max_seq_length,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        collate_fn=collator,
        num_workers=config.num_workers,
    )

    total_static_loss = 0.0
    total_static_tokens = 0
    total_normalized_loss = 0.0
    total_samples = 0

    iterator = tqdm(dataloader, desc="Computing perplexity") if show_progress else dataloader
    with torch.no_grad():
        for batch in iterator:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            static_mask = batch["static_mask"].to(device)
            normalized_mask = batch["normalized_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            shift_logits = logits[..., :-1, :].contiguous()
            shift_input_ids = input_ids[..., 1:].contiguous()
            shift_static_mask = static_mask[..., 1:].contiguous()
            shift_normalized_mask = normalized_mask[..., 1:].contiguous()

            per_token_ce = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_input_ids.view(-1),
                reduction="none",
            ).view(shift_input_ids.shape)

            if shift_static_mask.any():
                total_static_loss += per_token_ce[shift_static_mask].sum().item()
                total_static_tokens += shift_static_mask.sum().item()

            if shift_normalized_mask.any():
                total_normalized_loss += per_token_ce[shift_normalized_mask].sum().item()

            total_samples += input_ids.size(0)

    return {
        "total_static_loss": total_static_loss,
        "total_static_tokens": total_static_tokens,
        "total_normalized_loss": total_normalized_loss,
        "total_samples": total_samples,
    }


def _finalize_perplexity_dict(sums: dict) -> dict:
    """Convert the four running sums into the reporting dict (with PPL)."""
    total_static_tokens = sums["total_static_tokens"]
    avg_static_loss = sums["total_static_loss"] / max(total_static_tokens, 1)
    static_ppl = math.exp(min(avg_static_loss, 20))

    avg_normalized_loss = sums["total_normalized_loss"] / max(total_static_tokens, 1)
    normalized_ppl = math.exp(min(avg_normalized_loss, 20))

    return {
        "total_samples": sums["total_samples"],
        "static_tokens": total_static_tokens,
        "static_perplexity": static_ppl,
        "static_avg_loss": avg_static_loss,
        "normalized_perplexity": normalized_ppl,
        "normalized_avg_loss": avg_normalized_loss,
    }


def run_perplexity(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        token_ids: AnnotationTokenIds | RetrieverTokenIds | None,
        config: PerplexityConfig,
        device: torch.device,
) -> dict:
    """Compute static and normalized perplexity with a pre-loaded model.

    Returns a dict with keys: total_samples, static_tokens, static_perplexity,
    static_avg_loss, normalized_perplexity, normalized_avg_loss.
    """
    sums = _run_perplexity_sums(model, tokenizer, token_ids, config, device)
    return _finalize_perplexity_dict(sums)


def run_perplexity_sharded(
        model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        token_ids: AnnotationTokenIds | RetrieverTokenIds | None,
        config: PerplexityConfig,
        device: torch.device,
        rank: int,
        world_size: int,
        show_progress: bool = False,
) -> dict:
    """Compute perplexity over a row-sharded dataset and all-reduce sums.

    Each rank processes rows ``rank, rank+world_size, rank+2*world_size, ...``
    of the dataset, then the four running sums are SUM-reduced across the
    default ``torch.distributed`` group. Returns the same reporting dict as
    ``run_perplexity`` on every rank.

    When ``world_size == 1`` or ``torch.distributed`` is not initialized, this
    degenerates to the single-process path.
    """
    if world_size < 1:
        raise ValueError(f"world_size must be >= 1, got {world_size}")
    if not (0 <= rank < world_size):
        raise ValueError(f"rank must be in [0, world_size), got rank={rank} world_size={world_size}")

    sums = _run_perplexity_sums(
        model, tokenizer, token_ids, config, device,
        start_offset=rank, stride=world_size, show_progress=show_progress,
    )

    if world_size > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
        # Pack the four sums into one tensor for a single all-reduce.
        packed = torch.tensor(
            [
                sums["total_static_loss"],
                float(sums["total_static_tokens"]),
                sums["total_normalized_loss"],
                float(sums["total_samples"]),
            ],
            dtype=torch.float64,
            device=device,
        )
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        sums = {
            "total_static_loss": packed[0].item(),
            "total_static_tokens": int(packed[1].item()),
            "total_normalized_loss": packed[2].item(),
            "total_samples": int(packed[3].item()),
        }

    return _finalize_perplexity_dict(sums)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: PerplexityConfig) -> None:
    logger.info(f"Model type: {config.model_type}")
    logger.info(f"Model path: {config.model_path}")
    logger.info(f"Dataset path: {config.dataset_path}")

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    torch_dtype = _get_torch_dtype(config.torch_dtype)

    # --- Tokenizer ---
    tokenizer, token_ids = _setup_tokenizer(
        config.model_path, config.model_type, config.trust_remote_code,
    )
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
    results = run_perplexity(model, tokenizer, token_ids, config, device)

    logger.info(f"Total samples: {results['total_samples']}")
    logger.info(f"Static tokens (original context): {results['static_tokens']}")
    logger.info("")
    logger.info(
        f"Static perplexity:     {results['static_perplexity']:.4f}  (avg loss: {results['static_avg_loss']:.6f})")
    logger.info(
        f"Normalized perplexity: {results['normalized_perplexity']:.4f}  (avg loss: {results['normalized_avg_loss']:.6f})")

    full_results = {
        "model_type": config.model_type.value,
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
