"""Utilities for loading trained LMLM-retriever checkpoints for inference.

A checkpoint directory is expected to contain:
- HuggingFace model files (config.json, model weights, etc.)
- Tokenizer files (saved with special tokens already in the vocabulary)
"""

from dataclasses import dataclass
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from lmlm.colmlm.tokenizer_utils import (
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    FACT_Q_TOKEN,
)

_RETRIEVER_SPECIAL_TOKENS = [FACT_START_TOKEN, FACT_END_TOKEN]


def assert_special_tokens_exist(
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        required_tokens: list[str],
        source_path: str,
) -> None:
    """Assert that all required tokens are present in the tokenizer's added vocabulary.

    Raises ValueError if any token is missing, which means it was never added during training.

    We check ``get_added_vocab()`` (a dict of token → id) rather than ``all_special_tokens``
    because transformers v5 no longer auto-populates ``all_special_tokens`` from the
    ``additional_special_tokens`` field of v4-era ``special_tokens_map.json`` files; the
    added-vocab view is stable across both saved formats and is what actually determines
    whether the token ID resolves to a dedicated vocabulary entry.
    """
    added_vocab = tokenizer.get_added_vocab()
    for token in required_tokens:
        if token not in added_vocab:
            raise ValueError(
                f"Special token {token!r} not found in tokenizer loaded from {source_path!r}. "
                f"Expected a pretrained LMLM checkpoint with special tokens already in the vocabulary."
            )


@dataclass
class RetrieverTokenIds:
    """Resolved token IDs for LMLM-retriever special tokens."""
    fact_start: int
    fact_end: int
    fact_q: int  # Aliased to fact_start when the checkpoint was trained with use_same_fact_q_token=True

    @classmethod
    def from_tokenizer(cls, tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast) -> "RetrieverTokenIds":
        fact_start = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
        # <FACT-q> is only a distinct token when use_same_fact_q_token=False at training time;
        # otherwise it aliases to <FACT> (fact_start). We look at the added-vocab rather than
        # `all_special_tokens` because v5 may not preserve the latter for v4-era checkpoints.
        if FACT_Q_TOKEN in tokenizer.get_added_vocab():
            fact_q = tokenizer.convert_tokens_to_ids(FACT_Q_TOKEN)
        else:
            fact_q = fact_start
        return cls(
            fact_start=fact_start,
            fact_end=tokenizer.convert_tokens_to_ids(FACT_END_TOKEN),
            fact_q=fact_q,
        )


@dataclass
class RetrieverCheckpoint:
    """Loaded LMLM-retriever model and tokenizer."""
    model: AutoModelForCausalLM
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast
    token_ids: RetrieverTokenIds


def load_retriever_tokenizer(
        checkpoint_path: str,
        trust_remote_code: bool = False,
) -> tuple[PreTrainedTokenizer | PreTrainedTokenizerFast, RetrieverTokenIds]:
    """Load the tokenizer from an LMLM-retriever checkpoint and assert special tokens exist.

    No tokens are added and no embedding resize is performed.
    """
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert_special_tokens_exist(tokenizer, _RETRIEVER_SPECIAL_TOKENS, checkpoint_path)
    return tokenizer, RetrieverTokenIds.from_tokenizer(tokenizer)


def load_retriever_checkpoint(
        checkpoint_path: str,
        torch_dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = False,
        attn_implementation: Optional[str] = "flash_attention_2",
        device: str | torch.device = "cuda",
) -> RetrieverCheckpoint:
    """Load a trained LMLM-retriever model and tokenizer.

    The tokenizer is expected to already contain the special tokens
    (saved during training). No tokens are added and no embedding resize
    is performed.

    Args:
        checkpoint_path: Path to the checkpoint directory.
        torch_dtype: Model weight dtype.
        trust_remote_code: Whether to trust remote code for model/tokenizer.
        attn_implementation: Attention implementation (e.g. "flash_attention_2").
        device: Device to place model on.

    Returns:
        RetrieverCheckpoint containing model, tokenizer, and token IDs.
    """
    tokenizer, token_ids = load_retriever_tokenizer(checkpoint_path, trust_remote_code)

    # --- Model ---
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint_path,
        dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
    )
    model.to(device)
    model.eval()

    return RetrieverCheckpoint(
        model=model,
        tokenizer=tokenizer,
        token_ids=token_ids,
    )
