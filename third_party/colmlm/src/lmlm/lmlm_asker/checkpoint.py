"""Utilities for loading trained LMLM-asker checkpoints for inference."""

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

from lmlm.modeling_format import ALL_ANNOTATION_TOKENS
from lmlm.generate import AnnotationTokenIds
from lmlm.colmlm.checkpoint import assert_special_tokens_exist


def load_asker_tokenizer(
        checkpoint_path: str,
        trust_remote_code: bool = False,
) -> tuple[PreTrainedTokenizer | PreTrainedTokenizerFast, AnnotationTokenIds]:
    """Load the tokenizer from an LMLM-asker checkpoint and assert special tokens exist.

    No tokens are added and no embedding resize is performed. The checkpoint
    is expected to have all annotation special tokens already in the vocabulary
    (saved during training).

    Args:
        checkpoint_path: Path to the checkpoint directory.
        trust_remote_code: Whether to trust remote code for the tokenizer.

    Returns:
        (tokenizer, AnnotationTokenIds) with resolved token IDs.
    """
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    assert_special_tokens_exist(tokenizer, ALL_ANNOTATION_TOKENS, checkpoint_path)
    return tokenizer, AnnotationTokenIds.from_tokenizer(tokenizer)
