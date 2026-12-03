"""Shared helpers for eval generation scripts."""

import json
import re
from pathlib import Path
from typing import Optional

from annotation.training.dataset_utils import (
    FACT_END_TOKEN,
    FACT_START_TOKEN,
)


# <|db_entity|>...<|db_end|> markup carried by the baseline generator's raw_text.
_DB_BLOCK_RE = re.compile(r"<\|db_entity\|>.*?<\|db_end\|>", re.DOTALL)
_DB_INCOMPLETE_RE = re.compile(r"<\|db_entity\|>.*", re.DOTALL)
_DB_TOKENS = ("<|db_entity|>", "<|db_relationship|>", "<|db_return|>", "<|db_end|>")


def _strip_db_markup(text: str) -> str:
    """Eval-side <|db_*|> stripper for scorers (score_popqa.py / score_trex.py).

    Removes complete and incomplete db blocks plus any stray db tokens, leaving
    whitespace for the caller to collapse.  Distinct from the generator's
    ``_strip_db_blocks`` in ``vllm_lmlm_baseline_generate.py``: that one collapses
    whitespace itself (``" ".join(text.split())``), whereas this one substitutes
    ``" "`` for blocks but defers the final collapse to the caller's
    ``_clean_continuation``.
    """
    text = _DB_BLOCK_RE.sub(" ", text)
    # Strip any incomplete block that never got a <|db_end|>.
    text = _DB_INCOMPLETE_RE.sub(" ", text)
    for tok in _DB_TOKENS:
        text = text.replace(tok, "")
    return text


def load_prompts(prompts_path: Path) -> list[str]:
    """Load prompts from a JSONL file. Each line: {"prompt": "..."}."""
    prompts = []
    with prompts_path.open("r") as f:
        for line in f:
            line = line.strip()
            if line:
                data = json.loads(line)
                prompts.append(data["prompt"])
    return prompts


# SentencePiece marker for "leading space" — present at the start of word-piece
# tokens like "▁the".  Llama / T5 / mT5 / NLLB use this convention.
_SP_LEADING_SPACE = "▁"


def decode_continuation(tokenizer, token_ids: list[int]) -> str:
    """Decode generated tokens as a continuation of preceding text.

    SentencePiece-based decoders (Llama et al.) strip the leading ``▁`` marker
    from the first token of every decode call, dropping the word boundary that
    should appear between the prompt and the continuation.  Concatenating the
    raw decode to the prompt then produces e.g. ``"is" + "the" → "isthe"``
    instead of ``"is the"``.  This helper restores the missing leading space
    when the first generated token is a ``▁``-prefixed piece.
    """
    if not token_ids:
        return ""
    decoded = tokenizer.decode(list(token_ids), skip_special_tokens=False)
    first_piece = tokenizer.convert_ids_to_tokens([token_ids[0]])[0] or ""
    if first_piece.startswith(_SP_LEADING_SPACE) and not decoded.startswith(" "):
        decoded = " " + decoded
    return decoded


def count_content_tokens(
        token_ids: list[int],
        tokenizer=None,
        *,
        fact_start_id: Optional[int] = None,
        fact_end_id: Optional[int] = None,
) -> int:
    """Count model-generated content tokens: tokens that are *not* part of
    retrieval scaffolding.

    Skips the fact block by skipping tokens between <FACT> (inclusive) and
    </FACT> (inclusive), which covers both the asker's
    <FACT>question</QUESTION>answer</FACT> and the retriever's <FACT>answer</FACT>
    in one rule. The in-text fact span after </FACT> is counted as content.

    Args:
        token_ids: Token IDs to count over (typically the generated suffix,
                   i.e. tokens after the prompt).
        tokenizer: HF tokenizer used to resolve the special-token IDs when
                   they are not passed in directly.
        fact_start_id: Pre-resolved <FACT> token id (optional). When given
                       alongside *fact_end_id*, *tokenizer* is not needed.
        fact_end_id: Pre-resolved </FACT> token id (optional).

    Returns:
        Number of content tokens.
    """
    if fact_start_id is None:
        fact_start_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
    if fact_end_id is None:
        fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)

    in_skip = False
    n = 0
    for tid in token_ids:
        if tid == fact_start_id:
            in_skip = True
            continue
        if tid == fact_end_id:
            in_skip = False
            continue
        if in_skip:
            continue
        n += 1
    return n
