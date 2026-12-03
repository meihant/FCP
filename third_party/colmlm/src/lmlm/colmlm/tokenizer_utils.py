"""Tokenizer utilities for LMLM pretraining.

Handles special token setup, parsing annotated text with <FACT> tags,
and tokenization of text and questions for training.
"""

import re
from dataclasses import dataclass
from typing import Optional

from transformers import AutoTokenizer, PreTrainedTokenizer, PreTrainedTokenizerFast

from annotation.common import FACT_TAG_PATTERN

FACT_START_TOKEN = "<FACT>"
FACT_END_TOKEN = "</FACT>"
FACT_Q_TOKEN = "<FACT-q>"


@dataclass
class ParsedFact:
    """A single parsed fact span from annotated text."""
    span_text: str
    question: Optional[str]
    answer: Optional[str]


@dataclass
class ParsedSample:
    """Result of parsing an annotated text sample."""
    clean_text_with_fact_tokens: str  # Text with <FACT>...</FACT> but no q= attributes
    facts: list[ParsedFact]


def parse_annotated_text(annotated_text: str) -> ParsedSample:
    """Parse annotated text into clean text with fact tokens and extracted questions.

    Input:  'Stefan Gierowski (<FACT q="When born?" a="May 21, 1925">21 May 1925</FACT>) was...'
    Output: clean_text = 'Stefan Gierowski (<FACT>May 21, 1925</FACT>21 May 1925) was...'
            facts = [ParsedFact(span_text='21 May 1925', question='When born?', answer='May 21, 1925')]

    When no a= attribute, the fact span content is used as the answer.
    """
    facts: list[ParsedFact] = []
    clean_text = FACT_TAG_PATTERN.sub(_make_replacer(facts), annotated_text)
    return ParsedSample(clean_text_with_fact_tokens=clean_text, facts=facts)


def _make_replacer(facts_list: list[ParsedFact]):
    """Create a regex replacement function that also collects facts."""

    def replacer(match: re.Match) -> str:
        question = match.group(1)  # None if no q= attribute
        answer = match.group(2)  # None if no a= attribute
        span_text = match.group(3)

        # When no answer attribute, use the fact span content as the answer
        if answer is None:
            answer = span_text

        facts_list.append(ParsedFact(span_text=span_text, question=question, answer=answer))
        # v2 format: <FACT>answer</FACT>span (in-text span sits OUTSIDE the block)
        return f"{FACT_START_TOKEN}{answer}{FACT_END_TOKEN}{span_text}"

    return replacer


def setup_tokenizer(
        model_name_or_path: str,
        use_same_fact_q_token: bool,
        trust_remote_code: bool = False,
) -> tuple[PreTrainedTokenizer | PreTrainedTokenizerFast, int, int, int]:
    """Load tokenizer and add LMLM special tokens.

    Returns:
        (tokenizer, fact_start_id, fact_end_id, fact_q_id)
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, trust_remote_code=trust_remote_code
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    special_tokens = [FACT_START_TOKEN, FACT_END_TOKEN]
    if not use_same_fact_q_token:
        special_tokens.append(FACT_Q_TOKEN)

    tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})

    fact_start_id = tokenizer.convert_tokens_to_ids(FACT_START_TOKEN)
    fact_end_id = tokenizer.convert_tokens_to_ids(FACT_END_TOKEN)

    if use_same_fact_q_token:
        fact_q_id = fact_start_id
    else:
        fact_q_id = tokenizer.convert_tokens_to_ids(FACT_Q_TOKEN)

    return tokenizer, fact_start_id, fact_end_id, fact_q_id


@dataclass
class TokenizedLMLMSample:
    """A fully tokenized LMLM training sample."""
    # Main text
    input_ids: list[int]
    labels: list[int]  # -100 for masked positions (inside answer spans)
    attention_mask: list[int]
    fact_positions: list[int]  # Indices of <FACT> tokens in input_ids
    fact_start_label_mask: list[int]  # 1 at positions where the label is <FACT>, 0 elsewhere
    answer_content_mask: list[int]  # 1 at answer content positions (between <FACT> and </FACT>), 0 elsewhere
    rest_mask: list[int]  # 1 at every trained token outside <FACT>/</FACT> (incl. in-text fact spans), 0 elsewhere

    # Questions (one per fact, in order matching fact_positions)
    question_input_ids: list[list[int]]  # Each question's token ids
    question_attention_masks: list[list[int]]
    question_fact_q_positions: list[int]  # Position of <FACT-q> in each question

    # Metadata
    sample_id: str
    num_facts: int
    num_facts_with_questions: int


def _find_prefix_boundary_token_idx(text: str, offset_mapping: list[tuple[int, int]]) -> int | None:
    """Token index *after* the first '?' in ``text``.

    Returns None when the text contains no '?' or no token covers it. The
    boundary is the index of the token immediately following the one whose
    char span contains the '?', so the '?' token itself is excluded from the
    range that callers will mask.
    """
    qmark_char = text.find("?")
    if qmark_char < 0:
        return None
    for i, (s, e) in enumerate(offset_mapping):
        if s <= qmark_char < e:
            return i + 1
    return None


def tokenize_sample(
        annotated_text: str,
        sample_id: str,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        fact_start_id: int,
        fact_end_id: int,
        fact_q_id: int,
        max_seq_length: int,
        max_question_length: int,
        mask_question_prefix: bool = False,
        question_prompt_template: Optional[str] = None,
) -> TokenizedLMLMSample:
    """Tokenize a single annotated text sample for LMLM training.

    Samples with no <FACT> tags are still returned (with empty fact-related
    fields); the caller decides whether to use them for NTP-only training.

    Args:
        annotated_text: Text with <FACT q="..." a="...">...</FACT> tags
        sample_id: Unique sample identifier
        tokenizer: Tokenizer with LMLM special tokens added
        fact_start_id: Token id of <FACT>
        fact_end_id: Token id of </FACT>
        fact_q_id: Token id of <FACT-q> (may equal fact_start_id)
        max_seq_length: Maximum sequence length for the main text
        max_question_length: Maximum sequence length for questions
        mask_question_prefix: If True, set labels=-100 for every token at or before
            the first '?' character (the '?' token itself is excluded from training).
            Inputs (input_ids/attention_mask) are unchanged. Requires a fast tokenizer.
        question_prompt_template: Optional template string wrapping the question
            prefix, with exactly one ``{question}`` placeholder. When set (and
            ``mask_question_prefix`` is True and the document contains a '?'),
            the pre-text is prepended and the post-text is inserted right after
            the '?'. The full pre + question + post range is masked from the
            loss. Requires a fast tokenizer.
    """
    parsed = parse_annotated_text(annotated_text)

    # Optionally wrap the question prefix with a prompt template. To match the
    # exact tokenization that the model will see at generation time, the prompt
    # ("pre-text + question + post-text") is tokenized *independently* from the
    # document continuation, then their token ids are concatenated. Tokenizing
    # the wrapped string in one shot would let the post-text's last char merge
    # into a compound token with the start of the continuation, which would
    # never appear that way at inference.
    #
    # Cross-field validation (mask_question_prefix=True + single ``{question}``
    # in the template) is enforced by ``DataConfig.__post_init__``.
    prompt_token_count = 0
    if (
            mask_question_prefix
            and question_prompt_template is not None
            and (qmark_char := parsed.clean_text_with_fact_tokens.find("?")) >= 0
    ):
        pre_text, post_text = question_prompt_template.split("{question}", 1)
        prompt_text = (
            pre_text + parsed.clean_text_with_fact_tokens[: qmark_char + 1] + post_text
        )
        # Strip leading whitespace from the continuation: the template's
        # post-text already supplies the desired separator (e.g. "\nA: "), so
        # any whitespace inherited from the document right after '?' would
        # both duplicate that separator and risk a leading-space token that
        # the model wouldn't see at generation time.
        rest_text = parsed.clean_text_with_fact_tokens[qmark_char + 1:].lstrip()

        prompt_encoding = tokenizer(
            prompt_text,
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=True,
            return_attention_mask=True,
        )
        prompt_ids = list(prompt_encoding["input_ids"])
        prompt_mask = list(prompt_encoding["attention_mask"])
        prompt_token_count = len(prompt_ids)

        rest_budget = max_seq_length - prompt_token_count
        if rest_budget > 0:
            rest_encoding = tokenizer(
                rest_text,
                truncation=True,
                max_length=rest_budget,
                add_special_tokens=False,
                return_attention_mask=True,
            )
            input_ids = prompt_ids + list(rest_encoding["input_ids"])
            attention_mask = prompt_mask + list(rest_encoding["attention_mask"])
        else:
            input_ids = prompt_ids[:max_seq_length]
            attention_mask = prompt_mask[:max_seq_length]
        # Offset mapping is unused on this branch — the loss-mask boundary is
        # the prompt token count itself, since the prompt was tokenized as a
        # standalone unit.
        offset_mapping = None
    else:
        # Tokenize the clean text (with <FACT>/</FACT> tokens as special tokens)
        encoding = tokenizer(
            parsed.clean_text_with_fact_tokens,
            truncation=True,
            max_length=max_seq_length,
            add_special_tokens=True,
            return_attention_mask=True,
            return_offsets_mapping=mask_question_prefix,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        offset_mapping = encoding.get("offset_mapping") if mask_question_prefix else None

    # Append a trained EOS at the natural end of content. Llama/SmolLM-style
    # tokenizers don't add EOS via add_special_tokens, and pad_token == eos_token
    # in setup_tokenizer, so without this the model never sees an EOS with a
    # non--100 label. Only append when there is room left in the budget and the
    # tokenizer didn't already append one.
    if (
            len(input_ids) < max_seq_length
            and tokenizer.eos_token_id is not None
            and (len(input_ids) == 0 or input_ids[-1] != tokenizer.eos_token_id)
    ):
        input_ids = list(input_ids) + [tokenizer.eos_token_id]
        attention_mask = list(attention_mask) + [1]
        if offset_mapping is not None:
            offset_mapping = list(offset_mapping) + [(0, 0)]

    # Build labels: standard causal LM labels with masking inside the
    # teacher-forced retrieved-answer region.
    # v2 layout per fact: <FACT> answer </FACT> span
    # - tokens strictly between <FACT> and </FACT> (answer_content): labels=-100
    # - </FACT>: ignored in loss (labels=-100). The token is force-decoded by
    #   the generation system, so training it is wasted optimization signal.
    # - every other token (in-text fact span + tokens outside any fact block):
    #   trained, all logged under rest_mask. The in-text span has no closing
    #   tag so we don't attempt to demarcate it separately.
    labels = list(input_ids)
    fact_positions: list[int] = []
    fact_start_label_mask = [0] * len(input_ids)
    answer_content_mask = [0] * len(input_ids)
    rest_mask = [0] * len(input_ids)

    # State: one of "rest", "in_answer" (between <FACT> and </FACT>).
    state = "rest"
    for i, token_id in enumerate(input_ids):
        if token_id == fact_start_id:
            fact_positions.append(i)
            state = "in_answer"
        elif token_id == fact_end_id:
            labels[i] = -100
            state = "rest"
        elif state == "in_answer":
            labels[i] = -100
            answer_content_mask[i] = 1
        else:
            rest_mask[i] = 1

    # Mark positions where the LABEL (next token) is <FACT> — for tracking <FACT> prediction loss
    for i in range(len(input_ids) - 1):
        if input_ids[i + 1] == fact_start_id:
            fact_start_label_mask[i] = 1

    # Optionally mask out the question-prefix tokens from the loss. When a
    # prompt template was applied, the prompt was tokenized as a standalone
    # unit (so its boundary is exactly ``prompt_token_count``); otherwise we
    # locate the boundary character-wise from the offset mapping.
    if mask_question_prefix:
        if prompt_token_count > 0:
            boundary = prompt_token_count
        elif offset_mapping is not None:
            boundary = _find_prefix_boundary_token_idx(
                parsed.clean_text_with_fact_tokens, offset_mapping,
            )
        else:
            boundary = None
        if boundary is not None:
            for i in range(min(boundary, len(input_ids))):
                labels[i] = -100
                rest_mask[i] = 0

    # Collect all questions to tokenize in a single batch.
    all_question_texts: list[str] = []
    question_indices: list[int] = []  # Maps batch index to fact index

    num_included_facts = min(len(parsed.facts), len(fact_positions))
    for fact_idx in range(num_included_facts):
        fact = parsed.facts[fact_idx]
        if fact.question is not None:
            question_indices.append(fact_idx)
            all_question_texts.append(fact.question)

    # Batch tokenize all questions at once
    if all_question_texts:
        batch_encoding = tokenizer(
            all_question_texts,
            truncation=True,
            max_length=max_question_length - 1,  # Reserve space for <FACT-q>
            add_special_tokens=False,
            return_attention_mask=True,
        )
        batch_input_ids = batch_encoding["input_ids"]
        batch_attention_masks = batch_encoding["attention_mask"]
    else:
        batch_input_ids = []
        batch_attention_masks = []

    # Distribute results back to per-fact structures
    question_input_ids: list[list[int]] = [[] for _ in range(num_included_facts)]
    question_attention_masks: list[list[int]] = [[] for _ in range(num_included_facts)]
    question_fact_q_positions: list[int] = [-1] * num_included_facts

    batch_idx = 0
    # Process main questions
    for fact_idx in question_indices:
        q_ids = batch_input_ids[batch_idx] + [fact_q_id]
        q_mask = batch_attention_masks[batch_idx] + [1]
        question_input_ids[fact_idx] = q_ids
        question_attention_masks[fact_idx] = q_mask
        question_fact_q_positions[fact_idx] = len(q_ids) - 1
        batch_idx += 1

    facts_with_questions = len(question_indices)

    num_facts = len(fact_positions)

    return TokenizedLMLMSample(
        input_ids=input_ids,
        labels=labels,
        attention_mask=attention_mask,
        fact_positions=fact_positions,
        fact_start_label_mask=fact_start_label_mask,
        answer_content_mask=answer_content_mask,
        rest_mask=rest_mask,
        question_input_ids=question_input_ids,
        question_attention_masks=question_attention_masks,
        question_fact_q_positions=question_fact_q_positions,
        sample_id=sample_id,
        num_facts=num_facts,
        num_facts_with_questions=facts_with_questions,
    )
