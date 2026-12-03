"""
Data preparation utilities for question-only generator training.

This module handles the conversion of annotated texts into question generation samples.
Each fact in a text becomes a separate training sample where the model learns to
generate the question for a specific fact ID.

Data format:
- Input context: Obama was born on <FACT>1<FACT_ID>August 4, 1961</FACT> in <FACT>2<FACT_ID>Honolulu</FACT>.
- Prompt: What is the question for <FACT>2<FACT_ID>?
- Answer: where was obama born?
"""

import re
from pathlib import Path
from typing import List, Tuple, Optional, NamedTuple

import pandas as pd
from datasets import Dataset
from loguru import logger
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast, PreTrainedModel

from annotation.common import extract_annotations, FACT_TAG_PATTERN
from annotation.training.dataset_utils import (
    load_generative_dataset,
    remove_non_faithful_samples,
    FACT_START_TOKEN,
    FACT_END_TOKEN,
)
from annotation.training.question_generator.config import QuestionFilteringConfig

FACT_ID_TOKEN = "<FACT_ID>"
DOC_SEP_TOKEN = "<DOC_SEP>"

QUESTION_GENERATOR_TOKENS = [FACT_START_TOKEN, FACT_END_TOKEN, FACT_ID_TOKEN, DOC_SEP_TOKEN]


class QuestionSample(NamedTuple):
    """A single question generation sample."""
    sample_id: str
    context_with_ids: str
    fact_id: int
    question: str
    answer: Optional[str] = None


def add_fact_ids_to_annotated_text(annotated_text: str) -> Tuple[str, List[Tuple[int, str, str, Optional[str]]]]:
    """
    Convert annotated text to format with fact IDs and extract questions and answers.
    
    Transforms: <FACT q="some question" a="some answer">content</FACT>
    To:         <FACT>1<FACT_ID>content</FACT>
    
    Args:
        annotated_text: Text with <FACT q="..." a="...">...</FACT> tags
        
    Returns:
        Tuple of:
        - Text with <FACT>ID<FACT_ID>content</FACT> format
        - List of (fact_id, content, question, answer) tuples. answer is None if no a= attribute.
    """
    facts_info = []
    result_parts = []
    current_pos = 0
    fact_id = 1

    for match in FACT_TAG_PATTERN.finditer(annotated_text):
        result_parts.append(annotated_text[current_pos:match.start()])

        question = match.group(1)
        answer = match.group(2)
        content = match.group(3)

        result_parts.append(f"{FACT_START_TOKEN}{fact_id}{FACT_ID_TOKEN}{content}{FACT_END_TOKEN}")

        if question is not None:
            facts_info.append((fact_id, content, question, answer))

        fact_id += 1
        current_pos = match.end()

    result_parts.append(annotated_text[current_pos:])

    return "".join(result_parts), facts_info


def remove_questions_and_add_fact_ids(annotated_text: str) -> str:
    """
    Remove questions from fact tags and add enumerated fact IDs.
    
    Transforms: <FACT q="some question">content</FACT>
    To:         <FACT>1<FACT_ID>content</FACT>
    
    This is used at inference time when we have MLM output (spans only)
    and want to prepare the context for question generation.
    
    Args:
        annotated_text: Text with <FACT q="...">...</FACT> or <FACT>...</FACT> tags
        
    Returns:
        Text with <FACT>ID<FACT_ID>content</FACT> format
    """
    context_with_ids, _ = add_fact_ids_to_annotated_text(annotated_text)
    return context_with_ids


def create_question_prompt(fact_id: int) -> str:
    """Create the prompt asking for a specific fact's question."""
    return f"What is the question for {FACT_START_TOKEN}{fact_id}{FACT_ID_TOKEN}?"


def validate_prompt_template(template: str) -> None:
    """
    Validate that a prompt template has {context} at the very start.
    
    This is required because we split the prompt at {context} and insert DOC_SEP_TOKEN
    between the document and the rest of the prompt.
    
    Args:
        template: Prompt template string with {context} and {fact_id} placeholders
        
    Raises:
        ValueError: If {context} is not at the start of the template
    """
    if not template.startswith("{context}"):
        raise ValueError(
            f"Prompt template must start with '{{context}}' placeholder. "
            f"Got template starting with: {template[:50]!r}..."
        )


DEFAULT_USER_PROMPT_TEMPLATE = f"{{context}}\n\nWhat is the question for {FACT_START_TOKEN}{{fact_id}}{FACT_ID_TOKEN}?"
validate_prompt_template(DEFAULT_USER_PROMPT_TEMPLATE)


def build_prompt_suffix(
        fact_id: int,
        user_prompt_template: Optional[str] = None,
) -> str:
    """
    Build the prompt suffix (the part after DOC_SEP_TOKEN) for a fact.
    
    This extracts the portion of the prompt after {context} and formats it with the fact_id.
    Used by both training and inference to ensure consistent formatting.
    
    Args:
        fact_id: The fact ID to generate a question for
        user_prompt_template: Optional custom template. If None, uses default.
        
    Returns:
        The prompt suffix string (everything after {context})
    """
    if user_prompt_template:
        validate_prompt_template(user_prompt_template)
        return user_prompt_template.split("{context}", maxsplit=1)[-1].format(fact_id=fact_id)
    else:
        return DEFAULT_USER_PROMPT_TEMPLATE.split("{context}")[-1].format(fact_id=fact_id)


def format_user_content_with_doc_sep(
        context: str,
        fact_id: int,
        user_prompt_template: Optional[str] = None,
) -> str:
    """
    Format the full user content with DOC_SEP_TOKEN between context and prompt.
    
    Structure: {context}{DOC_SEP_TOKEN}{prompt_suffix}
    
    This ensures consistent formatting between training and inference.
    
    Args:
        context: The document context (with fact IDs)
        fact_id: The fact ID to generate a question for
        user_prompt_template: Optional custom template. If None, uses default.
        
    Returns:
        Formatted user content string
    """
    suffix = build_prompt_suffix(fact_id, user_prompt_template)
    return f"{context}{DOC_SEP_TOKEN}{suffix}"


def expand_annotated_text_to_question_samples(
        sample_id: str,
        annotated_text: str,
) -> List[QuestionSample]:
    """
    Expand a single annotated text into multiple question generation samples.
    
    Each fact with a question in the text becomes a separate sample.
    
    Args:
        sample_id: Original sample ID
        annotated_text: Text with <FACT q="...">...</FACT> tags
        
    Returns:
        List of QuestionSample, one for each fact with a question
    """
    context_with_ids, facts_info = add_fact_ids_to_annotated_text(annotated_text)

    samples = []
    for fact_id, content, question, answer in facts_info:
        samples.append(QuestionSample(
            sample_id=f"{sample_id}_fact{fact_id}",
            context_with_ids=context_with_ids,
            fact_id=fact_id,
            question=question,
            answer=answer,
        ))

    return samples


def _filter_leaky_questions(
        facts_info: List[Tuple[int, str, str, Optional[str]]],
        annotated_text: str,
        leakage_threshold: float,
        lookahead_window: int,
) -> List[Tuple[int, str, str, Optional[str]]]:
    """
    Filter out (fact_id, content, question, answer) tuples whose questions have future fact leakage.

    Args:
        facts_info: List of (fact_id, content, question, answer) tuples
        annotated_text: Original annotated text with <FACT q="...">...</FACT> tags
        leakage_threshold: Leakage ratio threshold passed to future_fact_leakage_metric
        lookahead_window: Lookahead window passed to future_fact_leakage_metric

    Returns:
        Filtered list with leaky questions removed
    """
    from annotation.annotation_metrics import future_fact_leakage_metric

    annotations, _ = extract_annotations(annotated_text)
    result = future_fact_leakage_metric(annotations, leakage_threshold, lookahead_window)
    leaky_indices = {la.annotation_index for la in result['leaky_annotations']}
    return [(fid, content, q, a) for fid, content, q, a in facts_info if (fid - 1) not in leaky_indices]


def prepare_question_generator_dataset(
        dataset_path: Path,
        filter_non_faithful: bool = True,
        max_edit_distance: Optional[float] = None,
        question_filtering: Optional[QuestionFilteringConfig] = None,
        train_on_facts_without_answers: bool = True,
        enable_logging: bool = False,
) -> Dataset:
    """
    Load and prepare compact dataset for question generator training.
    
    Returns a memory-efficient format where each document is stored once with
    a list of (fact_id, question) pairs. No context duplication.
    
    Args:
        dataset_path: Path to the dataset JSON file or sharded directory
        filter_non_faithful: Whether to filter out non-faithful samples
        max_edit_distance: Maximum edit distance threshold for filtering
        enable_logging: Whether to log progress messages
        
    Returns:
        Dataset with columns:
        - 'sample_id': Original sample ID
        - 'context_with_ids': Document with fact IDs (stored once per document)
        - 'fact_ids': List of fact IDs with questions
        - 'questions': List of questions (parallel to fact_ids)
    """
    from annotation.annotation_metrics import word_level_edit_distance

    df = load_generative_dataset(dataset_path)
    initial_count = len(df)
    if enable_logging:
        logger.info(f"Loaded {initial_count} samples from {dataset_path}")

    if filter_non_faithful:
        df = remove_non_faithful_samples(df)
        if enable_logging:
            logger.info(f"After filtering non-faithful: {len(df)} samples")

    if max_edit_distance is not None:
        df['_annotations_and_text'] = df['annotated_text'].apply(extract_annotations)
        df['_stripped_text'] = df['_annotations_and_text'].apply(lambda x: x[1])

        df['_edit_distance'] = df.apply(
            lambda row: word_level_edit_distance(
                labels=([], row['text']),
                preds=([], row['_stripped_text']),
                normalize=max_edit_distance < 1,
            ),
            axis=1
        )

        df = df.loc[df['_edit_distance'] <= max_edit_distance].copy()
        if enable_logging:
            logger.info(f"After filtering by max edit distance ({max_edit_distance}): {len(df)} samples")

        df = df.drop(columns=['_annotations_and_text', '_stripped_text', '_edit_distance'])

    # Apply the function to create a tuple column
    df['context_ids_and_facts'] = df['annotated_text'].apply(add_fact_ids_to_annotated_text)
    df['context_with_ids'] = df['context_ids_and_facts'].apply(lambda x: x[0])
    df['facts_info'] = df['context_ids_and_facts'].apply(lambda x: x[1])

    if question_filtering is not None:
        before_count = df['facts_info'].apply(len).sum()
        df['facts_info'] = df.apply(
            lambda row: _filter_leaky_questions(
                row['facts_info'], row['annotated_text'],
                question_filtering.leakage_threshold,
                question_filtering.lookahead_window,
            ),
            axis=1,
        )
        if enable_logging:
            after_count = df['facts_info'].apply(len).sum()
            logger.info(
                f"After filtering leaky questions: {after_count} questions "
                f"(removed {before_count - after_count})"
            )

    df = df.loc[df['facts_info'].apply(lambda x: bool(x))]
    df['fact_ids'] = df['facts_info'].apply(lambda x: [f[0] for f in x])
    df['questions'] = df['facts_info'].apply(lambda x: [f[2] for f in x])
    # answers: use paraphrased answer if available, else fall back to fact span content
    df['answers'] = df['facts_info'].apply(lambda x: [f[3] if f[3] is not None else f[1] for f in x])

    # Log facts that used fact span as answer fallback
    total_facts = df['questions'].apply(len).sum()
    facts_with_paraphrased = df['facts_info'].apply(lambda x: sum(1 for f in x if f[3] is not None)).sum()
    if enable_logging:
        logger.info(f"Facts with paraphrased answers: {facts_with_paraphrased}/{total_facts} "
                    f"({total_facts - facts_with_paraphrased} using fact span as answer fallback)")

    if not train_on_facts_without_answers:
        # Filter out facts that had no paraphrased answer (only keep those with original a= attribute)
        def filter_facts_with_paraphrased_answers(row):
            filtered = [
                (fid, q, a) for fid, q, a, info in
                zip(row['fact_ids'], row['questions'], row['answers'], row['facts_info'])
                if info[3] is not None
            ]
            if not filtered:
                return pd.Series({'fact_ids': [], 'questions': [], 'answers': []})
            fids, qs, ans = zip(*filtered)
            return pd.Series({'fact_ids': list(fids), 'questions': list(qs), 'answers': list(ans)})

        df[['fact_ids', 'questions', 'answers']] = df.apply(filter_facts_with_paraphrased_answers, axis=1)
        df = df.loc[df['fact_ids'].apply(lambda x: bool(x))]
        if enable_logging:
            remaining = df['questions'].apply(len).sum()
            logger.info(f"After filtering facts without paraphrased answers: {remaining} facts remain")

    # Calculate total questions
    total_questions = df['questions'].apply(len).sum()

    df = df[['id', 'context_with_ids', 'fact_ids', 'questions', 'answers']].copy()

    if enable_logging:
        logger.info(f"Created compact questions dataset: {len(df)} documents, {total_questions} total questions")

    return Dataset.from_pandas(df, preserve_index=False)


def insert_questions_into_context(
        context_with_ids: str,
        fact_id_to_question: dict[int, str],
        fact_id_to_answer: Optional[dict[int, str]] = None,
) -> str:
    """
    Insert generated questions (and optionally answers) back into the context with fact IDs.
    
    Transforms: <FACT>1<FACT_ID>content</FACT>
    To:         <FACT q="generated question">content</FACT>
    Or:         <FACT q="generated question" a="generated answer">content</FACT>
    
    Args:
        context_with_ids: Text with <FACT>ID<FACT_ID>content</FACT> format
        fact_id_to_question: Mapping from fact ID to generated question
        fact_id_to_answer: Optional mapping from fact ID to generated answer
        
    Returns:
        Text with <FACT q="..." a="...">...</FACT> format
    """
    if fact_id_to_answer is None:
        fact_id_to_answer = {}

    pattern = rf'{re.escape(FACT_START_TOKEN)}(\d+){re.escape(FACT_ID_TOKEN)}([^<]*){re.escape(FACT_END_TOKEN)}'

    def replace_match(match):
        fact_id = int(match.group(1))
        content = match.group(2)

        question = fact_id_to_question.get(fact_id)
        answer = fact_id_to_answer.get(fact_id)
        if question is not None:
            attrs = f' q="{question}"'
            if answer is not None:
                attrs += f' a="{answer}"'
            return f'<FACT{attrs}>{content}</FACT>'
        else:
            return f'<FACT>{content}</FACT>'

    return re.sub(pattern, replace_match, context_with_ids)


def count_facts_in_context(context_with_ids: str) -> int:
    """Count the number of facts in a context with fact IDs."""
    pattern = rf'{re.escape(FACT_START_TOKEN)}\d+{re.escape(FACT_ID_TOKEN)}'
    return len(re.findall(pattern, context_with_ids))


def has_qa_special_tokens(tokenizer) -> bool:
    """
    Return True if the tokenizer has <QUESTION> and <ANSWER> in its added vocabulary.

    This is the case for question-generator models trained with the new Q+A output format.
    Legacy models that output plain question text will return False.

    We read from ``get_added_vocab()`` rather than ``all_special_tokens`` because
    transformers v5 does not preserve the latter for v4-era checkpoints.
    """
    from annotation.training.dataset_utils import QUESTION_START_TOKEN, ANSWER_START_TOKEN
    added_vocab = tokenizer.get_added_vocab()
    return QUESTION_START_TOKEN in added_vocab and ANSWER_START_TOKEN in added_vocab


def is_valid_new_format_qa_output(generated_text: str) -> bool:
    """
    Validate a generated output from a question-generator model that uses the new
    <QUESTION>/<ANSWER> special-token format.

    Returns True only if the text contains both:
    - A properly formed <QUESTION>non-empty content</QUESTION> span
    - A properly formed <ANSWER>non-empty content</ANSWER> span
    """
    from annotation.training.dataset_utils import (
        QUESTION_START_TOKEN,
        QUESTION_END_TOKEN,
        ANSWER_START_TOKEN,
        ANSWER_END_TOKEN,
    )

    text = generated_text.strip()
    if not text:
        return False

    q_start = text.find(QUESTION_START_TOKEN)
    q_end = text.find(QUESTION_END_TOKEN)
    if q_start == -1 or q_end == -1 or q_end <= q_start:
        return False
    if not text[q_start + len(QUESTION_START_TOKEN):q_end].strip():
        return False

    a_start = text.find(ANSWER_START_TOKEN)
    a_end = text.find(ANSWER_END_TOKEN)
    if a_start == -1 or a_end == -1 or a_end <= a_start:
        return False
    if not text[a_start + len(ANSWER_START_TOKEN):a_end].strip():
        return False

    return True


def parse_generated_qa_output(generated_text: str) -> Tuple[str, Optional[str]]:
    """
    Parse the generated Q+A output from the question generator model.
    
    The model outputs either:
    - <QUESTION>question</QUESTION><ANSWER>answer</ANSWER>
    - <QUESTION>question</QUESTION>  (no answer)
    - Plain question text (legacy format, no tags)
    
    Args:
        generated_text: Raw text generated by the question generator model
        
    Returns:
        Tuple of (question, answer). answer is None if not present.
    """
    from annotation.training.dataset_utils import (
        QUESTION_START_TOKEN,
        QUESTION_END_TOKEN,
        ANSWER_START_TOKEN,
        ANSWER_END_TOKEN,
    )

    text = generated_text.strip()

    # Try to parse <QUESTION>...</QUESTION> format
    q_start = text.find(QUESTION_START_TOKEN)
    q_end = text.find(QUESTION_END_TOKEN)

    if q_start != -1 and q_end != -1:
        question = text[q_start + len(QUESTION_START_TOKEN):q_end].strip()

        # Try to parse <ANSWER>...</ANSWER>
        a_start = text.find(ANSWER_START_TOKEN, q_end)
        a_end = text.find(ANSWER_END_TOKEN, q_end)
        if a_start != -1 and a_end != -1:
            answer = text[a_start + len(ANSWER_START_TOKEN):a_end].strip()
            return question, answer
        return question, None

    # Legacy format: plain text is the question
    return text, None


def add_question_generator_tokens_to_tokenizer(
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        model: PreTrainedModel,
        enable_logging: bool,
) -> dict[str, int]:
    special_tokens = {"additional_special_tokens": QUESTION_GENERATOR_TOKENS}
    num_added = tokenizer.add_special_tokens(special_tokens)

    if num_added > 0:
        model.resize_token_embeddings(max(len(tokenizer), model.model.embed_tokens.num_embeddings))
        if enable_logging:
            logger.info(f"Added {num_added} special tokens and resized embeddings to {len(tokenizer)}")

    token_ids = {
        "fact_start": tokenizer.convert_tokens_to_ids(FACT_START_TOKEN),
        "fact_end": tokenizer.convert_tokens_to_ids(FACT_END_TOKEN),
        "fact_id_token": tokenizer.convert_tokens_to_ids(FACT_ID_TOKEN),
        "doc_sep": tokenizer.convert_tokens_to_ids(DOC_SEP_TOKEN),
    }

    return token_ids
