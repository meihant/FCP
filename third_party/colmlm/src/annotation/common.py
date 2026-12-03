import re
from pathlib import Path
from typing import NamedTuple, Optional, Tuple, List

from datasets import Dataset

# ---------------------------------------------------------------------------
# Shared FACT-tag regex patterns
# All code that parses <FACT q="..." a="...">...</FACT> should use these.
# ---------------------------------------------------------------------------

# Full tag: captures (1) optional q value, (2) optional a value, (3) content
# Uses .*? (lazy) instead of [^"]* so that " characters inside attribute
# values are handled correctly via backtracking.
FACT_TAG_PATTERN = re.compile(
    r'<FACT(?:\s+q="(.*?)")?(?:\s+a="(.*?)")?\s*>(.*?)</FACT>',
    re.DOTALL,
)

# Opening tag only (non-capturing attributes) — useful for stripping / replacing.
FACT_OPEN_TAG_PATTERN = re.compile(
    r'<FACT(?:\s+q=".*?")?(?:\s+a=".*?")?\s*>',
    re.DOTALL,
)


class Annotation(NamedTuple):
    span_start: int
    span_end: int
    annotated_text: str
    annotation_question: Optional[str]
    annotation_answer: Optional[str]


def extract_annotations(annotated_text: str) -> Tuple[List[Annotation], str]:
    """
    Extract annotations from text containing <FACT q=...>...</FACT> tags.

    Args:
        annotated_text: The text with <FACT q=...>...</FACT> tags

    Returns:
        A tuple of (list of Annotation named tuples, stripped text without tags)

    The span positions in Annotation correspond to positions in the original untagged text.
    """
    annotations = []
    stripped_text = ""

    current_pos = 0
    offset = 0  # Track position offset due to removed tags

    for match in FACT_TAG_PATTERN.finditer(annotated_text):
        # Add text before this match to stripped text
        stripped_text += annotated_text[current_pos:match.start()]

        question = match.group(1)  # Will be None if q attribute doesn't exist
        answer = match.group(2)  # Will be None if a attribute doesn't exist
        fact_text = match.group(3)

        # Calculate span positions in the original text
        span_start = match.start() - offset
        span_end = span_start + len(fact_text)

        annotations.append(Annotation(
            span_start=span_start,
            span_end=span_end,
            annotated_text=fact_text,
            annotation_question=question,
            annotation_answer=answer,
        ))

        # Add the fact text (without tags) to stripped text
        stripped_text += fact_text

        # Update offset to account for removed tags
        tag_overhead = len(match.group(0)) - len(fact_text)
        offset += tag_overhead

        current_pos = match.end()

    # Add remaining text after last match
    stripped_text += annotated_text[current_pos:]

    return annotations, stripped_text


def remove_questions_from_fact_tags(annotated_text: str) -> str:
    """
    Remove all question attributes from <FACT> tags, leaving only the tags.
    
    Args:
        annotated_text: The text with <FACT q=...>...</FACT> tags
    
    Returns:
        The text with <FACT>...</FACT> tags (without q attributes)
    
    Example:
        Input: '<FACT q="What is this?">some text</FACT>'
        Output: '<FACT>some text</FACT>'
    """

    def _keep_content_only(match: re.Match) -> str:
        return f'<FACT>{match.group(3)}</FACT>'

    return FACT_TAG_PATTERN.sub(_keep_content_only, annotated_text)


def add_unique_ids_to_dataset(dataset: Dataset, existing_id_col: Optional[str], new_id_col: str,
                              num_proc: int = 16) -> Dataset:
    if existing_id_col is not None:
        id_fn = lambda ids, idxs: {new_id_col: [f"{xid}_{idx}" for xid, idx in zip(ids, idxs)]}
    else:
        id_fn = lambda idx: {new_id_col: str(idx)}

    dataset = dataset.map(id_fn, with_indices=True, num_proc=num_proc, desc=f"Adding unique id column to dataset",
                          batched=True, batch_size=1000,
                          input_columns=[existing_id_col] if existing_id_col is not None else [])
    return dataset


def take_last_parts_of_path(pathlike: str | Path, nparts: int):
    path = Path(pathlike)
    return path.parts[-nparts:]
