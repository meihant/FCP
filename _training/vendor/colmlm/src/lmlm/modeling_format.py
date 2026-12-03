"""LMLM v2 modeling-format converters and token constants.

This module owns the LMLM-specific encoding of fact annotations used by all
LMLM training/eval code. It is intentionally decoupled from
``src/annotation/`` (which retains its own legacy fact-token constants used
by the annotator pipeline).

v2 modeling format per fact:
    <FACT> ( question </QUESTION> )? ( answer )? </FACT> ( span )

The in-text fact span sits AFTER ``</FACT>`` (and before the next ``<FACT>``
or end-of-string).
"""

import re

from annotation.common import FACT_TAG_PATTERN

FACT_START_TOKEN = "<FACT>"
FACT_END_TOKEN = "</FACT>"
QUESTION_END_TOKEN = "</QUESTION>"

ALL_ANNOTATION_TOKENS = [
    FACT_START_TOKEN, FACT_END_TOKEN, QUESTION_END_TOKEN,
]

# v2 modeling format: <FACT> ( question </QUESTION> )? ( answer )? </FACT> ( span )
# The span is everything up to the next <FACT> or end-of-string.
_LLM_FORMAT_PATTERN = re.compile(
    r"<FACT>"
    r"(?:([^<]*)</QUESTION>)?"
    r"([^<]*)"
    r"</FACT>"
    r"([^<]*)",
    re.DOTALL,
)


def to_llm_format(annotated_text: str, include_answers: bool = False) -> str:
    """
    Convert original annotation format to v2 modeling-compatible format.

    Transforms: <FACT q="some question">content</FACT>
    To:         <FACT>some question</QUESTION></FACT>content   (include_answers=False)

    When include_answers=True, also adds the retrieved answer between
    </QUESTION> and </FACT>:
    To:         <FACT>some question</QUESTION>some answer</FACT>content

    Without a q= attribute (and include_answers=True):
    To:         <FACT>some answer</FACT>content

    If no a= attribute is present, the fact span content is used as the answer.
    In all cases, the in-text fact span (content) sits OUTSIDE the
    <FACT>...</FACT> block.

    Args:
        annotated_text: Text with <FACT q="..." a="...">...</FACT> tags
        include_answers: Whether to include the retrieved answer in the
            <FACT>...</FACT> block.

    Returns:
        Text with v2 modeling format.
    """
    def replace_match(match):
        question = match.group(1)  # Will be None if no q attribute
        answer = match.group(2)  # Will be None if no a attribute
        content = match.group(3)

        parts: list[str] = [FACT_START_TOKEN]
        if question is not None:
            parts.append(f"{question}{QUESTION_END_TOKEN}")
        if include_answers:
            # When no answer attribute, use the fact span content as the answer
            if answer is None:
                answer = content
            parts.append(answer)
        parts.append(FACT_END_TOKEN)
        parts.append(content)  # in-text span now sits OUTSIDE the block
        return "".join(parts)

    return FACT_TAG_PATTERN.sub(replace_match, annotated_text)


def from_llm_format(llm_text: str) -> str:
    """
    Convert v2 modeling-format text back to original annotation format.

    Transforms: <FACT>some question</QUESTION>some answer</FACT>content
    To:         <FACT q="some question" a="some answer">content</FACT>

    The in-text span ``content`` sits AFTER ``</FACT>`` (and before the next
    ``<FACT>`` or end-of-string).

    Also handles <FACT>answer</FACT>content (no question — retriever shape)
    and <FACT></FACT>content (no answer/question).

    Args:
        llm_text: Text with v2 modeling format.

    Returns:
        Text with <FACT q="..." a="...">...</FACT> format.
    """
    def replace_match(match):
        question = match.group(1)  # Will be None if no </QUESTION> separator
        answer = match.group(2) if match.group(2) else None
        span = match.group(3)

        attrs = ""
        if question is not None:
            attrs += f' q="{question}"'
        if answer:
            attrs += f' a="{answer}"'

        return f"<FACT{attrs}>{span}</FACT>"

    return _LLM_FORMAT_PATTERN.sub(replace_match, llm_text)
