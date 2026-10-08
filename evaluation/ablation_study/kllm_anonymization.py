#!/usr/bin/env python3
"""Deterministic document-local entity anonymization for KLLM pretraining."""

from __future__ import annotations

import hashlib
import random
import string
from dataclasses import dataclass
from typing import Iterable, Sequence


ANONYMIZED_TYPES = frozenset(
    {
        "PERSON", "NORP", "FAC", "ORG", "GPE", "LOC", "PRODUCT",
        "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE",
    }
)
TYPE_ALIASES = {"FACILITY": "FAC", "ORGANIZATION": "ORG", "LOCATION": "LOC"}


def build_identifier_tokens(seed: int = 42, count: int = 100, length: int = 10) -> tuple[str, ...]:
    """Build the paper's fixed pool of semantically meaningless identity tokens."""
    rng = random.Random(seed)
    alphabet = string.ascii_uppercase + string.digits
    tokens: list[str] = []
    seen: set[str] = set()
    while len(tokens) < count:
        token = "".join(rng.choice(alphabet) for _ in range(length))
        if token not in seen:
            seen.add(token)
            tokens.append(token)
    return tuple(tokens)


IDENTIFIER_TOKENS = build_identifier_tokens()
ENTITY_TYPE_TOKENS = tuple(f"<{label}>" for label in sorted(ANONYMIZED_TYPES))
IDENTIFIER_SPECIAL_TOKENS = tuple(f"<KID_{token}>" for token in IDENTIFIER_TOKENS)
KLLM_SPECIAL_TOKENS = ENTITY_TYPE_TOKENS + IDENTIFIER_SPECIAL_TOKENS


@dataclass(frozen=True)
class EntitySpan:
    start: int
    end: int
    label: str
    text: str
    score: float | None = None


def _surface_key(text: str) -> str:
    # The paper guarantees repeated-mention consistency within a document but
    # performs no entity linking/coreference resolution. Exact normalized surface
    # matching is a deterministic approximation of that specification.
    """Normalize an entity surface for within-record identity reuse."""
    return " ".join(text.split()).casefold()


def anonymize_text(
    text: str,
    spans: Iterable[EntitySpan],
    identifier_tokens: Sequence[str] = IDENTIFIER_SPECIAL_TOKENS,
) -> tuple[str, list[dict]]:
    """Replace non-overlapping named-entity spans and return an audit mapping."""
    candidates: list[EntitySpan] = []
    for span in spans:
        label = TYPE_ALIASES.get(span.label.upper(), span.label.upper())
        if label not in ANONYMIZED_TYPES:
            continue
        if not (0 <= span.start < span.end <= len(text)):
            continue
        surface = text[span.start:span.end]
        if not surface.strip():
            continue
        candidates.append(EntitySpan(span.start, span.end, label, surface, span.score))

    # Prefer the longest/highest-confidence span at a shared/overlapping location.
    candidates.sort(key=lambda x: (x.start, -(x.end - x.start), -(x.score or 0.0)))
    selected: list[EntitySpan] = []
    cursor = -1
    for span in candidates:
        if span.start < cursor:
            continue
        selected.append(span)
        cursor = span.end

    mapping: dict[tuple[str, str], str] = {}
    audit: list[dict] = []
    pieces: list[str] = []
    cursor = 0
    next_identifier = 0
    for span in selected:
        key = (span.label, _surface_key(span.text))
        identifier = mapping.get(key)
        if identifier is None:
            if next_identifier >= len(identifier_tokens):
                # Deterministically reuse the pool only in the exceptional case
                # of more than 100 distinct named entities in one document.
                digest = hashlib.sha256(repr(key).encode("utf-8")).digest()
                identifier = identifier_tokens[int.from_bytes(digest[:8], "big") % len(identifier_tokens)]
            else:
                identifier = identifier_tokens[next_identifier]
                next_identifier += 1
            mapping[key] = identifier

        placeholder = f"<{span.label}> {identifier}"
        pieces.extend((text[cursor:span.start], placeholder))
        audit.append(
            {
                "start": span.start,
                "end": span.end,
                "label": span.label,
                "surface": span.text,
                "placeholder": placeholder,
                "score": span.score,
            }
        )
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces), audit
