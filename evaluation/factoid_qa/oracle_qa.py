#!/usr/bin/env python3
"""Shared formatting and scoring for oracle-context factual QA."""

import re
import string
from collections import Counter


def prompt_text(row):
    """Serialize an oracle context and question into the evaluated answer prefix."""
    return f"Context:{row['context']}\nQuestion:{row['query']}\nAnswer:"


def normalize_answer(text):
    """Lowercase text and normalize articles, punctuation, and whitespace for QA scoring."""
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction, answers):
    """Return whether the normalized prediction matches any accepted reference answer."""
    pred = normalize_answer(prediction)
    return any(pred == normalize_answer(answer) for answer in answers)


def token_f1(prediction, answers):
    """Return the maximum normalized token-overlap F1 across reference answers."""
    pred_tokens = normalize_answer(prediction).split()
    best = 0.0
    for answer in answers:
        gold_tokens = normalize_answer(answer).split()
        common = Counter(pred_tokens) & Counter(gold_tokens)
        overlap = sum(common.values())
        if not pred_tokens or not gold_tokens:
            score = float(pred_tokens == gold_tokens)
        elif overlap == 0:
            score = 0.0
        else:
            precision = overlap / len(pred_tokens)
            recall = overlap / len(gold_tokens)
            score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


def clean_generation(text):
    """Keep the first answer line before a new question or context marker."""
    text = str(text).strip()
    for marker in ("\n", "Question:", "Context:"):
        if marker in text:
            text = text.split(marker, 1)[0]
    return text.strip()
