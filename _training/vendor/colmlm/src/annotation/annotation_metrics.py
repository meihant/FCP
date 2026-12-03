import bisect
import itertools
import multiprocessing
import os
import string
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from typing import NamedTuple, List, Tuple, Optional, Dict, Union, Callable

import nltk
import numpy as np
import pandas as pd
import regex
import torch
from Levenshtein import distance as levenshtein_distance
from bert_score import BERTScorer
from nltk.corpus import stopwords
from tqdm.auto import tqdm

from annotation.common import Annotation, extract_annotations

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')


class MatcherType(Enum):
    """Types of span matchers available."""
    IOU = "iou"
    TOKEN_F1 = "token_f1"
    EXACT_MATCH = "exact_match"


class ScorerType(Enum):
    """Types of scoring functions available."""
    IOU = "iou"
    TOKEN_F1 = "token_f1"
    EXACT_MATCH = "exact_match"


@dataclass
class SpanMetricConfig:
    """Configuration for a single span metric computation.
    
    Attributes:
        name: Unique name for this metric (used as key in results)
        matcher_type: Type of matcher to use for candidate selection
        scorer_type: Type of scorer to use for computing the final score
        threshold: Optional threshold for binary scoring (1 if score >= threshold, else 0)
    """
    name: str
    matcher_type: MatcherType
    scorer_type: ScorerType
    threshold: Optional[float] = None


@dataclass
class BertScoreConfig:
    """Configuration for BERTScore computation on questions.
    
    Attributes:
        matcher_type: Type of matcher to use for finding matching spans
        scorer_type: Type of scorer to use for match quality assessment
        match_threshold: Minimum match score required to include a question pair.
                        If best match score < threshold, the pair is excluded.
        bert_model: Model to use for BERTScore
        bertscore_kwargs: Additional kwargs to pass to BERTScorer
    """
    matcher_type: MatcherType = MatcherType.TOKEN_F1
    scorer_type: ScorerType = ScorerType.TOKEN_F1
    match_threshold: Optional[float] = None
    bert_model: str = "microsoft/deberta-large-mnli"
    bertscore_kwargs: Dict = field(default_factory=dict)


@dataclass
class MetricsConfig:
    """Complete configuration for annotation metrics computation.
    
    Attributes:
        span_metrics: List of span metric configurations to compute
        bertscore_config: Configuration for BERTScore (None to disable)
    """
    span_metrics: List[SpanMetricConfig] = field(default_factory=list)
    bertscore_config: Optional[BertScoreConfig] = None


# Default configurations matching current behavior
def default_token_matching_metrics() -> List[SpanMetricConfig]:
    """Default span metrics for token-matching mode."""
    return [
        SpanMetricConfig("token_f1", MatcherType.TOKEN_F1, ScorerType.TOKEN_F1),
    ]


def default_span_matching_metrics() -> List[SpanMetricConfig]:
    """Default span metrics for span-matching (IoU) mode."""
    return [
        SpanMetricConfig("token_f1", MatcherType.IOU, ScorerType.TOKEN_F1),
    ]


def default_bertscore_config() -> BertScoreConfig:
    """Default BERTScore configuration (no match threshold)."""
    return BertScoreConfig()


def _calculate_iou(span1: Annotation, span2: Annotation) -> float:
    """
    Calculate Intersection over Union (IoU) between two spans.
    
    Args:
        span1: First annotation span
        span2: Second annotation span
        
    Returns:
        IoU value between 0.0 and 1.0
    """
    # Calculate intersection
    intersection_start = max(span1.span_start, span2.span_start)
    intersection_end = min(span1.span_end, span2.span_end)
    intersection = max(0, intersection_end - intersection_start)

    # Calculate union
    union_start = min(span1.span_start, span2.span_start)
    union_end = max(span1.span_end, span2.span_end)
    union = union_end - union_start

    # Calculate IoU
    if union == 0:
        return 0.0
    return intersection / union


def word_level_edit_distance(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        normalize: bool = True
) -> Union[float, Dict[str, float]]:
    """
    Calculate word-level edit distance between original text and stripped annotated text.
    
    Args:
        labels: Tuple of (annotations, stripped_text) from ground truth
        preds: Tuple of (annotations, stripped_text) from predictions
        normalize: If True, normalize by the number of words in the original text
        
    Returns:
        Edit distance (normalized if normalize=True), or dict with both raw and normalized
    """
    _, original_text = labels
    _, predicted_stripped_text = preds

    # Tokenize into words
    original_words = original_text.split()
    predicted_words = predicted_stripped_text.split()

    # Calculate edit distance at word level
    edit_dist = levenshtein_distance(original_words, predicted_words)

    if normalize:
        # Normalize by the number of words in original text
        num_words = len(original_words)
        normalized_dist = edit_dist / num_words if num_words > 0 else 0.0
        return normalized_dist
    else:
        return float(edit_dist)


def _matching_score(
        source_spans: List[Annotation],
        target_spans: List[Annotation],
        matching_fn: Callable[[Annotation, Annotation], float],
        scoring_fn: Callable[[Annotation, Annotation], float]
) -> float:
    """
    Calculate average matching score for source spans against target spans.
    
    For each source span, find the target span with best matching score,
    then evaluate with the scoring function.
    
    Args:
        source_spans: Spans to evaluate
        target_spans: Spans to match against
        matching_fn: Function to find best match between spans
        scoring_fn: Function to score the matched pair
        
    Returns:
        Average score across all source spans
    """
    if len(source_spans) == 0:
        return 1.0 if len(target_spans) == 0 else 0.0

    scores = []
    for source_span in source_spans:
        if len(target_spans) == 0:
            scores.append(0.0)
            continue

        # Find the target span with best matching score
        best_target_span = max(
            target_spans,
            key=lambda target_span: matching_fn(source_span, target_span)
        )

        # Score the matched pair
        score = scoring_fn(source_span, best_target_span)
        scores.append(score)

    return sum(scores) / len(scores)


def span_precision(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        iou_threshold: Optional[float] = None
) -> float:
    """
    Calculate span-level precision using IoU matching.
    
    For each predicted span, find the ground truth span with maximal IoU.
    If iou_threshold is provided, the score is binary (1 if IoU >= threshold, 0 otherwise).
    Otherwise, use the IoU value directly as the score.
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text)
        preds: Tuple of (predicted annotations, stripped_text)
        iou_threshold: Optional threshold for binary matching (e.g., 0.5)
        
    Returns:
        Average precision score across all predicted spans
    """
    label_annotations, _ = labels
    pred_annotations, _ = preds

    # Scoring function: IoU, optionally binarized
    def scoring_fn(pred_span: Annotation, label_span: Annotation) -> float:
        iou = _calculate_iou(pred_span, label_span)
        if iou_threshold is not None:
            return 1.0 if iou >= iou_threshold else 0.0
        return iou

    return _matching_score(pred_annotations, label_annotations, _calculate_iou, scoring_fn)


def span_recall(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        iou_threshold: Optional[float] = None
) -> float:
    """
    Calculate span-level recall using IoU matching.
    
    For each ground truth span, find the predicted span with maximal IoU.
    If iou_threshold is provided, the score is binary (1 if IoU >= threshold, 0 otherwise).
    Otherwise, use the IoU value directly as the score.
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text)
        preds: Tuple of (predicted annotations, stripped_text)
        iou_threshold: Optional threshold for binary matching (e.g., 0.5)
        
    Returns:
        Average recall score across all ground truth spans
    """
    # Recall is precision with swapped roles
    return span_precision(preds, labels, iou_threshold)


def _normalize_text(s: str) -> str:
    """
    Normalize text for SQuAD-style evaluation.
    Removes articles, punctuation, and extra whitespace, and lowercases.
    """

    def remove_articles(text):
        return regex.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def _f1_single(prediction: str, ground_truth: str) -> Tuple[float, float, float]:
    """
    Calculate F1, precision, and recall for a single prediction-ground_truth pair.
    
    Returns:
        Tuple of (f1, precision, recall)
    """
    prediction_tokens = _normalize_text(prediction).split()
    ground_truth_tokens = _normalize_text(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = 1.0 * num_same / len(prediction_tokens) if len(prediction_tokens) > 0 else 0.0
    recall = 1.0 * num_same / len(ground_truth_tokens) if len(ground_truth_tokens) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return f1, precision, recall


def _em_single(prediction: str, ground_truth: str) -> float:
    """
    Calculate exact match for a single prediction-ground_truth pair.
    
    Returns:
        1.0 if exact match after normalization, 0.0 otherwise
    """
    return float(_normalize_text(prediction) == _normalize_text(ground_truth))


def token_f1_precision(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        matching_fn: Optional[Callable[[Annotation, Annotation], float]] = None,
        f1_threshold: Optional[float] = None
) -> float:
    """
    Calculate token-level F1 precision for annotated text spans.
    
    For each predicted annotation, finds the best matching ground truth annotation,
    then computes word-level F1 on the annotated text.
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text)
        preds: Tuple of (predicted annotations, stripped_text)
        matching_fn: Optional function to compute matching score between two annotations.
                     If None, uses F1 score on the annotated text for matching.
        f1_threshold: Optional threshold to binarize F1 scores (e.g., 0.5)
        
    Returns:
        Average token-level F1 precision across all predicted spans
    """
    label_annotations, _ = labels
    pred_annotations, _ = preds

    # Default matching function: use F1 score on annotated text
    if matching_fn is None:
        matching_fn = lambda span1, span2: _f1_single(span1.annotated_text, span2.annotated_text)[0]

    # Scoring function: F1 score, optionally binarized
    def scoring_fn(pred_span: Annotation, label_span: Annotation) -> float:
        f1, _, _ = _f1_single(pred_span.annotated_text, label_span.annotated_text)
        if f1_threshold is not None:
            return 1.0 if f1 >= f1_threshold else 0.0
        return f1

    return _matching_score(pred_annotations, label_annotations, matching_fn, scoring_fn)


def token_f1_recall(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        matching_fn: Optional[Callable[[Annotation, Annotation], float]] = None,
        f1_threshold: Optional[float] = None
) -> float:
    """
    Calculate token-level F1 recall for annotated text spans.
    
    For each ground truth annotation, finds the best matching predicted annotation,
    then computes word-level F1 on the annotated text.
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text)
        preds: Tuple of (predicted annotations, stripped_text)
        matching_fn: Optional function to compute matching score between two annotations.
                     If None, uses F1 score on the annotated text for matching.
        f1_threshold: Optional threshold to binarize F1 scores (e.g., 0.5)
        
    Returns:
        Average token-level F1 recall across all ground truth spans
    """
    # Recall is precision with swapped roles
    return token_f1_precision(preds, labels, matching_fn, f1_threshold)


def token_em_precision(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        matching_fn: Optional[Callable[[Annotation, Annotation], float]] = None
) -> float:
    """
    Calculate token-level exact match precision for annotated text spans.
    
    For each predicted annotation, finds the best matching ground truth annotation,
    then checks if the annotated text matches exactly (after normalization).
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text)
        preds: Tuple of (predicted annotations, stripped_text)
        matching_fn: Optional function to compute matching score between two annotations.
                     If None, uses exact match on the annotated text for matching.
        
    Returns:
        Average token-level exact match precision across all predicted spans
    """
    label_annotations, _ = labels
    pred_annotations, _ = preds

    # Default matching function: use exact match on annotated text
    if matching_fn is None:
        matching_fn = lambda span1, span2: _em_single(span1.annotated_text, span2.annotated_text)

    # Scoring function: exact match
    scoring_fn = lambda pred_span, label_span: _em_single(pred_span.annotated_text, label_span.annotated_text)

    return _matching_score(pred_annotations, label_annotations, matching_fn, scoring_fn)


def token_em_recall(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        matching_fn: Optional[Callable[[Annotation, Annotation], float]] = None
) -> float:
    """
    Calculate token-level exact match recall for annotated text spans.
    
    For each ground truth annotation, finds the best matching predicted annotation,
    then checks if the annotated text matches exactly (after normalization).
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text)
        preds: Tuple of (predicted annotations, stripped_text)
        matching_fn: Optional function to compute matching score between two annotations.
                     If None, uses exact match on the annotated text for matching.
        
    Returns:
        Average token-level exact match recall across all ground truth spans
    """
    # Recall is precision with swapped roles
    return token_em_precision(preds, labels, matching_fn)


@dataclass
class BertScoreResult:
    """Result of BERTScore computation including metadata."""
    score: Optional[float]  # None if no valid pairs
    num_pairs: int  # Number of question pairs included in computation


def question_bertscore_precision(
        pred_annotations: List[Annotation],
        label_matcher: "SpanMatcher",
        bertscorer: Optional[BERTScorer],
        match_threshold: Optional[float] = None,
) -> BertScoreResult:
    """
    Calculate question quality precision using BERTScore F1.
    
    For each predicted annotation, finds the best matching ground truth annotation
    using the provided matcher, then compares their questions using 
    BERTScore F1 (batched for efficiency).
    
    Args:
        pred_annotations: List of predicted annotations
        label_matcher: SpanMatcher built on label annotations for efficient matching
        bertscorer: BERTScorer instance for computing scores
        match_threshold: Minimum match score to include a question pair.
                        If best match score < threshold, pair is excluded.
        
    Returns:
        BertScoreResult with average BERTScore F1 and count of included pairs
    """
    # Filter to only annotations with questions
    pred_with_questions = [ann for ann in pred_annotations if ann.annotation_question is not None]
    label_with_questions = [ann for ann in label_matcher.target_spans if ann.annotation_question is not None]

    if len(pred_with_questions) == 0 or len(label_with_questions) == 0:
        return BertScoreResult(score=None, num_pairs=0)

    # First pass: find all matches and collect question pairs (filtered by threshold)
    candidates = []
    references = []

    for pred_span in pred_with_questions:
        # Find the best matching ground truth span using efficient matcher
        best_label_span = label_matcher.find_best_match(pred_span)

        if best_label_span is None:
            continue

        # Check match quality threshold
        if match_threshold is not None:
            match_score = label_matcher._score(pred_span, best_label_span)
            if match_score < match_threshold:
                continue

        # Only include if label has a question
        if best_label_span.annotation_question is None:
            continue

        # Collect question pairs
        candidates.append(pred_span.annotation_question)
        references.append(best_label_span.annotation_question)

    if len(candidates) == 0:
        return BertScoreResult(score=None, num_pairs=0)

    _, _, F1 = bertscorer.score(candidates, references)

    return BertScoreResult(score=F1.mean().item(), num_pairs=len(candidates))


def question_bertscore_recall(
        label_annotations: List[Annotation],
        pred_matcher: "SpanMatcher",
        bertscorer: BERTScorer,
        match_threshold: Optional[float] = None,
) -> BertScoreResult:
    """
    Calculate question quality recall using BERTScore F1.
    
    For each ground truth annotation, finds the best matching predicted annotation
    using the provided matcher, then compares their questions using BERTScore F1.
    
    Args:
        label_annotations: List of ground truth annotations
        pred_matcher: SpanMatcher built on pred annotations for efficient matching
        bertscorer: BERTScorer instance for computing scores
        match_threshold: Minimum match score to include a question pair.
        
    Returns:
        BertScoreResult with average BERTScore F1 and count of included pairs
    """
    # Recall: for each label, find best pred match
    return question_bertscore_precision(label_annotations, pred_matcher, bertscorer, match_threshold)


def _compute_f1(precision: float, recall: float) -> float:
    """
    Compute F1 score from precision and recall.
    
    Args:
        precision: Precision value
        recall: Recall value
        
    Returns:
        F1 score, or 0.0 if both precision and recall are 0
    """
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_span_iou_metrics(
        labels: Tuple[List[Annotation], str],
        preds: Tuple[List[Annotation], str],
        iou_threshold: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compute span-level IoU metrics from annotation tuples.
    
    This is the shared function used by both training evaluation and
    post-hoc annotation evaluation to ensure consistent metrics.
    
    Args:
        labels: Tuple of (ground truth annotations, stripped_text) 
        preds: Tuple of (predicted annotations, stripped_text)
        iou_threshold: Optional threshold for binary matching (e.g., 0.5).
            If None, uses IoU value directly as the score (soft matching).
        
    Returns:
        Dict with 'span_iou_precision', 'span_iou_recall', 'span_iou_f1'
    """
    precision = span_precision(labels, preds, iou_threshold)
    recall = span_recall(labels, preds, iou_threshold)
    f1 = _compute_f1(precision, recall)

    return {
        "span_iou_precision": precision,
        "span_iou_recall": recall,
        "span_iou_f1": f1,
    }


class SpanMatcher(ABC):
    """
    Abstract base class for span matching strategies.
    
    Subclasses implement different matching/scoring strategies and can optionally
    provide indexed lookups for efficiency. The interface is unified - callers
    just use find_best_match() and score().
    """

    def __init__(self, target_spans: List[Annotation]):
        """
        Initialize matcher with target spans.
        
        Args:
            target_spans: Spans to match against
        """
        self.target_spans = target_spans
        self.matcher_fn = self._get_matcher_fn()
        self._build_index()

    @abstractmethod
    def _get_matcher_fn(self) -> Callable[[Annotation, Annotation], float]:
        """Get the matcher function for the matcher."""
        pass

    def _build_index(self) -> None:
        """Build an index for efficient candidate lookup. Override in subclass."""
        pass

    def _get_candidates(self, source_span: Annotation) -> List[Annotation]:
        """
        Get candidate target spans for matching.
        
        Default: return all spans (brute force O(n)).
        Override in subclass for indexed lookup.
        """
        return self.target_spans

    @abstractmethod
    def _score(self, source: Annotation, target: Annotation) -> float:
        """Score a source-target pair. Must be implemented by subclass."""
        pass

    def find_best_match(self, source_span: Annotation) -> Optional[Annotation]:
        """Find the best matching target span for a source span."""
        candidates = self._get_candidates(source_span)
        if not candidates:
            return None
        return max(candidates, key=lambda t: self.matcher_fn(source_span, t))

    def score_best_match(self, source_span: Annotation) -> float:
        """Find best match and return its score."""
        best = self.find_best_match(source_span)
        if best is None:
            return 0.0
        return self._score(source_span, best)


class IoUMatcher(SpanMatcher):
    """
    Matcher using IoU (Intersection over Union) with interval index.
    
    Uses binary search to efficiently find overlapping spans.
    Only spans that overlap can have non-zero IoU.
    
    Optionally accepts a custom scorer function for computing the final score
    (e.g., use IoU for candidate selection but token F1 for scoring).
    """

    def __init__(
            self,
            target_spans: List[Annotation],
            threshold: Optional[float] = None,
            scorer_fn: Optional[Callable[[Annotation, Annotation], float]] = None
    ):
        """
        Args:
            target_spans: Spans to match against
            threshold: Optional threshold for binary scoring (1 if score >= threshold, else 0)
            scorer_fn: Optional custom scoring function. If None, uses IoU.
        """
        self.threshold = threshold
        self.scorer_fn = scorer_fn
        super().__init__(target_spans)

    def _get_matcher_fn(self) -> Callable[[Annotation, Annotation], float]:
        return _calculate_iou

    def _build_index(self) -> None:
        """Build interval index with sorted starts and ends for efficient binary search."""
        if not self.target_spans:
            self._sorted_by_start = []
            self._starts = []
            self._ends = []
            return

        self._sorted_by_start = sorted(self.target_spans, key=lambda s: s.span_start)
        # assert there are no overlapping spans
        for i in range(len(self._sorted_by_start) - 1):
            assert self._sorted_by_start[i].span_end <= self._sorted_by_start[i + 1].span_start

        # Sort by start position for right bound search
        self._starts = [s.span_start for s in self._sorted_by_start]
        self._ends = [s.span_end for s in self._sorted_by_start]

    def _get_candidates(self, source_span: Annotation) -> List[Annotation]:
        """Find overlapping spans using binary search on both bounds."""
        if not self._sorted_by_start:
            return []

        query_start, query_end = source_span.span_start, source_span.span_end

        # A span overlaps if: span.start < query_end AND query_start < span.end
        # Right bound: find spans where span.start < query_end
        right_bound = bisect.bisect_right(self._starts, query_end)

        # Left bound: find spans where span.end > query_start
        left_bound = bisect.bisect_left(self._ends, query_start)
        return self._sorted_by_start[left_bound:right_bound]

    def _score(self, source: Annotation, target: Annotation) -> float:
        if self.scorer_fn is not None:
            score = self.scorer_fn(source, target)
        else:
            score = _calculate_iou(source, target)
        if self.threshold is not None:
            return 1.0 if score >= self.threshold else 0.0
        return score


class TokenF1Matcher(SpanMatcher):
    """
    Matcher using token-level F1 with inverted token index.
    
    Only spans sharing at least one token can have non-zero F1.
    Uses inverted index for O(1) candidate lookup per token.
    """

    def __init__(self, target_spans: List[Annotation], threshold: Optional[float] = None):
        """
        Args:
            target_spans: Spans to match against
            threshold: Optional threshold for binary scoring (1 if F1 >= threshold, else 0)
        """
        self.threshold = threshold
        super().__init__(target_spans)

    def _get_matcher_fn(self) -> Callable[[Annotation, Annotation], float]:
        return lambda x, y: _f1_single(x.annotated_text, y.annotated_text)[0]

    def _build_index(self) -> None:
        """Build inverted index mapping tokens to span indices."""
        self._token_to_indices: Dict[str, List[int]] = defaultdict(list)

        for idx, span in enumerate(self.target_spans):
            tokens = set(_normalize_text(span.annotated_text).split())
            for token in tokens:
                self._token_to_indices[token].append(idx)

    def _get_candidates(self, source_span: Annotation) -> List[Annotation]:
        """Find spans sharing at least one token."""
        if not self.target_spans:
            return []

        query_tokens = set(_normalize_text(source_span.annotated_text).split())
        if not query_tokens:
            return []

        candidate_indices = set()
        for token in query_tokens:
            if token in self._token_to_indices:
                candidate_indices.update(self._token_to_indices[token])

        return [self.target_spans[idx] for idx in candidate_indices]

    def _score(self, source: Annotation, target: Annotation) -> float:
        f1, _, _ = _f1_single(source.annotated_text, target.annotated_text)
        if self.threshold is not None:
            return 1.0 if f1 >= self.threshold else 0.0
        return f1


class ExactMatchMatcher(SpanMatcher):
    """
    Matcher using exact match with hash-based index.
    
    O(1) lookup since we know exactly what normalized text to look for.
    """

    def __init__(self, target_spans: List[Annotation]):
        super().__init__(target_spans)

    def _get_matcher_fn(self) -> Callable[[Annotation, Annotation], float]:
        return lambda x, y: _em_single(x.annotated_text, y.annotated_text)

    def _build_index(self) -> None:
        """Build hash map from normalized text to spans."""
        self._text_to_spans: Dict[str, List[Annotation]] = defaultdict(list)

        for span in self.target_spans:
            key = _normalize_text(span.annotated_text)
            self._text_to_spans[key].append(span)

    def _get_candidates(self, source_span: Annotation) -> List[Annotation]:
        """Direct hash lookup for exact matches."""
        key = _normalize_text(source_span.annotated_text)
        return self._text_to_spans.get(key, [])

    def _score(self, source: Annotation, target: Annotation) -> float:
        return _em_single(source.annotated_text, target.annotated_text)


def _token_f1_scorer(source: Annotation, target: Annotation) -> float:
    """Token F1 scorer function for use with IoUMatcher."""
    f1, _, _ = _f1_single(source.annotated_text, target.annotated_text)
    return f1


def _exact_match_scorer(source: Annotation, target: Annotation) -> float:
    """Exact match scorer function for use with IoUMatcher."""
    return _em_single(source.annotated_text, target.annotated_text)


def compute_matching_score(
        source_spans: List[Annotation],
        matcher: SpanMatcher
) -> float:
    """
    Compute average matching score for source spans against a matcher.
    
    Args:
        source_spans: Spans to evaluate
        matcher: Initialized SpanMatcher with target spans indexed
        
    Returns:
        Average score across all source spans (1.0 if both empty, 0.0 if source empty but target not)
    """
    if len(source_spans) == 0:
        return 1.0 if len(matcher.target_spans) == 0 else 0.0

    scores = [matcher.score_best_match(span) for span in source_spans]
    return sum(scores) / len(scores)


def _get_scorer_fn(scorer_type: ScorerType) -> Callable[[Annotation, Annotation], float]:
    """Get scorer function from scorer type."""
    if scorer_type == ScorerType.IOU:
        return _calculate_iou
    elif scorer_type == ScorerType.TOKEN_F1:
        return _token_f1_scorer
    elif scorer_type == ScorerType.EXACT_MATCH:
        return _exact_match_scorer
    else:
        raise ValueError(f"Unknown scorer type: {scorer_type}")


def _create_matcher(
        target_spans: List[Annotation],
        matcher_type: MatcherType,
        scorer_type: ScorerType,
        threshold: Optional[float] = None
) -> SpanMatcher:
    """Create a matcher from config parameters."""
    scorer_fn = _get_scorer_fn(scorer_type) if scorer_type != matcher_type_to_scorer(matcher_type) else None

    if matcher_type == MatcherType.IOU:
        return IoUMatcher(target_spans, threshold, scorer_fn)
    elif matcher_type == MatcherType.TOKEN_F1:
        return TokenF1Matcher(target_spans, threshold)
    elif matcher_type == MatcherType.EXACT_MATCH:
        return ExactMatchMatcher(target_spans)
    else:
        raise ValueError(f"Unknown matcher type: {matcher_type}")


def matcher_type_to_scorer(matcher_type: MatcherType) -> ScorerType:
    """Get the natural scorer type for a matcher type."""
    return ScorerType(matcher_type.value)


class AnnotationMetricsCalculator:
    """
    Comprehensive annotation metrics calculator.
    
    Computes metrics based on provided configuration.
    Uses indexed matching for efficient span comparison.
    """

    def __init__(self, config: MetricsConfig):
        """
        Initialize metrics calculator with configuration.
        
        Args:
            config: MetricsConfig specifying which metrics to compute
        """
        self.config = config
        self.bertscorer: Optional[BERTScorer] = None
        if config.bertscore_config is not None:
            self.bertscorer = BERTScorer(
                model_type=config.bertscore_config.bert_model,
                **config.bertscore_config.bertscore_kwargs
            )

    def compute_all(
            self,
            labels: Tuple[List[Annotation], str],
            preds: Tuple[List[Annotation], str]
    ) -> Dict[str, Union[float, Dict[str, float], None]]:
        """
        Compute annotation metrics based on configuration.
        
        Uses indexed matchers for efficient span comparison.
        
        Args:
            labels: Tuple of (ground truth annotations, stripped_text)
            preds: Tuple of (predicted annotations, stripped_text)
            
        Returns:
            Dict with metric names as keys and either float (for edit_distance) or
            dict with 'precision', 'recall', 'f1' as values. BERTScore includes
            'num_pairs_precision' and 'num_pairs_recall' counts.
        """
        results = {}
        label_annotations, _ = labels
        pred_annotations, _ = preds

        # Faithfulness metric (edit distance) - always computed
        results["edit_distance"] = word_level_edit_distance(labels, preds, normalize=True)

        # Compute each configured span metric
        num_preds = len(pred_annotations)
        num_refs = len(label_annotations)
        
        for metric_config in self.config.span_metrics:
            label_matcher = _create_matcher(
                label_annotations,
                metric_config.matcher_type,
                metric_config.scorer_type,
                metric_config.threshold
            )
            pred_matcher = _create_matcher(
                pred_annotations,
                metric_config.matcher_type,
                metric_config.scorer_type,
                metric_config.threshold
            )

            prec = compute_matching_score(pred_annotations, label_matcher)
            rec = compute_matching_score(label_annotations, pred_matcher)
            results[metric_config.name] = {
                "precision": prec,
                "recall": rec,
                "f1": _compute_f1(prec, rec),
                "num_preds": num_preds,
                "num_refs": num_refs,
            }

        # Question quality metrics (BERTScore)
        if self.config.bertscore_config is not None and self.bertscorer is not None:
            bs_config = self.config.bertscore_config
            label_bertscore_matcher = _create_matcher(
                label_annotations,
                bs_config.matcher_type,
                bs_config.scorer_type,
                None  # threshold handled separately for filtering
            )
            pred_bertscore_matcher = _create_matcher(
                pred_annotations,
                bs_config.matcher_type,
                bs_config.scorer_type,
                None
            )

            prec_result = question_bertscore_precision(
                pred_annotations, label_bertscore_matcher, self.bertscorer, bs_config.match_threshold
            )
            rec_result = question_bertscore_recall(
                label_annotations, pred_bertscore_matcher, self.bertscorer, bs_config.match_threshold
            )

            # Compute F1 only if both precision and recall have valid scores
            if prec_result.score is not None and rec_result.score is not None:
                f1 = _compute_f1(prec_result.score, rec_result.score)
            else:
                f1 = None

            results["question_bertscore"] = {
                "precision": prec_result.score,
                "recall": rec_result.score,
                "f1": f1,
                "num_pairs_precision": prec_result.num_pairs,
                "num_pairs_recall": rec_result.num_pairs,
            }

        return results


def aggregate_metrics(metrics_list: List[Dict]) -> Dict:
    """
    Compute both macro and micro averages for metric dictionaries.
    
    For metrics with precision/recall/f1 structure:
    - Macro: Simple average of per-document scores
    - Micro: Weighted average where precision is weighted by num_preds,
             recall by num_refs, and f1 is harmonic mean of micro precision/recall
    
    Args:
        metrics_list: List of metric dictionaries with the same structure
        
    Returns:
        Dictionary with 'macro' and 'micro' keys containing aggregated metrics
    """
    if not metrics_list:
        return {"macro": {}, "micro": {}}

    def _is_prf_dict(d: Dict) -> bool:
        """Check if dict has precision/recall/f1 structure with counts."""
        return (isinstance(d, dict) and 
                "precision" in d and "recall" in d and "f1" in d and
                ("num_preds" in d or "num_pairs_precision" in d))

    def _aggregate_macro(values_list):
        """Recursively compute macro average (simple mean)."""
        if not values_list:
            return None

        first_value = values_list[0]

        if isinstance(first_value, dict):
            result = {}
            for key in first_value.keys():
                sub_values = [v[key] for v in values_list if key in v]
                result[key] = _aggregate_macro(sub_values)
            return result
        else:
            valid_values = [v for v in values_list if v is not None]
            if not valid_values:
                return None
            return sum(valid_values) / len(valid_values)

    def _aggregate_micro(values_list):
        """Recursively compute micro average (weighted by counts)."""
        if not values_list:
            return None

        first_value = values_list[0]

        if isinstance(first_value, dict):
            if _is_prf_dict(first_value):
                # Handle precision/recall/f1 with weighting
                # Determine which count keys to use
                prec_weight_key = "num_preds" if "num_preds" in first_value else "num_pairs_precision"
                rec_weight_key = "num_refs" if "num_refs" in first_value else "num_pairs_recall"
                
                # Weighted precision
                prec_sum, prec_weight_sum = 0.0, 0
                for v in values_list:
                    p = v.get("precision")
                    w = v.get(prec_weight_key, 0)
                    if p is not None and w > 0:
                        prec_sum += p * w
                        prec_weight_sum += w
                micro_prec = prec_sum / prec_weight_sum if prec_weight_sum > 0 else None
                
                # Weighted recall
                rec_sum, rec_weight_sum = 0.0, 0
                for v in values_list:
                    r = v.get("recall")
                    w = v.get(rec_weight_key, 0)
                    if r is not None and w > 0:
                        rec_sum += r * w
                        rec_weight_sum += w
                micro_rec = rec_sum / rec_weight_sum if rec_weight_sum > 0 else None
                
                # F1 from micro precision and recall
                if micro_prec is not None and micro_rec is not None:
                    micro_f1 = _compute_f1(micro_prec, micro_rec)
                else:
                    micro_f1 = None
                
                return {
                    "precision": micro_prec,
                    "recall": micro_rec,
                    "f1": micro_f1,
                }
            else:
                # Nested dict without prf structure: recurse
                result = {}
                for key in first_value.keys():
                    sub_values = [v[key] for v in values_list if key in v]
                    result[key] = _aggregate_micro(sub_values)
                return result
        else:
            # Leaf value: just use macro average
            valid_values = [v for v in values_list if v is not None]
            if not valid_values:
                return None
            return sum(valid_values) / len(valid_values)

    return {
        "macro": _aggregate_macro(metrics_list),
        "micro": _aggregate_micro(metrics_list),
    }


@dataclass
class SampleProcessingArgs:
    """Arguments for processing a single sample."""
    key: str
    reference_extracted: Tuple[List[Annotation], str]
    pred_extracted: Tuple[List[Annotation], str]
    reference_edit_distance: float
    pred_edit_distance: float
    unfaithful_config: MetricsConfig
    faithful_config: Optional[MetricsConfig] = None


# Global cache for AnnotationMetricsCalculator instances in worker processes
# Using a simple dict with string keys for pickling compatibility
_metrics_calculator_cache: Dict[str, AnnotationMetricsCalculator] = {}


def _get_cached_calculator(config: MetricsConfig, cache_key: str) -> AnnotationMetricsCalculator:
    """Get or create a cached AnnotationMetricsCalculator."""
    if cache_key not in _metrics_calculator_cache:
        _metrics_calculator_cache[cache_key] = AnnotationMetricsCalculator(config)
    return _metrics_calculator_cache[cache_key]


def _process_single_sample(args: SampleProcessingArgs) -> Tuple[str, Dict, bool]:
    """
    Process a single sample with all metrics (for parallel execution).
    Uses cached AnnotationMetricsCalculator instances to avoid reloading BERT models.
    
    Args:
        args: SampleProcessingArgs containing all data needed to process one sample
    
    Returns:
        Tuple of (key, sample_results, is_faithful)
    """
    k = args.key
    ref_extracted = args.reference_extracted
    pred_extracted = args.pred_extracted
    ref_edit_dist = args.reference_edit_distance
    pred_edit_dist = args.pred_edit_distance

    # Get cached metrics calculators
    unfaithful_calculator = _get_cached_calculator(args.unfaithful_config, "unfaithful")

    sample_result = {
        'reference_edit_distance': ref_edit_dist,
        'pred_edit_distance': pred_edit_dist,
        'reference_future_leakage': future_fact_leakage_metric(ref_extracted[0]),
        'pred_future_leakage': future_fact_leakage_metric(pred_extracted[0]),
        'metrics_unfaithful': unfaithful_calculator.compute_all(ref_extracted, pred_extracted),
        'metrics_faithful': {}
    }

    is_faithful = ref_edit_dist == 0 and pred_edit_dist == 0
    if is_faithful and args.faithful_config is not None:
        faithful_calculator = _get_cached_calculator(args.faithful_config, "faithful")
        sample_result['metrics_faithful'] = faithful_calculator.compute_all(ref_extracted, pred_extracted)

    return k, sample_result, is_faithful


def _init_worker(counter: multiprocessing.Value, device_count: int) -> None:
    """
    Initialize worker process with a specific GPU assignment.
    
    If multiple GPUs are available, assigns each worker to a single GPU
    using round-robin assignment based on worker ID.
    """
    if device_count > 1:
        with counter.get_lock():
            worker_id = counter.value
            counter.value += 1
        gpu_id = worker_id % device_count
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)


def create_annotation_report(
        reference_annotations: dict,
        pred_annotations: dict,
        num_samples: Optional[int] = None,
        n_workers: Optional[int] = None,
        unfaithful_config: Optional[MetricsConfig] = None,
        faithful_config: Optional[MetricsConfig] = None,
) -> dict:
    """
    Create annotation report comparing reference and predicted annotations.
    
    Args:
        reference_annotations: Dictionary of reference annotations
        pred_annotations: Dictionary of predicted annotations
        num_samples: Optional limit on number of samples to process
        n_workers: Optional number of parallel workers. If None or 1, runs sequentially.
        unfaithful_config: MetricsConfig for all samples. If None, uses default token matching.
        faithful_config: MetricsConfig for faithful samples only. If None, uses default span matching.
    
    Returns:
        Dictionary containing metrics and per-sample results
    """
    # Use default configs if not provided
    if unfaithful_config is None:
        unfaithful_config = MetricsConfig(
            span_metrics=default_token_matching_metrics(),
            bertscore_config=default_bertscore_config()
        )
    if faithful_config is None:
        faithful_config = MetricsConfig(
            span_metrics=default_span_matching_metrics(),
            bertscore_config=default_bertscore_config()
        )

    common_keys = sorted(list(set(reference_annotations.keys()) & set(pred_annotations.keys())))
    if num_samples is not None:
        common_keys = common_keys[:num_samples]
    reference_annotations = {k: v for k, v in reference_annotations.items() if k in common_keys}
    pred_annotations = {k: v for k, v in pred_annotations.items() if k in common_keys}
    reference_extracted_annotations = {k: extract_annotations(v['annotated_text']) for k, v in
                                       reference_annotations.items()}
    pred_extracted_annotations = {k: extract_annotations(v['annotated_text']) for k, v in pred_annotations.items()}
    reference_edit_distances = {
        k: word_level_edit_distance(labels=(tuple(), x['text']), preds=reference_extracted_annotations[k]) for k, x in
        reference_annotations.items()}
    pred_edit_distances = {k: word_level_edit_distance(labels=(tuple(), x['text']), preds=pred_extracted_annotations[k])
                           for k, x in pred_annotations.items()}
    mean_reference_edit_distance = np.mean(list(reference_edit_distances.values())).item()
    mean_pred_edit_distance = np.mean(list(pred_edit_distances.values())).item()

    # Prepare arguments for processing
    results = defaultdict(dict)
    num_common_faithful_samples = 0

    process_args = [
        SampleProcessingArgs(
            key=k,
            reference_extracted=reference_extracted_annotations[k],
            pred_extracted=pred_extracted_annotations[k],
            reference_edit_distance=reference_edit_distances[k],
            pred_edit_distance=pred_edit_distances[k],
            unfaithful_config=unfaithful_config,
            faithful_config=faithful_config,
        )
        for k in common_keys
    ]

    if n_workers is None or n_workers <= 1:
        # Sequential processing
        for args in tqdm(process_args, desc="Computing metrics"):
            k, sample_result, is_faithful = _process_single_sample(args)
            results[k] = sample_result
            if is_faithful:
                num_common_faithful_samples += 1
    else:
        # Parallel processing with 'spawn' to avoid CUDA issues
        ctx = multiprocessing.get_context('spawn')
        worker_counter = ctx.Value('i', 0)
        device_count = torch.cuda.device_count()
        with ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(worker_counter, device_count)
        ) as executor:
            futures = {executor.submit(_process_single_sample, args): args.key for args in process_args}

            for future in tqdm(as_completed(futures), total=len(futures), desc="Computing metrics"):
                k, sample_result, is_faithful = future.result()
                results[k] = sample_result
                if is_faithful:
                    num_common_faithful_samples += 1

    # Use common_keys to ensure consistent ordering regardless of parallel execution
    reference_future_leakage_percentages = [results[k]['reference_future_leakage']['future_leakage_percentage'] for k in
                                            common_keys]
    pred_future_leakage_percentages = [results[k]['pred_future_leakage']['future_leakage_percentage'] for k in
                                       common_keys]

    # Calculate percentage of faithful annotations (edit distance = 0)
    num_reference_faithful = sum(1 for k in common_keys if reference_edit_distances[k] == 0)
    num_pred_faithful = sum(1 for k in common_keys if pred_edit_distances[k] == 0)
    reference_faithful_percentage = (num_reference_faithful / len(common_keys) * 100) if common_keys else 0.0
    pred_faithful_percentage = (num_pred_faithful / len(common_keys) * 100) if common_keys else 0.0

    mean_metrics = {
        'mean_reference_edit_distance': mean_reference_edit_distance,
        'mean_pred_edit_distance': mean_pred_edit_distance,
        'reference_faithful_percentage': reference_faithful_percentage,
        'pred_faithful_percentage': pred_faithful_percentage,
        'mean_reference_future_leakage_percentage': np.mean(
            reference_future_leakage_percentages).item() if reference_future_leakage_percentages else 0.0,
        'mean_pred_future_leakage_percentage': np.mean(
            pred_future_leakage_percentages).item() if pred_future_leakage_percentages else 0.0,
        'unfaithful_metrics': aggregate_metrics([results[k]['metrics_unfaithful'] for k in common_keys]),
        'faithful_metrics': aggregate_metrics(
            [results[k]['metrics_faithful'] for k in common_keys if results[k]['metrics_faithful']])
    }
    return {
        'num_samples': len(results),
        'num_common_faithful_samples': num_common_faithful_samples,
        'mean_metrics': mean_metrics,
        'per_sample_metrics': results
    }


class Statistic(NamedTuple):
    mean: float
    std: float
    num_samples: int


class DetailedMatchResult(NamedTuple):
    """Detailed result for a single span match used for error analysis."""
    ref_span: Optional[Annotation]
    pred_span: Optional[Annotation]
    match_score: float  # Score from matcher_fn (used for candidate selection)
    score: float  # Score from scorer_fn (final evaluation score)


def compute_detailed_span_metrics(
        reference_annotations: dict,
        pred_annotations: dict,
        matcher_type: MatcherType,
        scorer_type: ScorerType,
        only_faithful: bool = False,
) -> dict[str, dict[str, list[DetailedMatchResult]]]:
    """
    Compute detailed span metrics between two sets of documents for error analysis.
    
    For each document, returns the matching details for every annotation, showing
    which spans matched and their scores. This enables detailed error analysis.
    
    Args:
        reference_annotations: Dictionary mapping doc_id -> {'annotated_text': str, 'text': str}
        pred_annotations: Dictionary mapping doc_id -> {'annotated_text': str, 'text': str}
        matcher_type: Type of matcher to use for candidate selection (IOU, TOKEN_F1, EXACT_MATCH)
        scorer_type: Type of scorer to use for computing final score
        only_faithful: If True, only include documents where both reference and prediction
                      have zero edit distance (faithful annotations)
    
    Returns:
        Dict with two keys:
            - "precision": Dict[doc_id, List[DetailedMatchResult]] - for each pred span,
                          shows the best matching ref span
            - "recall": Dict[doc_id, List[DetailedMatchResult]] - for each ref span,
                       shows the best matching pred span
        
        When no candidate is found for a span, the other span is None and scores are (0.0, 0.0).
    """
    common_keys = sorted(list(set(reference_annotations.keys()) & set(pred_annotations.keys())))
    
    # Extract annotations
    reference_extracted = {k: extract_annotations(v['annotated_text']) for k, v in reference_annotations.items()}
    pred_extracted = {k: extract_annotations(v['annotated_text']) for k, v in pred_annotations.items()}
    
    # Filter for faithful samples if requested
    if only_faithful:
        reference_edit_distances = {
            k: word_level_edit_distance(labels=(tuple(), x['text']), preds=reference_extracted[k])
            for k, x in reference_annotations.items() if k in common_keys
        }
        pred_edit_distances = {
            k: word_level_edit_distance(labels=(tuple(), x['text']), preds=pred_extracted[k])
            for k, x in pred_annotations.items() if k in common_keys
        }
        common_keys = [
            k for k in common_keys
            if reference_edit_distances[k] == 0 and pred_edit_distances[k] == 0
        ]
    
    scorer_fn = _get_scorer_fn(scorer_type)
    
    precision_results: Dict[str, List[DetailedMatchResult]] = {}
    recall_results: Dict[str, List[DetailedMatchResult]] = {}
    
    for doc_id in tqdm(common_keys, desc="Computing detailed span metrics"):
        ref_spans, _ = reference_extracted[doc_id]
        pred_spans, _ = pred_extracted[doc_id]
        
        # Build matchers for this document
        ref_matcher = _create_matcher(ref_spans, matcher_type, scorer_type, threshold=None)
        pred_matcher = _create_matcher(pred_spans, matcher_type, scorer_type, threshold=None)
        
        # Precision: for each pred span, find best matching ref span
        doc_precision_results = []
        for pred_span in pred_spans:
            best_ref = ref_matcher.find_best_match(pred_span)
            if best_ref is None:
                doc_precision_results.append(DetailedMatchResult(
                    ref_span=None,
                    pred_span=pred_span,
                    match_score=0.0,
                    score=0.0,
                ))
            else:
                match_score = ref_matcher.matcher_fn(pred_span, best_ref)
                score = scorer_fn(pred_span, best_ref)
                doc_precision_results.append(DetailedMatchResult(
                    ref_span=best_ref,
                    pred_span=pred_span,
                    match_score=match_score,
                    score=score,
                ))
        precision_results[doc_id] = doc_precision_results
        
        # Recall: for each ref span, find best matching pred span
        doc_recall_results = []
        for ref_span in ref_spans:
            best_pred = pred_matcher.find_best_match(ref_span)
            if best_pred is None:
                doc_recall_results.append(DetailedMatchResult(
                    ref_span=ref_span,
                    pred_span=None,
                    match_score=0.0,
                    score=0.0,
                ))
            else:
                match_score = pred_matcher.matcher_fn(ref_span, best_pred)
                score = scorer_fn(ref_span, best_pred)
                doc_recall_results.append(DetailedMatchResult(
                    ref_span=ref_span,
                    pred_span=best_pred,
                    match_score=match_score,
                    score=score,
                ))
        recall_results[doc_id] = doc_recall_results
    
    return {
        "precision": precision_results,
        "recall": recall_results,
    }


class BertScoreBaselines(NamedTuple):
    random: Statistic
    random_same_doc: Statistic


def compute_bertscore_baselines(multiple_doc_annotations: list[list[Annotation]],
                                bertscorer: BERTScorer, bert_kwargs: Optional[dict] = None) -> BertScoreBaselines:
    all_random_question_pairs = []
    all_random_same_doc_question_pairs = []
    for i, doc_annotations in tqdm(enumerate(multiple_doc_annotations), desc="creating question pairs"):
        doc_questions = [annotation.annotation_question for annotation in doc_annotations]
        all_random_same_doc_question_pairs.extend(itertools.combinations(doc_questions, r=2))
        other_doc_questions = []
        for other_doc_annotations in multiple_doc_annotations[i + 1:]:
            other_doc_questions.extend([annotation.annotation_question for annotation in other_doc_annotations])
        all_random_question_pairs.extend(itertools.product(doc_questions, other_doc_questions))
    bert_kwargs = bert_kwargs or {}
    _, _, random_F1s = bertscorer.score(*zip(*all_random_question_pairs), **bert_kwargs)
    _, _, same_doc_F1s = bertscorer.score(*zip(*all_random_same_doc_question_pairs), **bert_kwargs)
    return BertScoreBaselines(
        random=Statistic(mean=random_F1s.mean().item(), std=random_F1s.std().item(), num_samples=len(random_F1s)),
        random_same_doc=Statistic(mean=same_doc_F1s.mean().item(), std=same_doc_F1s.std().item(),
                                  num_samples=len(same_doc_F1s))
    )


class LeakyAnnotation(NamedTuple):
    annotation_index: int
    question: str
    future_answer_index: int
    future_answer: str
    overlap_ratio: float
    overlapping_tokens: List[str]


def future_fact_leakage_metric(annotations: List[Annotation], leakage_threshold: float = 0.5,
                               lookahead_window: int = 5) -> Dict[str, Union[float, int, List[LeakyAnnotation]]]:
    """
    Calculates the percentage of annotations that contain future fact leakage.
    
    Future-Leakage occurs when a Question contains >threshold% of a Future Answer's significant tokens.
    This metric quantifies how many annotations exhibit this problem.
    
    Args:
        annotations: List of Annotation named tuples extracted from annotated text
        leakage_threshold: Ratio threshold for determining leakage (default: 0.51 means >51%)
        lookahead_window: Number of future annotations to check (default: 3)
        
    Returns:
        Dict containing:
            - 'future_leakage_percentage': Percentage of annotations with future leakage (0-100)
            - 'num_future_leaky_annotations': Count of annotations with future leakage
            - 'total_annotations': Total number of annotations in the text
            - 'leaky_annotations': List of LeakyAnnotation named tuples with details about each leaky annotation
    """
    stop_words = set(stopwords.words('english'))
    extra_stops = {'us', 'per', 'eg', 'ie', 'etc', 'also', 'since'}
    stop_words.update(extra_stops)

    def get_tokens(text):
        """Normalize and tokenize text, removing punctuation and stopwords."""
        text = text.lower().translate(str.maketrans('', '', string.punctuation))
        tokens = set(text.split())
        return tokens - stop_words

    def check_overlap(question_tokens, answer_tokens):
        """Returns True if overlap ratio > threshold."""
        if not answer_tokens:
            return False, 0.0, set()

        intersection = question_tokens.intersection(answer_tokens)
        ratio = len(intersection) / len(answer_tokens)

        return ratio > leakage_threshold, ratio, intersection

    total_annotations = len(annotations)

    if total_annotations == 0:
        return {
            'future_leakage_percentage': 0.0,
            'num_future_leaky_annotations': 0,
            'total_annotations': 0,
            'leaky_annotations': []
        }

    future_leaky_indices = set()
    leaky_details = []

    for i, current_annotation in enumerate(annotations):
        if current_annotation.annotation_question is None:
            continue

        current_q = current_annotation.annotation_question
        q_tokens = get_tokens(current_q)

        for j in range(i + 1, min(len(annotations), i + lookahead_window + 1)):
            future_annotation = annotations[j]
            future_a = future_annotation.annotated_text
            future_a_tokens = get_tokens(future_a)

            is_leaky, ratio, overlap = check_overlap(q_tokens, future_a_tokens)

            if is_leaky:
                future_leaky_indices.add(i)
                leaky_details.append(LeakyAnnotation(
                    annotation_index=i,
                    question=current_q,
                    future_answer_index=j,
                    future_answer=future_a,
                    overlap_ratio=ratio,
                    overlapping_tokens=list(overlap)
                ))
                break

    num_future_leaky = len(future_leaky_indices)
    future_leakage_percentage = (num_future_leaky / total_annotations) * 100

    return {
        'future_leakage_percentage': future_leakage_percentage,
        'num_future_leaky_annotations': num_future_leaky,
        'total_annotations': total_annotations,
        'leaky_annotations': leaky_details
    }


def create_presentation_metrics_table(
        report: dict,
        bertscore_baselines: Optional[BertScoreBaselines] = None,
        reference_name: str = 'Reference',
        prediction_name: str = 'Prediction',
        average_type: str = 'micro',
) -> 'pd.DataFrame':
    """
    Create a presentation-ready DataFrame from annotation report metrics.
    
    Args:
        report: Output from create_annotation_report()
        bertscore_baselines: Optional BertScoreBaselines with random and random_same_doc statistics
        reference_name: Name for the reference row (default: 'Reference')
        prediction_name: Name for the prediction row (default: 'Prediction')
        average_type: 'micro' or 'macro' - which average to display (default: 'micro')
        
    Returns:
        pandas DataFrame with multi-level columns for clear presentation
    """
    if average_type not in ('micro', 'macro'):
        raise ValueError(f"average_type must be 'micro' or 'macro', got '{average_type}'")

    mean_metrics = report['mean_metrics']
    # Extract the appropriate average type
    unfaithful_agg = mean_metrics['unfaithful_metrics']
    faithful_agg = mean_metrics['faithful_metrics']
    unfaithful_metrics = unfaithful_agg.get(average_type, {}) if unfaithful_agg else {}
    faithful_metrics = faithful_agg.get(average_type, {}) if faithful_agg else {}

    def _get_f1(metrics_dict: dict, key: str) -> Optional[float]:
        """Extract F1 value from nested metric dict."""
        metric = metrics_dict.get(key, {})
        if not metric:
            return None
        f1_val = metric.get('f1')
        return f1_val * 100 if f1_val is not None else None

    avg_label = f"({average_type.capitalize()})"

    data = {
        ('', 'Total Samples'): [report['num_samples'], report['num_samples']],
        ('', 'Edit Distance (%)'): [
            mean_metrics['mean_reference_edit_distance'] * 100,
            mean_metrics['mean_pred_edit_distance'] * 100
        ],
        ('', 'Faithful (%)'): [
            mean_metrics['reference_faithful_percentage'],
            mean_metrics['pred_faithful_percentage']
        ],
        ('', 'Future Leakage (%)'): [
            mean_metrics['mean_reference_future_leakage_percentage'],
            mean_metrics['mean_pred_future_leakage_percentage']
        ],
        (f'All Samples {avg_label}', 'Token F1'): [
            None,
            _get_f1(unfaithful_metrics, 'token_f1')
        ],
        (f'Faithful Only {avg_label}', 'Num Samples'): [
            None,
            report['num_common_faithful_samples']
        ],
        (f'Faithful Only {avg_label}', 'Token F1'): [
            None,
            _get_f1(faithful_metrics, 'token_f1')
        ],
    }

    if unfaithful_metrics.get('question_bertscore'):
        data[(f'All Samples {avg_label}', 'Question BERTScore F1')] = [
            None,
            _get_f1(unfaithful_metrics, 'question_bertscore')
        ]

    if faithful_metrics.get('question_bertscore'):
        data[(f'Faithful Only {avg_label}', 'Question BERTScore F1')] = [
            None,
            _get_f1(faithful_metrics, 'question_bertscore')
        ]

    if bertscore_baselines is not None:
        data[('BERTScore Baselines', 'Random Pairs')] = [
            None,
            bertscore_baselines.random.mean * 100
        ]
        data[('BERTScore Baselines', 'Same Doc Pairs')] = [
            None,
            bertscore_baselines.random_same_doc.mean * 100
        ]

    df = pd.DataFrame(data, index=[reference_name, prediction_name])
    df.columns = pd.MultiIndex.from_tuples(df.columns)

    return df
