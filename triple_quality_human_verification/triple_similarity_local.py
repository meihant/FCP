#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Triple similarity evaluation.

Supported methods:
  1. llm  : LLM-as-judge through a vLLM completions endpoint
  2. bert : sentence-level BERTScore over whole triple text
  3. edit : whole-triple edit / fuzzy lexical similarity

Metrics:
  - soft precision / recall / F1:
      based on average best similarity score

  - hard precision / recall / F1:
      based on whether best similarity >= threshold

Example:
  python triple_similarity_local.py \
    --method edit \
    --edit_metric token_set \
    --remove_stopwords \
    --threshold 0.8

  python triple_similarity_local.py \
    --method bert \
    --bert_model roberta-large \
    --threshold 0.9

  python triple_similarity_local.py \
    --method llm \
    --llm_model Qwen/Qwen3-8B \
    --served-model qwen3-8b-judge \
    --judge-url http://127.0.0.1:8008/v1/completions \
    --threshold 0.8
"""

import argparse
import json
import re
from typing import List, Tuple, Dict, Callable, Optional
import numpy as np


Triple = Tuple[str, str, str]


# ============================================================
# Basic utilities
# ============================================================

def safe_f1(p: float, r: float) -> float:
    """Compute harmonic-mean F1, returning zero when precision and recall are both zero."""
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def triple_to_text(triple: Triple, mode: str = "plain") -> str:
    """
    Convert a triple to text.

    mode:
      plain:
        Paris is the capital of France

      structured:
        Subject: Paris. Relation: is the capital of. Object: France.

      tuple:
        (Paris; is the capital of; France)
    """
    s, r, o = triple

    if mode == "plain":
        return f"{s} {r} {o}"

    elif mode == "structured":
        return f"Subject: {s}. Relation: {r}. Object: {o}."

    elif mode == "tuple":
        return f"({s}; {r}; {o})"

    else:
        raise ValueError(f"Unknown triple text mode: {mode}")


def compute_pairwise_similarity_matrix(
    predictions: List[Triple],
    references: List[Triple],
    scorer_fn: Callable[[Triple, Triple], float],
) -> np.ndarray:
    """
    Generic pairwise similarity matrix.

    sim_matrix[i, j] = similarity(predictions[i], references[j])
    """
    sim_matrix = np.zeros((len(predictions), len(references)), dtype=float)

    for i, pred in enumerate(predictions):
        for j, ref in enumerate(references):
            score = scorer_fn(pred, ref)
            score = max(0.0, min(1.0, float(score)))
            sim_matrix[i, j] = score

    return sim_matrix

def compute_pairwise_similarity_matrix_batch(
    predictions: List[Triple],
    references: List[Triple],
    scorer_batch_fn: Callable[[List[Tuple[Triple, Triple]]], List[float]],
    batch_size: int = 32,
) -> np.ndarray:
    """
    Generic batched pairwise similarity matrix.

    scorer_batch_fn takes a list of (prediction, reference) pairs
    and returns a list of similarity scores.
    """
    from tqdm import tqdm

    sim_matrix = np.zeros((len(predictions), len(references)), dtype=float)

    pairs = []
    pair_indices = []

    for i, pred in enumerate(predictions):
        for j, ref in enumerate(references):
            pairs.append((pred, ref))
            pair_indices.append((i, j))

    for start in tqdm(
        range(0, len(pairs), batch_size),
        desc="vLLM judge batches",
    ):
        end = start + batch_size
        batch_pairs = pairs[start:end]
        batch_indices = pair_indices[start:end]

        scores = scorer_batch_fn(batch_pairs)

        if len(scores) != len(batch_pairs):
            raise ValueError(
                f"Expected {len(batch_pairs)} scores, got {len(scores)}"
            )

        for (i, j), score in zip(batch_indices, scores):
            score = max(0.0, min(1.0, float(score)))
            sim_matrix[i, j] = score

    return sim_matrix
# ============================================================
# Method 1: Local HuggingFace LLM-as-judge
# ============================================================

LLM_JUDGE_PROMPT = """You are a strict evaluator for knowledge triples.

Given two triples, judge whether they express the same factual meaning.

Triple A:
{triple_a}

Triple B:
{triple_b}

Return a semantic similarity score from 0 to 1.

Scoring rules:
- 1.0: exactly the same factual meaning.
- 0.8 to 0.99: almost the same meaning, with only minor wording differences.
- 0.5 to 0.79: partially overlapping factual meaning.
- 0.1 to 0.49: weakly related but not the same fact.
- 0.0: unrelated, wrong, or contradictory.

Do not explain. Do not think step by step. Output only JSON:
{{"score": SCORE}}

"""


def parse_score(text: str) -> float:
    """
    Parse a score from LLM output.

    Expected:
      {"score": 0.85}

    Falls back to regex if JSON parsing fails.
    """
    text = text.strip()

    try:
        data = json.loads(text)
        score = float(data["score"])
        return max(0.0, min(1.0, score))
    except Exception:
        pass

    match = re.search(r'"?score"?\s*[:=]\s*([01](?:\.\d+)?)', text)
    if match:
        score = float(match.group(1))
        return max(0.0, min(1.0, score))

    match = re.search(r'\b([01](?:\.\d+)?)\b', text)
    if match:
        score = float(match.group(1))
        return max(0.0, min(1.0, score))

    return 0.0



class VLLMJudgeClient:
    """
    vLLM OpenAI-compatible judge client.

    This client does not load any HuggingFace model locally.
    It sends batched prompts to a vLLM /v1/completions endpoint.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8008/v1/completions",
        model: str = "qwen3-8b-judge",
        model_path: str = "Qwen/Qwen3-8B",
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        timeout: int = 600,
        strict_outputs: bool = False,
    ):
        """Initialize the object and retain the supplied configuration."""
        import requests
        from transformers import AutoTokenizer

        self.requests = requests
        self.base_url = base_url
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout = timeout
        self.strict_outputs = strict_outputs
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def build_prompt(self, triple_a: Triple, triple_b: Triple) -> str:
        """Build prompt. Inputs: triple_a, triple_b."""
        user_prompt = LLM_JUDGE_PROMPT.format(
            triple_a=triple_to_text(triple_a, mode="tuple"),
            triple_b=triple_to_text(triple_b, mode="tuple"),
        )
        messages = [
            {"role": "user", "content": user_prompt}
        ]

        try:
            #print("chat template, with thinking control")
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            #print("chat template, without thinking control")
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            #print("raw template")
            return user_prompt

    def score(self, triple_a: Triple, triple_b: Triple) -> float:
        """Score. Inputs: triple_a, triple_b."""
        return self.score_batch([(triple_a, triple_b)])[0]

    def score_batch(self, triple_pairs: List[Tuple[Triple, Triple]]) -> List[float]:
        """Score batch. Inputs: triple_pairs."""
        if len(triple_pairs) == 0:
            return []

        prompts = [
            self.build_prompt(triple_a, triple_b)
            for triple_a, triple_b in triple_pairs
        ]

        payload = {
            "model": self.model,
            "prompt": prompts,
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "n": 1,
            "stop": [
                "<|im_end|>",
                "<|endoftext|>",
            ],
        }

        response = self.requests.post(
            self.base_url,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()

        data = response.json()
        choices = data.get("choices", [])

        outputs = [""] * len(prompts)

        for choice in choices:
            idx = choice.get("index", 0)
            text = choice.get("text", "")
            if 0 <= idx < len(outputs):
                outputs[idx] = text
        #for k, text in enumerate(outputs[:5]):
        #    print("=" * 80)
        #    print("RAW JUDGE OUTPUT:")
        #    print(repr(text))
        #    print("PARSED SCORE:", parse_score(text))
        if self.strict_outputs:
            for text in outputs:
                valid = re.search(r'"?score"?\s*[:=]\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\b', text)
                valid = valid or re.fullmatch(r'\s*(?:0(?:\.\d+)?|1(?:\.0+)?)\s*', text)
                if not valid:
                    raise ValueError(f'Unparseable judge output: {text!r}')
        scores = [parse_score(text) for text in outputs]
        for text, score in zip(outputs, scores):
            if score == 0.0 and '"score"' not in text:
                print("=" * 80)
                print("UNPARSED JUDGE OUTPUT:")
                print(repr(text))

        return scores

def compute_llm_similarity_matrix(
    predictions: List[Triple],
    references: List[Triple],
    judge: VLLMJudgeClient,
    batch_size: int=8,
) -> np.ndarray:
    """Compute llm similarity matrix. Inputs: predictions, references, judge, batch_size."""
    return compute_pairwise_similarity_matrix_batch(
        predictions=predictions,
        references=references,
        scorer_batch_fn=judge.score_batch,
        batch_size=batch_size,
    )
# ============================================================
# Method 2: BERTScore over whole triple text
# ============================================================

def compute_bertscore_similarity_matrix(
    predictions: List[Triple],
    references: List[Triple],
    bert_model: str = "roberta-large",
    lang: str = "en",
    batch_size: int = 32,
    triple_text_mode: str = "plain",
) -> np.ndarray:
    """
    Sentence-level BERTScore over the whole triple string.

    Warning:
      Raw BERTScore can be too high for factual contradictions,
      e.g. "Tokyo located in China" vs "Tokyo located in Japan".
    """
    from bert_score import score

    if len(predictions) == 0 or len(references) == 0:
        return np.zeros((len(predictions), len(references)), dtype=float)

    candidates = []
    refs = []
    pairs = []

    for i, pred in enumerate(predictions):
        for j, ref in enumerate(references):
            candidates.append(triple_to_text(pred, mode=triple_text_mode))
            refs.append(triple_to_text(ref, mode=triple_text_mode))
            pairs.append((i, j))

    _, _, f1_scores = score(
        candidates,
        refs,
        model_type=bert_model,
        lang=lang,
        batch_size=batch_size,
        verbose=False,
        rescale_with_baseline=False,
    )

    sim_matrix = np.zeros((len(predictions), len(references)), dtype=float)

    for value, (i, j) in zip(f1_scores.tolist(), pairs):
        sim_matrix[i, j] = float(value)

    return sim_matrix


# ============================================================
# Method 3: Edit / fuzzy similarity over whole triple text
# ============================================================

STOPWORDS = {
    "is", "are", "was", "were",
    "be", "been", "being",
    "the", "a", "an",
    "of", "in", "on", "at", "to", "by", "for", "with",
    "has", "have", "had",
}


def normalize_for_edit(text: str, remove_stopwords: bool = False) -> str:
    """Normalize for edit. Inputs: text, remove_stopwords."""
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    if remove_stopwords:
        tokens = text.split()
        tokens = [t for t in tokens if t not in STOPWORDS]
        text = " ".join(tokens)

    return text


def edit_similarity(
    a: str,
    b: str,
    edit_metric: str = "token_set",
    remove_stopwords: bool = True,
) -> float:
    """
    Whole-string edit/fuzzy similarity in [0, 1].

    edit_metric:
      - levenshtein: normalized Levenshtein similarity
      - token_sort : token-order-insensitive fuzzy ratio
      - token_set  : token-set fuzzy ratio
      - partial    : partial fuzzy ratio
    """
    from rapidfuzz import fuzz
    from rapidfuzz.distance import Levenshtein

    a = normalize_for_edit(a, remove_stopwords=remove_stopwords)
    b = normalize_for_edit(b, remove_stopwords=remove_stopwords)

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0

    if edit_metric == "levenshtein":
        return float(Levenshtein.normalized_similarity(a, b))

    elif edit_metric == "token_sort":
        return float(fuzz.token_sort_ratio(a, b) / 100.0)

    elif edit_metric == "token_set":
        return float(fuzz.token_set_ratio(a, b) / 100.0)

    elif edit_metric == "partial":
        return float(fuzz.partial_ratio(a, b) / 100.0)

    else:
        raise ValueError(f"Unknown edit_metric: {edit_metric}")


def compute_edit_similarity_matrix(
    predictions: List[Triple],
    references: List[Triple],
    edit_metric: str = "token_set",
    remove_stopwords: bool = True,
    triple_text_mode: str = "plain",
) -> np.ndarray:
    """
    Whole-triple edit-distance / fuzzy similarity.
    Does not separately compare subject, relation, and object.
    """

    def scorer_fn(pred: Triple, ref: Triple) -> float:
        """Scorer fn. Inputs: pred, ref."""
        pred_text = triple_to_text(pred, mode=triple_text_mode)
        ref_text = triple_to_text(ref, mode=triple_text_mode)

        return edit_similarity(
            pred_text,
            ref_text,
            edit_metric=edit_metric,
            remove_stopwords=remove_stopwords,
        )

    return compute_pairwise_similarity_matrix(
        predictions=predictions,
        references=references,
        scorer_fn=scorer_fn,
    )


# ============================================================
# Method dispatch
# ============================================================

def compute_similarity_matrix(
    predictions: List[Triple],
    references: List[Triple],
    args,
) -> np.ndarray:
    """Compute similarity matrix. Inputs: predictions, references, args."""
    if args.method == "llm":
        judge = VLLMJudgeClient(
            base_url=args.judge_url,
            model=args.served_model,
            model_path=args.llm_model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            strict_outputs=True,
        )

        return compute_llm_similarity_matrix(
            predictions=predictions,
            references=references,
            judge=judge,
            batch_size=args.judge_batch_size,
        )

    elif args.method == "bert":
        return compute_bertscore_similarity_matrix(
            predictions=predictions,
            references=references,
            bert_model=args.bert_model,
            lang=args.lang,
            batch_size=args.batch_size,
            triple_text_mode=args.triple_text_mode,
        )

    elif args.method == "edit":
        return compute_edit_similarity_matrix(
            predictions=predictions,
            references=references,
            edit_metric=args.edit_metric,
            remove_stopwords=args.remove_stopwords,
            triple_text_mode=args.triple_text_mode,
        )

    else:
        raise ValueError(f"Unknown method: {args.method}")


# ============================================================
# Evaluation from similarity matrix
# ============================================================

def evaluate_from_matrix(
    predictions: List[Triple],
    references: List[Triple],
    sim_matrix: np.ndarray,
    threshold: float,
    hide_unaligned_best_match: bool = True,
) -> Dict:
    """
    Soft metrics:
      average best similarity scores.

    Hard metrics:
      threshold-based alignment.
    """
    num_pred = len(predictions)
    num_ref = len(references)

    if num_pred == 0 or num_ref == 0:
        return {
            "threshold": threshold,

            "soft_precision": 0.0,
            "soft_recall": 0.0,
            "soft_f1": 0.0,

            "hard_precision": 0.0,
            "hard_recall": 0.0,
            "hard_f1": 0.0,

            "num_predictions": num_pred,
            "num_references": num_ref,
            "num_aligned_predictions": 0,
            "num_aligned_references": 0,

            "prediction_best_scores": [],
            "reference_best_scores": [],

            "similarity_matrix": sim_matrix.tolist(),
            "prediction_alignment": [],
            "reference_alignment": [],
        }

    pred_best_scores = sim_matrix.max(axis=1)
    pred_best_indices = sim_matrix.argmax(axis=1)

    ref_best_scores = sim_matrix.max(axis=0)
    ref_best_indices = sim_matrix.argmax(axis=0)

    # Soft precision / recall / F1
    soft_precision = float(pred_best_scores.mean())
    soft_recall = float(ref_best_scores.mean())
    soft_f1 = safe_f1(soft_precision, soft_recall)

    # Hard precision / recall / F1
    pred_aligned = pred_best_scores >= threshold
    ref_aligned = ref_best_scores >= threshold

    hard_precision = float(pred_aligned.mean()) if num_pred > 0 else 0.0
    hard_recall = float(ref_aligned.mean()) if num_ref > 0 else 0.0
    hard_f1 = safe_f1(hard_precision, hard_recall)

    prediction_alignment = []
    for i, pred in enumerate(predictions):
        j = int(pred_best_indices[i])
        score = float(pred_best_scores[i])
        aligned = bool(score >= threshold)

        if hide_unaligned_best_match and not aligned:
            best_reference_id = None
            best_reference = None
        else:
            best_reference_id = j
            best_reference = references[j]

        prediction_alignment.append({
            "prediction_id": i,
            "prediction": list(pred),
            "best_reference_id": best_reference_id,
            "best_reference": list(best_reference) if best_reference is not None else None,
            "best_score": score,
            "aligned": aligned,
            "scores_to_all_references": sim_matrix[i].tolist(),
        })

    reference_alignment = []
    for j, ref in enumerate(references):
        i = int(ref_best_indices[j])
        score = float(ref_best_scores[j])
        aligned = bool(score >= threshold)

        if hide_unaligned_best_match and not aligned:
            best_prediction_id = None
            best_prediction = None
        else:
            best_prediction_id = i
            best_prediction = predictions[i]

        reference_alignment.append({
            "reference_id": j,
            "reference": list(ref),
            "best_prediction_id": best_prediction_id,
            "best_prediction": list(best_prediction) if best_prediction is not None else None,
            "best_score": score,
            "aligned": aligned,
            "scores_to_all_predictions": sim_matrix[:, j].tolist(),
        })

    return {
        "threshold": threshold,

        "soft_precision": soft_precision,
        "soft_recall": soft_recall,
        "soft_f1": soft_f1,

        "hard_precision": hard_precision,
        "hard_recall": hard_recall,
        "hard_f1": hard_f1,

        "num_predictions": num_pred,
        "num_references": num_ref,
        "num_aligned_predictions": int(pred_aligned.sum()),
        "num_aligned_references": int(ref_aligned.sum()),

        "prediction_best_scores": pred_best_scores.tolist(),
        "reference_best_scores": ref_best_scores.tolist(),

        "similarity_matrix": sim_matrix.tolist(),
        "prediction_alignment": prediction_alignment,
        "reference_alignment": reference_alignment,
    }


def evaluate_triples(
    predictions: List[Triple],
    references: List[Triple],
    args,
) -> Dict:
    """Evaluate triples. Inputs: predictions, references, args."""
    sim_matrix = compute_similarity_matrix(
        predictions=predictions,
        references=references,
        args=args,
    )

    result = evaluate_from_matrix(
        predictions=predictions,
        references=references,
        sim_matrix=sim_matrix,
        threshold=args.threshold,
        hide_unaligned_best_match=args.hide_unaligned_best_match,
    )

    result["method"] = args.method

    if args.method == "edit":
        result["edit_metric"] = args.edit_metric
        result["remove_stopwords"] = args.remove_stopwords

    if args.method == "bert":
        result["bert_model"] = args.bert_model

    if args.method == "llm":
        result["llm_model"] = args.llm_model

    return result


# ============================================================
# Sanity check data
# ============================================================

def get_sanity_data() -> Tuple[List[Triple], List[Triple]]:
    """Get sanity data."""
    predictions = [
        ("Paris", "is the capital of", "France"),
        ("Albert Einstein", "was born in", "Germany"),
        ("Apple", "was founded by", "Steve Jobs"),
        ("Tokyo", "is located in", "China"),
        ("The Eiffel Tower", "is located in", "Paris"),
    ]

    references = [
        ("France", "has capital", "Paris"),
        ("Albert Einstein", "birthplace", "Germany"),
        ("Apple", "was co-founded by", "Steve Jobs"),
        ("Tokyo", "is located in", "Japan"),
        ("The Eiffel Tower", "location", "Paris"),
    ]

    return predictions, references


def run_sanity_check(args):
    """Run sanity check. Inputs: args."""
    predictions, references = get_sanity_data()

    result = evaluate_triples(
        predictions=predictions,
        references=references,
        args=args,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))

    print("\nSanity-check expectation:")
    print("- Paris-capital-France should align with France-has-capital-Paris.")
    print("- Einstein-born-Germany should align with Einstein-birthplace-Germany.")
    print("- Apple-founded-by-Steve-Jobs should align, but may be slightly below exact match.")
    print("- Tokyo-China should not align with Tokyo-Japan if the judge is strict.")
    print("- Eiffel-Tower-location-Paris should align strongly.")

    if args.method in {"bert", "edit"}:
        print("\nNote:")
        print("- BERTScore/edit over the whole triple may still over-score factual contradictions.")
        print("- For final factual alignment, LLM judge is usually more reliable.")


# ============================================================
# Optional: load triples from JSON
# ============================================================

def load_triples_from_json(path: str) -> Tuple[List[Triple], List[Triple]]:
    """
    Expected JSON format:

    {
      "predictions": [
        ["Paris", "is the capital of", "France"]
      ],
      "references": [
        ["France", "has capital", "Paris"]
      ]
    }
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    predictions = [tuple(x) for x in data["predictions"]]
    references = [tuple(x) for x in data["references"]]

    for t in predictions + references:
        if len(t) != 3:
            raise ValueError(f"Each triple must have length 3, got: {t}")

    return predictions, references


# ============================================================
# CLI
# ============================================================

def build_arg_parser():
    """Build arg parser."""
    parser = argparse.ArgumentParser()

    # Main method
    parser.add_argument(
        "--method",
        choices=["llm", "bert", "edit"],
        default="edit",
        help="Similarity backend.",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="Threshold for hard alignment.",
    )

    parser.add_argument(
        "--triple_text_mode",
        choices=["plain", "structured", "tuple"],
        default="plain",
        help="How to convert triples to text for bert/edit.",
    )

    parser.add_argument(
        "--hide_unaligned_best_match",
        action="store_true",
        help="If set, unaligned triples have best match shown as null.",
    )

    # Input/output
    parser.add_argument(
        "--input_json",
        type=str,
        default=None,
        help="Optional input JSON file containing predictions and references.",
    )

    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional path to save result JSON.",
    )

    # vLLM judge endpoint and local/Hub tokenizer arguments.
    parser.add_argument('--judge-url', default='http://127.0.0.1:8008/v1/completions')
    parser.add_argument('--served-model', default='qwen3-8b-judge')
    parser.add_argument('--judge-batch-size', type=int, default=8)
    parser.add_argument(
        "--llm_model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Hugging Face ID or local tokenizer directory matching the served judge.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'auto', 'cuda', or 'cpu'.",
    )

    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max_input_length",
        type=int,
        default=2048,
    )

    # BERTScore arguments
    parser.add_argument(
        "--bert_model",
        type=str,
        default="roberta-large",
    )

    parser.add_argument(
        "--lang",
        type=str,
        default="en",
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
    )

    # Edit arguments
    parser.add_argument(
        "--edit_metric",
        choices=["levenshtein", "token_sort", "token_set", "partial"],
        default="token_set",
        help="Edit/fuzzy similarity metric for whole-triple matching.",
    )

    parser.add_argument(
        "--remove_stopwords",
        action="store_true",
        help="Remove simple stopwords before edit-distance matching.",
    )

    return parser


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.input_json is not None:
        predictions, references = load_triples_from_json(args.input_json)

        result = evaluate_triples(
            predictions=predictions,
            references=references,
            args=args,
        )

        print(json.dumps(result, indent=2, ensure_ascii=False))

    else:
        run_sanity_check(args)
        result = None

    if args.output_json is not None:
        if result is None:
            predictions, references = get_sanity_data()
            result = evaluate_triples(
                predictions=predictions,
                references=references,
                args=args,
            )

        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
