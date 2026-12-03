"""Prepare open-QA prompts for generation evaluation.

Supports four datasets:
  popqa    — akariasai/PopQA (test, filter s_pop < max_popularity)
  triviaqa — mandarjoshi/trivia_qa rc.nocontext (validation)
  nq       — sentence-transformers/natural-questions (train, sampled)
  simpleqa — OpenAI simple-evals SimpleQA test set (4,326 short fact-seeking questions)

All datasets are normalised to the same output format:
  {"prompt": <question>, "possible_answers": [<str>, ...], ...}

score_popqa.py can score popqa/triviaqa/nq outputs (substring exact-match).
SimpleQA has a single gold answer with no aliases and is graded with the
canonical LLM grader in score_simpleqa.py, which reads possible_answers[0] as
the gold target and "question" as the original problem.

Usage:
    python src/lmlm/eval/prepare_popqa_prompts.py \
        --dataset_name popqa \
        --output_path output/eval/popqa/popqa_prompts.jsonl
"""

import ast
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis


_DATASET_CHOICES = ("popqa", "triviaqa", "nq", "simpleqa", "simpleqa_verified")

# OpenAI simple-evals SimpleQA test set (public blob, no auth). 4,326 rows,
# columns: metadata (dict-string with topic/answer_type/urls), problem, answer.
_SIMPLEQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/simple_qa_test_set.csv"

# SimpleQA Verified (arXiv:2509.07968): a 1,000-prompt de-duplicated, topic-balanced,
# label-reconciled refinement of SimpleQA with an improved autorater prompt. This is the
# official Google DeepMind release (ungated, MIT), whose single split is named "eval". The
# gold "answer" carries the "(acceptable range: ...)" annotation used by the verified autorater
# for numeric questions. (A third-party mirror, codelion/SimpleQA-Verified, corrupts one row —
# original_index 55 asks for Lilongwe's "latitude" while keeping the longitude as the gold — so
# use the official source.)
_SIMPLEQA_VERIFIED_HF = "google/simpleqa-verified"
_SIMPLEQA_VERIFIED_SPLIT = "eval"


def _load_popqa(num_samples: int, seed: int, max_popularity: Optional[float]) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("akariasai/PopQA", split="test")
    if max_popularity is not None:
        ds = ds.filter(lambda x: x["s_pop"] < max_popularity)
    ds = ds.filter(lambda x: x["subj"] and x["subj"].strip())

    records = list(ds)
    random.Random(seed).shuffle(records)
    records = records[:num_samples]

    out = []
    for rec in records:
        possible_answers = rec["possible_answers"]
        if isinstance(possible_answers, str):
            import ast
            possible_answers = ast.literal_eval(possible_answers)
        out.append({
            "prompt": rec["question"],
            "possible_answers": possible_answers,
            "id": rec.get("id"),
            "subj": rec.get("subj"),
            "prop": rec.get("prop"),
            "s_pop": rec.get("s_pop"),
        })
    return out


def _load_triviaqa(num_samples: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")

    records = list(ds)
    random.Random(seed).shuffle(records)
    records = records[:num_samples]

    out = []
    for rec in records:
        answer = rec["answer"]
        # answer is a dict: {value: str, aliases: [str], normalized_value: str, normalized_aliases: [str]}
        possible_answers = [answer["value"]] + list(answer.get("aliases", []))
        out.append({
            "prompt": rec["question"],
            "possible_answers": possible_answers,
            "id": rec.get("question_id"),
        })
    return out


def _load_nq(num_samples: int, seed: int) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("sentence-transformers/natural-questions", split="train")

    records = list(ds)
    random.Random(seed).shuffle(records)

    out = []
    for rec in records:
        if len(out) >= num_samples:
            break
        # query field; answer is a list of strings or a single string
        answer = rec.get("answer") or rec.get("answers") or []
        if isinstance(answer, str):
            answer = [answer]
        if not answer:
            continue  # skip examples with no short answer
        out.append({
            "prompt": rec["query"],
            "possible_answers": list(answer),
            "id": rec.get("id"),
        })
    return out


def _load_simpleqa(num_samples: int, simpleqa_url: str, cache_dir: Path) -> list[dict]:
    import csv

    # Cache the CSV locally so repeated prepares don't re-download.
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "simple_qa_test_set.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        print(f"Downloading SimpleQA test set from {simpleqa_url} ...")
        urllib.request.urlretrieve(simpleqa_url, csv_path)

    # The full SimpleQA test set is a fixed benchmark; keep canonical CSV order
    # (no shuffle) so the prompts file is reproducible and diff-stable.
    out = []
    with csv_path.open(newline="") as f:
        for i, rec in enumerate(csv.DictReader(f)):
            if len(out) >= num_samples:
                break
            metadata = {}
            try:
                metadata = ast.literal_eval(rec["metadata"]) if rec.get("metadata") else {}
            except (ValueError, SyntaxError):
                metadata = {}
            out.append({
                "prompt": rec["problem"],
                "possible_answers": [rec["answer"]],
                "id": i,
                "topic": metadata.get("topic"),
                "answer_type": metadata.get("answer_type"),
            })
    return out


def _load_simpleqa_verified(num_samples: int) -> list[dict]:
    from datasets import load_dataset

    # Fixed 1,000-prompt benchmark; keep canonical order (reproducible, diff-stable).
    ds = load_dataset(_SIMPLEQA_VERIFIED_HF, split=_SIMPLEQA_VERIFIED_SPLIT)
    out = []
    for rec in ds:
        if len(out) >= num_samples:
            break
        # The gold `answer` carries the numeric "(acceptable range: ...)" annotation used by
        # the verified autorater; pass it through unchanged as the gold target.
        out.append({
            "prompt": rec["problem"],
            "possible_answers": [rec["answer"]],
            "id": rec.get("original_index"),
            "topic": rec.get("topic"),
            "answer_type": rec.get("answer_type"),
            "multi_step": rec.get("multi_step"),
            "requires_reasoning": rec.get("requires_reasoning"),
        })
    return out


@dataclass
class PrepareOpenQAPromptsConfig:
    dataset_name: str  # one of: popqa, triviaqa, nq, simpleqa, simpleqa_verified
    output_path: Path
    max_popularity: Optional[float] = 100.0  # popqa only: filter s_pop < this value
    num_samples: int = 100_000
    seed: int = 42
    simpleqa_url: str = _SIMPLEQA_URL  # simpleqa only: source CSV URL


@pyrallis.wrap()
def main(config: PrepareOpenQAPromptsConfig) -> None:
    if config.dataset_name not in _DATASET_CHOICES:
        raise ValueError(f"dataset_name must be one of {_DATASET_CHOICES}, got {config.dataset_name!r}")

    if config.dataset_name == "popqa":
        records = _load_popqa(config.num_samples, config.seed, config.max_popularity)
    elif config.dataset_name == "triviaqa":
        records = _load_triviaqa(config.num_samples, config.seed)
    elif config.dataset_name == "simpleqa":
        records = _load_simpleqa(config.num_samples, config.simpleqa_url, config.output_path.parent)
    elif config.dataset_name == "simpleqa_verified":
        records = _load_simpleqa_verified(config.num_samples)
    else:
        records = _load_nq(config.num_samples, config.seed)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as out:
        for rec in records:
            out.write(json.dumps(rec) + "\n")

    print(f"Wrote {len(records)} {config.dataset_name} prompts to {config.output_path}")


if __name__ == "__main__":
    main()
