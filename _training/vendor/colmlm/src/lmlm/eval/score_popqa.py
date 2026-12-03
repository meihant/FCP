"""Exact-match scoring for PopQA generation outputs.

Joins the prompts JSONL (from prepare_popqa_prompts.py, containing
possible_answers) with the generation output JSONL (from vllm_generate.py or
vllm_retriever_generate.py, containing text) on the prompt field.  For each
example, strips annotation tokens from the continuation and checks whether any
of the possible_answers appears in the first 100 characters of the output
(case-insensitive).

Usage:
    python src/lmlm/eval/score_popqa.py \
        --prompts_path output/eval/popqa/popqa_prompts.jsonl \
        --generation_path output/eval/popqa/colmlm_generation.jsonl \
        --output_path output/eval/popqa/colmlm_scores.jsonl
"""

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pyrallis

from lmlm.eval._utils import _strip_db_markup


# v2: strip the fact block <FACT>...</FACT>. The retrieved answer lives
# inside the block; the in-text fact span sits OUTSIDE the block and is
# preserved.
_FACT_BLOCK_RE = re.compile(r"<FACT>.*?</FACT>", re.DOTALL)
# eval: the asker path also emits <QUESTION>...</QUESTION> overhead.
_QUESTION_BLOCK_RE = re.compile(r"<QUESTION>.*?</QUESTION>", re.DOTALL)
_ANSWER_WINDOW_CHARS = 100


def _clean_continuation(text: str) -> str:
    # v2: strip the <FACT>...</FACT> block (retrieved answer overhead); the
    # in-text fact span sits after </FACT> and is preserved.
    text = _FACT_BLOCK_RE.sub("", text)
    # Strip question blocks entirely (tag + content): the question text is
    # query overhead and would otherwise fill most of the scoring window.
    text = _QUESTION_BLOCK_RE.sub("", text)
    text = _strip_db_markup(text)
    text = text.replace("<FACT>", "").replace("</FACT>", "")
    return " ".join(text.split())


def _is_correct(continuation: str, possible_answers: list[str]) -> bool:
    window = continuation[:_ANSWER_WINDOW_CHARS].lower()
    return any(ans.lower() in window for ans in possible_answers)


@dataclass
class ScorePopQAConfig:
    prompts_path: Path
    generation_path: Path
    output_path: Path


@pyrallis.wrap()
def main(config: ScorePopQAConfig) -> None:
    ground_truth: dict[str, dict] = {}
    with config.prompts_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ground_truth[rec["prompt"]] = rec

    results: list[dict] = []
    missing = 0
    with config.generation_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gen = json.loads(line)
            prompt: str = gen["prompt"]
            # Slice the continuation off the field that preserves the exact raw
            # prompt prefix.  The baseline generator's "text" is whitespace-
            # collapsed (_strip_db_blocks -> " ".join(text.split())), so its
            # prompt region is shorter than the raw prompt and text[len(prompt):]
            # would start inside the continuation.  "raw_text" keeps the verbatim
            # prompt prefix; the retriever/asker files only save (non-collapsed)
            # "text" and have no "raw_text", so fall back to that.
            text: str = gen.get("raw_text", gen["text"])

            gt = ground_truth.get(prompt)
            if gt is None:
                missing += 1
                continue

            continuation = text[len(prompt):]
            continuation = _clean_continuation(continuation)
            possible_answers: list[str] = gt["possible_answers"]
            correct = _is_correct(continuation, possible_answers)

            results.append(
                {
                    "id": gt.get("id"),
                    "subj": gt.get("subj"),
                    "prop": gt.get("prop"),
                    "s_pop": gt.get("s_pop"),
                    "prompt": prompt,
                    "possible_answers": possible_answers,
                    "continuation": continuation[:200],
                    "is_correct": correct,
                }
            )

    if missing:
        print(f"Warning: {missing} generation records had no matching prompt entry.")

    n = len(results)
    correct_count = sum(r["is_correct"] for r in results)
    acc = correct_count / n if n else 0.0
    print(f"Exact match: {acc:.4f}  ({correct_count}/{n})")

    config.output_path.parent.mkdir(parents=True, exist_ok=True)

    by_prop: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_prop[r["prop"] or "unknown"].append(r["is_correct"])

    summary = {
        "exact_match": acc,
        "n": n,
        "per_relation": {
            prop: {"acc": sum(hits) / len(hits), "n": len(hits)}
            for prop, hits in sorted(by_prop.items())
        },
    }
    with config.output_path.open("w") as out:
        json.dump(summary, out, indent=2)

    # Annotate generation file in-place with is_correct and continuation
    scored = {r["prompt"]: r for r in results}
    gen_lines: list[str] = config.generation_path.read_text().splitlines()
    with config.generation_path.open("w") as out:
        for line in gen_lines:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["prompt"] in scored:
                r = scored[rec["prompt"]]
                rec["is_correct"] = r["is_correct"]
                rec["continuation"] = r["continuation"]
            out.write(json.dumps(rec) + "\n")

    print(f"\nMetrics saved to {config.output_path}")
    print(f"Annotated generations saved to {config.generation_path}")


if __name__ == "__main__":
    main()
