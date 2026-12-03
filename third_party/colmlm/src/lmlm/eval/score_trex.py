"""Exact-match scoring for TREx slot-filling generation outputs.

Joins the prompts JSONL (from prepare_trex_prompts.py, containing obj_surface)
with the generation output JSONL (from vllm_generate.py or
vllm_retriever_generate.py, containing text) on the prompt field.  For each
example, strips annotation tokens from the continuation and checks whether the
ground-truth obj_surface appears in the first five whitespace-delimited tokens.

Usage:
    python src/lmlm/eval/score_trex.py \
        --prompts_path output/eval/trex/trex_prompts.jsonl \
        --generation_path output/eval/trex/trex_generation.jsonl \
        --output_path output/eval/trex/trex_scores.jsonl
"""


import json
import re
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

_N_ANSWER_TOKENS = 5


def _clean_continuation(text: str) -> str:
    # v2: strip the <FACT>...</FACT> block (retrieved answer overhead); the
    # in-text fact span sits after </FACT> and is preserved.
    text = _FACT_BLOCK_RE.sub("", text)
    # Strip question blocks (tag + content) — overhead; only the model's echo
    # text should be scored.
    text = _QUESTION_BLOCK_RE.sub("", text)
    text = _strip_db_markup(text)
    text = text.replace("<FACT>", "").replace("</FACT>", "")
    return " ".join(text.split())


def _is_correct(continuation: str, obj_surface: str) -> bool:
    first_n = " ".join(continuation.split()[:_N_ANSWER_TOKENS])
    return obj_surface in first_n


@dataclass
class ScoreTrexConfig:
    prompts_path: Path
    generation_path: Path
    output_path: Path


@pyrallis.wrap()
def main(config: ScoreTrexConfig) -> None:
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
            obj_surface: str = gt["obj_surface"]
            correct = _is_correct(continuation, obj_surface)

            results.append(
                {
                    "uuid": gt.get("uuid"),
                    "prompt": prompt,
                    "obj_surface": obj_surface,
                    "continuation": continuation,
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

    summary = {"exact_match": acc, "n": n}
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
                rec["obj_surface"] = r["obj_surface"]
            out.write(json.dumps(rec) + "\n")

    print(f"Metrics saved to {config.output_path}")
    print(f"Annotated generations saved to {config.generation_path}")


if __name__ == "__main__":
    main()
