"""Create a concat prompts JSONL where prompt = question + " " + rewritten.

Reads a rewritten prompts JSONL (output of rewrite_qa_prompts.py) and writes a
new JSONL where each record's prompt is the original question concatenated
with the rewritten completion (stored in the "prompt" field of the input).

Usage:
    python src/lmlm/eval/concat_qa_prompts.py \
        --input_path output/eval/popqa/popqa_prompts_n1000_rewritten.jsonl \
        --output_path output/eval/popqa/popqa_prompts_n1000_concat.jsonl
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pyrallis


@dataclass
class ConcatQAPromptsConfig:
    input_path: Path
    output_path: Path


@pyrallis.wrap()
def main(config: ConcatQAPromptsConfig) -> None:
    if config.output_path.exists() and config.output_path.stat().st_size > 0:
        print(f"Output already exists at {config.output_path}, skipping.")
        return

    data_lst: list[dict] = []
    with config.input_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                data_lst.append(json.loads(line))

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as out:
        for rec in data_lst:
            out_rec = dict(rec)
            out_rec["prompt"] = rec["question"] + " " + rec["prompt"]
            out.write(json.dumps(out_rec) + "\n")

    print(f"Done. {len(data_lst)} records written to {config.output_path}")


if __name__ == "__main__":
    main()
