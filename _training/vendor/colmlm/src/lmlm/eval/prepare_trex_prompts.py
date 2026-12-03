"""Prepare TREx slot-filling prompts for generation evaluation.

Reads the TREx JSONL dataset, shuffles, takes the first N examples, and
writes a prompts JSONL file that generation scripts can consume.  Each output
record keeps the ground-truth obj_surface so that score_trex.py can join on
the prompt field later.

Usage:
    python src/lmlm/eval/prepare_trex_prompts.py \
        --dataset_path <path> --output_path <path> \
        --num_samples <N> --seed <seed>
"""

import json
import random
from dataclasses import dataclass
from pathlib import Path

import pyrallis


_MASK_TOKEN = "[MASK]"


@dataclass
class PrepareTrexPromptsConfig:
    dataset_path: Path
    output_path: Path
    num_samples: int = 100_000
    seed: int = 42


@pyrallis.wrap()
def main(config: PrepareTrexPromptsConfig) -> None:
    records: list[dict] = []
    with config.dataset_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    rng = random.Random(config.seed)
    rng.shuffle(records)
    records = records[: config.num_samples]

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as out:
        for rec in records:
            masked: str = rec["masked_sentence"]
            prefix = masked.split(_MASK_TOKEN)[0].strip()
            out.write(
                json.dumps(
                    {
                        "prompt": prefix,
                        "uuid": rec["uuid"],
                        "obj_surface": rec["obj_surface"],
                    }
                )
                + "\n"
            )

    print(f"Wrote {len(records)} prompts to {config.output_path}")


if __name__ == "__main__":
    main()
