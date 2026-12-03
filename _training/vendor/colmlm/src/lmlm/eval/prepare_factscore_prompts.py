"""Prepare FActScore bio prompts for vllm_generate.py / vllm_retriever_generate.py.

Reads a plain-text entity file (one entity per line) and writes a JSONL prompts
file where each line is {"prompt": "...", "topic": "..."}.

Usage:
    uv run src/lmlm/eval/prepare_factscore_prompts.py \
        --entities_path <path> --output_path <path> [--num_samples N] \
        [--prompt_format {bio,entity}]

Prompt formats:
    bio    (default) "Tell me a bio of {entity}. {entity} is"
    entity           "{entity}\\n\\n{entity}"  (matches Wikipedia article format)
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis


@dataclass
class PrepareFactScorePromptsConfig:
    entities_path: Path
    output_path: Path
    num_samples: Optional[int] = None
    # "bio" → "Tell me a bio of X. X is" | "entity" → "X\n\nX"
    prompt_format: str = "bio"


@pyrallis.wrap()
def main(config: PrepareFactScorePromptsConfig) -> None:
    if config.prompt_format not in ("bio", "entity"):
        raise ValueError(
            f"prompt_format must be one of 'bio', 'entity', got {config.prompt_format!r}"
        )

    entities = config.entities_path.read_text().splitlines()
    entities = [e.strip() for e in entities if e.strip()]

    if config.num_samples is not None:
        entities = entities[: config.num_samples]

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    with config.output_path.open("w") as f:
        for entity in entities:
            if config.prompt_format == "entity":
                prompt = f"{entity}\n\n{entity}"
            else:
                prompt = f"Tell me a bio of {entity}. {entity} is"
            f.write(json.dumps({"prompt": prompt, "topic": entity}) + "\n")

    print(f"Wrote {len(entities)} prompts to {config.output_path}")


if __name__ == "__main__":
    main()
