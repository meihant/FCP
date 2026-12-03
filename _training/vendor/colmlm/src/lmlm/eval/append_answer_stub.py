"""Create a stub prompts JSONL where prompt = question + "\\n" + a fixed answer stub.

A question-agnostic alternative to the per-question cloze rewrite (rewrite_qa_prompts.py
+ concat_qa_prompts.py): a base LM reads the question followed by an answer cue like
"The answer is" and emits the answer instead of continuing / echoing more questions.

For QA datasets only — do NOT use for completion datasets like T-REx, where the prompt
is a text prefix to continue rather than a question to answer.

Usage:
    python src/lmlm/eval/append_answer_stub.py \
        --input_path output/eval/popqa/popqa_prompts_n1000.jsonl \
        --output_path output/eval/popqa/popqa_prompts_n1000_stub.jsonl \
        --stub "The answer is"
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pyrallis


@dataclass
class AppendAnswerStubConfig:
    input_path: Path
    output_path: Path
    stub: str = "The answer is"


@pyrallis.wrap()
def main(config: AppendAnswerStubConfig) -> None:
    if config.output_path.exists() and config.output_path.stat().st_size > 0:
        print(f"Output already exists at {config.output_path}, skipping.")
        return

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with config.input_path.open() as fin, config.output_path.open("w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec["original_prompt"] = rec["prompt"]
            rec["prompt"] = f"{rec['prompt']}\n{config.stub}"
            fout.write(json.dumps(rec) + "\n")
            n += 1
    print(f"Wrote {n} stub prompts to {config.output_path} (stub={config.stub!r})")


if __name__ == "__main__":
    main()
