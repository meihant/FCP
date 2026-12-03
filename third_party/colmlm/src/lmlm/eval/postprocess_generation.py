"""Convert vllm_generate / vllm_retriever_generate output to FActScore input format.

Reads a JSONL file produced by vllm_generate.py or vllm_retriever_generate.py
(fields: prompt, text, ...) and writes a JSONL file with fields expected by
factscorer.py (fields: topic, output).

Annotation tokens (the fact block ``<FACT>...</FACT>``) are stripped
from the output text so that only the generated bio prose (including the in-text
fact span that now sits AFTER ``</FACT>``) remains.

Usage:
    python src/lmlm/eval/postprocess_generation.py \
        --generation_path <path> --output_path <path>
"""

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis

_BIO_PREFIX = "Tell me a bio of "
# v2: the fact block is <FACT>...</FACT>. The in-text fact span
# sits OUTSIDE this block and is preserved by stripping only the block.
_FACT_BLOCK_RE = re.compile(r"<FACT>.*?</FACT>", re.DOTALL)
_DB_BLOCK_RE = re.compile(r"<\|db_entity\|>.*?<\|db_end\|>", re.DOTALL)
_DBLOOKUP_BRACKET_RE = re.compile(r"\s?\[dblookup\([^)]+\)\s*->\s*[^\]]*\]", re.DOTALL)
# Bio prompt format is "Tell me a bio of {entity}. {entity} is".  Anchoring on
# the trailing " is" (and matching the repeated entity) lets us extract topics
# that themselves contain ". " (e.g. "Dr. Smith").
_BIO_RE = re.compile(r"^Tell me a bio of (.+?)\. \1 is$")


def _extract_topic(prompt: str) -> str:
    """Extract entity name from either prompt format:
      bio:    'Tell me a bio of {entity}. {entity} is'
      entity: '{entity}\\n\\n{entity}'
    """
    m = _BIO_RE.match(prompt.strip())
    if m is not None:
        return m.group(1)
    return prompt.split("\n\n")[0]


def _prompt_prefix(topic: str, prompt: str) -> str:
    """Return the leading text to strip from the full generated text.

    For bio prompts we strip only the preamble ("Tell me a bio of X. "),
    keeping "{topic} is [continuation]" — matching the original LMLM output
    format expected by the FActScore atomic-fact generator.
    """
    if _BIO_RE.match(prompt.strip()) is not None:
        return f"{_BIO_PREFIX}{topic}. "
    return f"{topic}\n\n"


def _clean_text(text: str) -> str:
    """Remove annotation tokens and LMLM database lookup markup."""
    # Strip structured LMLM DB blocks: <|db_entity|>...<|db_end|>
    text = _DB_BLOCK_RE.sub("", text)
    text = re.sub(r"<\|db_entity\|>.*", "", text, flags=re.DOTALL)
    for tok in ("<|db_entity|>", "<|db_relationship|>", "<|db_return|>", "<|db_end|>"):
        text = text.replace(tok, "")
    # Strip [dblookup(...) -> ...] patterns
    text = _DBLOOKUP_BRACKET_RE.sub("", text)
    # Strip FACT/ANSWER annotation markers
    text = _FACT_BLOCK_RE.sub("", text)
    text = text.replace("<FACT>", "").replace("</FACT>", "")
    return " ".join(text.split())


def _load_valid_titles(db_path: Path) -> set[str]:
    conn = sqlite3.connect(db_path, check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute("SELECT title FROM documents")
    titles = {row[0] for row in cursor.fetchall()}
    conn.close()
    return titles


@dataclass
class PostprocessGenerationConfig:
    generation_path: Path
    output_path: Path
    # Path to the FActScore SQLite DB. When provided, records whose topic is
    # not found in the DB are skipped.
    factscore_db_path: Optional[Path] = None
    # Optional path to the prompts JSONL passed into the generator. When
    # provided and a record has fields like "topic" / "original_prompt"
    # (e.g. RAG-prefixed prompts), they are used in lieu of regex extraction.
    prompts_path: Optional[Path] = None


def _load_prompt_meta(prompts_path: Path) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    with prompts_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            meta[rec["prompt"]] = rec
    return meta


@pyrallis.wrap()
def main(config: PostprocessGenerationConfig) -> None:
    valid_titles: set[str] | None = None
    if config.factscore_db_path is not None:
        valid_titles = _load_valid_titles(config.factscore_db_path)
        print(f"Loaded {len(valid_titles)} valid titles from {config.factscore_db_path}")

    prompt_meta: dict[str, dict] = {}
    if config.prompts_path is not None:
        prompt_meta = _load_prompt_meta(config.prompts_path)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    skipped = 0
    with config.generation_path.open() as fin, config.output_path.open("w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt: str = record["prompt"]
            text: str = record["text"]

            meta = prompt_meta.get(prompt, {})
            original_prompt: str = meta.get("original_prompt", prompt)
            topic = meta.get("topic") or _extract_topic(original_prompt)

            # If the prompt was RAG-wrapped (passages + tags around the
            # original prompt), drop the entire wrapped prompt and prepend
            # original_prompt so subsequent stripping operates on
            # "{original_prompt}{continuation}".
            if original_prompt != prompt:
                text = original_prompt + text.removeprefix(prompt)

            if valid_titles is not None and topic not in valid_titles:
                print(f"Skipping topic not in FActScore DB: {topic!r}")
                skipped += 1
                continue

            output = text.removeprefix(_prompt_prefix(topic, original_prompt))
            output = _clean_text(output)

            fout.write(json.dumps({"topic": topic, "output": output}) + "\n")
            written += 1

    if skipped:
        print(f"Skipped {skipped} records with topics not in the FActScore DB.")
    print(f"Wrote {written} records to {config.output_path}")


if __name__ == "__main__":
    main()
