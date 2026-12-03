"""Format prompts with retrieved passages using the RAG tag template.

Reads a JSONL produced by ``retrieve_rag_passages.py`` (each record carries a
``passages`` list of strings plus the original prompt fields), wraps the
passages and original prompt with the RAG tag template, and writes a new
JSONL where the ``prompt`` field is the wrapped prompt (the unwrapped prompt
is preserved as ``original_prompt``).

If the wrapped prompt would exceed ``max_seq_length`` tokens against
``tokenizer_path``, trailing passages are dropped until it fits.

Usage:
    uv run python -m lmlm.eval.prepare_rag_prompts \
        --input_path popqa_prompts_n1399_rewritten_rag4_passages.jsonl \
        --output_path popqa_prompts_n1399_rewritten_rag4.jsonl \
        --tokenizer_path HuggingFaceTB/SmolLM2-360M \
        --top_k 4
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pyrallis
from loguru import logger
from tqdm import tqdm


_ORIGINAL_INSTRUCTION = (
    "Answer the question or complete the prompt based on the given document. "
    "The following are given documents:"
)


@dataclass
class PrepareRagPromptsConfig:
    input_path: Path
    output_path: Path
    tokenizer_path: str
    # Cap on passages used; the input may contain more from a larger
    # retrieval cache. Will shrink further if max_seq_length is exceeded.
    top_k: int
    max_seq_length: int = 1024
    # Template name. "tag" = <passage>...</passage> + Question:/Answer:.
    # "original" = legacy memgpt-style instruction prefix.
    template: str = "tag"


def _build_rag_tag_template(
    passages: list[str], original_prompt: str, k: int
) -> str:
    """RAG tag template: <passage>...</passage> blocks + Question:/Answer: cue."""
    docs = "\n".join(f"<passage>\n{p}\n</passage>" for p in passages[:k])
    suffix = f"Question: {original_prompt}\nAnswer:"
    if k == 0:
        return suffix
    return docs + "\n" + suffix


def _build_original_template(
    passages: list[str], original_prompt: str, k: int
) -> str:
    """Legacy RAG template (memgpt-style)."""
    return (
        _ORIGINAL_INSTRUCTION
        + "\n"
        + "\n".join(passages[:k])
        + "\n\n"
        + original_prompt
    )


def _build_answer_stub_template(
    passages: list[str], original_prompt: str, k: int
) -> str:
    """RAG template ending in a fixed "The answer is" answer stub, appended after the
    raw question. Question-agnostic (no cloze rewrite): a base LM reads the passages +
    question and, cued by the stub, emits the answer instead of continuing the documents.
    Best-performing stub in the QA template sweep. NOTE: intended for QA datasets only —
    do not use for completion datasets like T-REx."""
    if k == 0:
        return f"{original_prompt}\nThe answer is"
    return (
        "The following are given documents:\n"
        + "\n".join(passages[:k])
        + "\n\n"
        + original_prompt
        + "\nThe answer is"
    )


_TEMPLATE_BUILDERS = {
    "tag": _build_rag_tag_template,
    "original": _build_original_template,
    "answer_stub": _build_answer_stub_template,
}


@pyrallis.wrap()
def main(config: PrepareRagPromptsConfig) -> None:
    from transformers import AutoTokenizer

    if config.template not in _TEMPLATE_BUILDERS:
        raise ValueError(
            f"Unknown template {config.template!r}; "
            f"choices: {list(_TEMPLATE_BUILDERS)}"
        )
    build_template = _TEMPLATE_BUILDERS[config.template]

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path)

    config.output_path.parent.mkdir(parents=True, exist_ok=True)

    n_truncated = 0
    n_overflow = 0
    written = 0
    with config.input_path.open("r") as fin, config.output_path.open("w") as fout:
        for line in tqdm(fin, desc="Format"):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            passages: list[str] = rec.get("passages", [])
            original_prompt: str = rec["prompt"]

            k_used = min(config.top_k, len(passages))
            rag_prompt = build_template(passages, original_prompt, k_used)
            while (
                k_used > 0
                and len(tokenizer.encode(rag_prompt)) > config.max_seq_length
            ):
                k_used -= 1
                rag_prompt = build_template(passages, original_prompt, k_used)

            if k_used < min(config.top_k, len(passages)):
                n_truncated += 1
            if (
                k_used == 0
                and len(tokenizer.encode(rag_prompt)) > config.max_seq_length
            ):
                n_overflow += 1

            rec_out = {k: v for k, v in rec.items() if k != "passages"}
            rec_out["original_prompt"] = original_prompt
            rec_out["prompt"] = rag_prompt
            rec_out["rag_top_k"] = k_used
            fout.write(json.dumps(rec_out) + "\n")
            written += 1

    logger.info(
        f"Wrote {written} formatted prompts to {config.output_path} "
        f"(truncated={n_truncated}, still_overflow={n_overflow})"
    )


if __name__ == "__main__":
    main()
