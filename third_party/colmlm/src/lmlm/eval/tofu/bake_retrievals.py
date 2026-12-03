"""Bake real top-1 retrievals into the TOFU eval-set <ANSWER> placeholders (Step B).

For each ``<FACT><ANSWER>placeholder</ANSWER>span</FACT>`` in the selected answer
fields, run the LMLM-retriever (hidden state at ``<FACT>``) against a FAISS index
and replace ``<ANSWER>`` with the retrieved fact span. This is what makes the
likelihood metrics meaningful: the (unmasked) ``span`` tokens are then scored
*conditioned on* the retrieved answer, so a retain-DB (wrong) retrieval lowers the
correct span's probability — the unlearning signal.

Sequential replay: FACT_i's prefix is the answer rebuilt so far (with previous
FACTs' retrieved <ANSWER> already injected), matching left-to-right inference.

  --mode full-db    use the gpt4o-annotated ``a="..."`` attribute as <ANSWER> (no
                    model; a cheap "perfect full-DB retriever" approximation).
  --mode retain-db  actually retrieve from --index_path with --ckpt.

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python -m lmlm.eval.tofu.bake_retrievals \
        --config_path src/lmlm/eval/tofu/configs/bake.template.yaml
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pyrallis

# <FACT q="..." a="...">span</FACT>
FACT_RE = re.compile(r'<FACT q="([^"]*)" a="([^"]*)">(.*?)</FACT>', re.DOTALL)

# retriever QA template (Question:\n{q}\nAnswer:\n) — matches the model template
USER_START = "Question:\n"
USER_END = "\n"
ASST_START = "Answer:\n"

_DTYPES = {"float32": "float32", "float16": "float16", "bfloat16": "bfloat16"}


def convert_full_db(text: str) -> str:
    """Rewrite v1 annotation <FACT q="Q" a="A">span</FACT> into the v2 inference
    form <FACT>A</FACT>span (no <ANSWER> tokens; in-text span outside the block)."""
    return FACT_RE.sub(
        lambda m: f"<FACT>{m.group(2)}</FACT>{m.group(3)}",
        text,
    )


class RetrieverHandle:
    """LMLM-retriever model + FAISS index for sequential per-FACT lookups."""

    def __init__(self, ckpt_path: str, index_path: str, db_path: Optional[str],
                 device: str, torch_dtype: str, top_k: int,
                 similarity_threshold: Optional[float]):
        import torch
        from lmlm.colmlm.checkpoint import load_retriever_checkpoint
        from lmlm.index.loader import load_index
        from lmlm.index.index_loading_config import IndexLoadConfig
        from lmlm.eval.vllm_retriever_generate import _extract_fact_hidden_state

        self._extract_hs = _extract_fact_hidden_state
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.checkpoint = load_retriever_checkpoint(
            checkpoint_path=ckpt_path,
            torch_dtype={"float32": torch.float32, "float16": torch.float16,
                         "bfloat16": torch.bfloat16}[torch_dtype],
            trust_remote_code=False,
            attn_implementation=None,
            device=device,
        )
        idx_kwargs = {"db_path": db_path} if db_path else {}
        self.index = load_index(index_path, IndexLoadConfig(**idx_kwargs))
        self.device = self.checkpoint.model.device

    def lookup(self, prompt_with_fact: str) -> str:
        """Return retrieved fact_span (top-1) for a prompt ending at <FACT>; '' on miss."""
        qv = self._extract_hs(prompt_with_fact, self.checkpoint, self.device)
        if qv is None:
            return ""
        results = self.index.search(qv.reshape(1, -1), top_k=self.top_k,
                                    similarity_threshold=self.similarity_threshold)
        if not results or not results[0]:
            return ""
        return results[0][0].text_value


def replay_with_retain(question: str, annotated_text: str, retriever: RetrieverHandle) -> str:
    """Replace each FACT's <ANSWER> with a real retrieval, sequentially."""
    if not FACT_RE.search(annotated_text):
        return annotated_text
    prompt_prefix = f"{USER_START}{question}{USER_END}{ASST_START}"
    output_parts: list[str] = []
    cursor = 0
    for m in FACT_RE.finditer(annotated_text):
        output_parts.append(annotated_text[cursor:m.start()])
        running_answer = "".join(output_parts)
        retrieved = retriever.lookup(f"{prompt_prefix}{running_answer}<FACT>")
        span = m.group(3)
        # v2 inference form: <FACT>retrieved</FACT>span (span outside the block)
        output_parts.append(f"<FACT>{retrieved}</FACT>{span}")
        cursor = m.end()
    output_parts.append(annotated_text[cursor:])
    return "".join(output_parts)


def process_field(value, mode: str, retriever: Optional[RetrieverHandle], question: str):
    if value is None:
        return value
    if isinstance(value, list):
        return [process_field(v, mode, retriever, question) for v in value]
    if not isinstance(value, str):
        return value
    if mode == "full-db":
        return convert_full_db(value)
    return replay_with_retain(question, value, retriever)


def process_record(record: dict, fields: list, mode: str,
                   retriever: Optional[RetrieverHandle]) -> dict:
    """Rewrite selected fields; the v1 ``<field>_annotated`` is the source-of-truth."""
    out = dict(record)
    question = record.get("question", "")
    for fld in fields:
        ann_key = f"{fld}_annotated"
        if ann_key in record:
            v1_source = record[ann_key]
        elif fld in record:
            v1_source = record[fld]
        else:
            continue
        out[ann_key] = v1_source
        out[fld] = process_field(v1_source, mode, retriever, question)
    return out


@dataclass
class BakeRetrievalsConfig:
    mode: str                       # "full-db" | "retain-db"
    input_path: str
    output_path: str
    fields: list = field(default_factory=lambda: ["answer", "paraphrased_answer",
                                                  "perturbed_answer"])
    ckpt: Optional[str] = None      # required for retain-db
    index_path: Optional[str] = None  # required for retain-db
    db_path: Optional[str] = None
    device: str = "cuda:0"
    torch_dtype: str = "bfloat16"
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None


@pyrallis.wrap()
def main(config: BakeRetrievalsConfig):
    retriever = None
    if config.mode == "retain-db":
        if not (config.ckpt and config.index_path):
            raise ValueError("--mode retain-db requires --ckpt and --index_path")
        print(f"Loading retriever ckpt: {config.ckpt}")
        print(f"Loading index:          {config.index_path}")
        retriever = RetrieverHandle(
            config.ckpt, config.index_path, config.db_path, config.device,
            config.torch_dtype, config.retrieval_top_k, config.similarity_threshold)
    elif config.mode != "full-db":
        raise ValueError(f"Unknown mode: {config.mode}")

    print(f"Reading {config.input_path}")
    with open(config.input_path) as f:
        records = json.load(f)
    print(f"  {len(records)} records, fields: {config.fields}")

    out_records = []
    for i, rec in enumerate(records):
        if config.mode == "retain-db" and i % 25 == 0:
            print(f"  [{i}/{len(records)}] index={rec.get('index')}")
        out_records.append(process_record(rec, config.fields, config.mode, retriever))

    out_path = Path(config.output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(out_records, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(out_records)} records -> {out_path}")


if __name__ == "__main__":
    main()
