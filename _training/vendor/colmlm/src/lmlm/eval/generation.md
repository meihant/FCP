# Text Generation Scripts

Two generation backends are provided:

- **vLLM** — three scripts, one per model family (fastest for batch generation).
- **HuggingFace `transformers`** — a single script, [`hf_generate.py`](hf_generate.py), that drives the
  *same* asker / Co-LMLM retrieval loop through `model.generate()`. No vLLM server required, so it is
  the simplest way to get started and is convenient for single-GPU runs and debugging.

All scripts read prompts from a JSONL file (`{"prompt": "..."}` per line) and write results to a JSONL
file with at least `{"prompt": "...", "text": "..."}`. Template configs live in
[`configs/generate/`](configs/generate/).

---

## 1. Regular LM (`vllm_generate.py`)

Straightforward text generation for a standard language model (e.g. one trained
with [`lm_baseline`](../lm_baseline)). No retrieval, no annotation tokens.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/vllm_generate.py \
    --config_path src/lmlm/eval/configs/generate/lm_template.yaml
```

Config: [`configs/generate/lm_template.yaml`](configs/generate/lm_template.yaml)

---

## 2. LMLM-Asker (`vllm_asker_generate.py`)

Generation with question-based retrieval. When the model emits `</QUESTION>`,
the question (between `<FACT>` and `</QUESTION>`) is extracted, retrieval is
performed against an `AskerIndex`, and the retrieved answer is injected
(immediately followed by `</FACT>`) before generation resumes.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/vllm_asker_generate.py \
    --config_path src/lmlm/eval/configs/generate/asker_template.yaml
```

Config: [`configs/generate/asker_template.yaml`](configs/generate/asker_template.yaml)

---

## 3. Co-LMLM (`vllm_retriever_generate.py`)

Generation with hidden-state retrieval. vLLM generates text; when `<FACT>` is
produced, a separate HF model extracts the hidden state at that position, which
is used as a query vector against a `RetrieverIndex`. A `ThreadPoolExecutor`
runs retrieval concurrently with GPU generation.

When sharing a single GPU, set `gpu_memory_utilization` low enough (e.g. 0.5)
to leave room for the HF model. With two GPUs, point `hf_device` to the second
one and increase `gpu_memory_utilization`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/vllm_retriever_generate.py \
    --config_path src/lmlm/eval/configs/generate/retriever_template.yaml
```

Config: [`configs/generate/retriever_template.yaml`](configs/generate/retriever_template.yaml)

---

## 4. HuggingFace backend (`hf_generate.py`)

The same asker / Co-LMLM retrieval loop, driven through transformers'
`model.generate()` instead of vLLM. Select the model family with
`--model_type asker|retriever`; the retrieval semantics are identical to the
vLLM scripts above (asker queries an `AskerIndex` on `</QUESTION>`; the
retriever extracts the `<FACT>` hidden state and queries a `RetrieverIndex`).

For **interactive / single-prompt** use, the `load_retriever_generator(...)` factory in this module
returns a ready generator whose `.generate(prompt)` returns a `GenerationResult` (with `.text`,
`.retrieved_entries`, `.num_retrievals`, ...) — this is what the
[Quick Start](../../../README.md#quick-start) uses:

```python
from lmlm.eval.hf_generate import load_retriever_generator
gen = load_retriever_generator("./CoLMLM-360M-FW", "./co-lmlm-wiki-index",
                               db_path="./co-lmlm-wiki-index/entries.db")
result = gen.generate("The chemical symbol for the element gold is")
print(result.text, [(e.text_value, e.score) for e in result.retrieved_entries])
```

For **batch** generation over a prompts file, run it as a script:

```bash
# Co-LMLM (retriever)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/hf_generate.py \
    --model_type retriever \
    --model_path ./CoLMLM-360M-FW \
    --index_path ./co-lmlm-wiki-index \
    --index.db_path ./co-lmlm-wiki-index/entries.db \
    --prompts_path src/lmlm/eval/configs/generate/prompts_example.jsonl \
    --output_path out.jsonl

# LMLM-Asker
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/hf_generate.py \
    --model_type asker \
    --model_path <asker_checkpoint> --index_path <asker_index> \
    --prompts_path src/lmlm/eval/configs/generate/prompts_example.jsonl \
    --output_path out.jsonl
```

Main config class: `HFGenerateConfig` in [`hf_generate.py`](hf_generate.py). Fields can be set via
`--config_path` and/or overridden on the command line. It shares the retrieval / generation fields with
the vLLM configs and adds an `index` block ([`IndexLoadConfig`](../index/index_loading_config.py)) that
controls index loading — e.g. `index.db_path`, `index.use_sqlite_id_mapping`, `index.nprobe`.

---

## Output Format

All scripts produce JSONL with at least these fields:

| Field | Description |
|-------|-------------|
| `prompt` | The original input prompt |
| `text` | Full text (prompt + generated continuation) |

The asker and retriever scripts additionally include:

| Field | Description |
|-------|-------------|
| `num_retrievals` | Number of successful retrieval operations |
| `failed_retrievals` | Number of failed retrieval attempts |

## Prompts File

A simple JSONL file with one prompt per line:

```jsonl
{"prompt": "National Liberal Party"}
{"prompt": "The Green Revolution"}
```

See [`configs/generate/prompts_example.jsonl`](configs/generate/prompts_example.jsonl) for an example.
