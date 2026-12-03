# Golden-evidence evaluation

Ten datasets, four methods, trained 20B checkpoints. Packaged inputs retain the
pre-DeepSeek completions; use explicitly released corrected inputs via `--data`.
Each dataset provides `pre-processing.py`, `generation.py` and `evaluation.py`.

## Setup

Keep source code in projects; models, environments, data and caches in work.
Use an existing tested conda environment, or create one before installing the
project-pinned GPU dependencies with `python -m pip` inside that environment:

```bash
export HF_HOME=/cluster/work/projects/nn9851k/mht/cache/huggingface
export PIP_CACHE_DIR=/cluster/work/projects/nn9851k/mht/cache/pip
export TMPDIR=/cluster/work/projects/nn9851k/mht/cache/tmp
conda create --prefix /cluster/work/projects/nn9851k/mht/envs/fcp_eval python=3.11 pip
conda activate /cluster/work/projects/nn9851k/mht/envs/fcp_eval
```

Runtime dependencies include PyTorch, Transformers, tokenizers, safetensors,
FlashAttention, vLLM for extraction, Flair for NER, FAISS and Co-LMLM vendor
packages. Match CUDA and architecture to the tested environment. Retained GPU
preflight checks must pass; CPU tests alone do not establish GPU correctness.

## Protocol

Only **golden evidence** is enabled. Historical retrieval files remain for
provenance; their preparation and evaluation entry points are disabled.
Zero-shot natural completion, BF16 greedy decoding, KV cache, batch 32, at most
32 answer tokens, normal EOS stopping and a 4096-token total window. No new
universal length filter, silent truncation, question dropping or answer leakage.

- Vanilla: `context + "\n\n" + completion`.
- FCP: original-question-guided triples followed by completion. Failed extraction
  uses the empty-triple template plus original context and completion.
- KLLM: context and completion undergo input-only NER/anonymization; generated
  identifiers are restored. Identifier/type tokens consume the answer budget.
- **Co-LMLM+RAG**: `context + "\n\n" + completion` enters generation; the same
  context builds an independent per-question index, including counterfactual
  contexts. Top-1, cosine >=0.7, unlimited retrieval, native fallback on misses.
  Only visible answer tokens count toward 32; injected facts consume the window.

Co-LMLM policy: `context_completion_context_index_v1`. Use new output directories;
do not resume or relabel historical completion-only results. Native/cache audits
and Gemma sliding-window rollback compaction remain enabled.

Six Groundedness datasets (NQ, verified-TriviaQA, SQuAD, verified-SealQA, HotpotQA,
2WikiMultiHopQA) run all four methods and architectures. Four Faithfulness sets
(CounterFact, ZsRE, NQ-Swap, FaithfulnessQA) run on 360M only: **112 cells**.
Verified subsets are automatically filtered, not official or human-verified splits.

## Usage

```bash
python eval/nq/generation.py --architecture smollm360m --method colmlm \
  --checkpoint /path/to/Co-LMLM-360M-20B --vendor-src /path/to/Co-LMLM/src \
  --annotator-model /path/to/CoLMLM-Fact-Span-Annotator \
  --out /path/to/new-results/nq/colmlm-rag
python eval/nq/evaluation.py /path/to/new-results/nq/colmlm-rag/predictions.jsonl
```

Replace the dataset directory and method as needed. Custom KLLM inputs require
matching `--anonymous-data`; custom FCP inputs must retain the derived triples.
Package hashes, input order and resume signatures are verified.

Scores use normalized answer/alias containment, not whole-output exact match.
SealQA requires every AND-of-OR alias group. Report six-set Groundedness and
four-set Faithfulness means only with complete members. Generation timing fields
are not comparable end-to-end costs; the separate NQ200, three-repeat, batch-1
benchmark includes online method preprocessing and index construction.

Corrected final-only records are published under the existing model repository
`meihant/AnonymousModel-mht/factoid_qa_benchmarks_for_base_model/<dataset>/`.
They contain exactly `id`, `evidence`, `question`, `completion`, `answer`, `alias`,
`required_alias_groups`. Successful single-round review and integrity checks gate
automatic publication. Independent semantic spotchecking still gates full GPU
evaluation. No historical completion or model-specific representation is published.
