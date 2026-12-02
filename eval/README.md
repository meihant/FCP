# 20B evaluation: frozen prefixes before DeepSeek review

This release packages the **existing, pre-DeepSeek** ten-dataset evaluation.
It does not include any pending DeepSeek completion repairs and does not claim
that the new 32-token GPU runs have completed. The historical `evaluation/`
directory is preserved separately.

Each dataset has the three requested entry points:

- `pre-processing.py`: materialize immutable inputs; optionally regenerate
  question-guided FCP triples, input-only KLLM anonymization, or retrieval evidence.
- `generation.py`: generate predictions with a supplied **20B checkpoint**.
- `evaluation.py`: score saved predictions without a model or LLM judge.

| Group | Directory | Frozen questions |
|---|---|---:|
| Groundedness | `nq` | 2,735 |
| Groundedness | `triviaqa` (verified-TriviaQA) | 3,389 |
| Groundedness | `squad` | 9,966 |
| Groundedness | `sealqa` (verified-SealQA) | 127 |
| Groundedness | `hotpotqa` | 5,568 |
| Groundedness | `2wikimultihopqa` | 12,506 |
| Faithfulness | `counterfact` | 21,919 |
| Faithfulness | `zsre` | 18,369 |
| Faithfulness | `nq_swap` | 4,577 |
| Faithfulness | `faithfulnessqa` | 6,652 |

The verified-* names denote custom automatically LLM-filtered subsets, not
official splits or human verification. Their source documents, summaries,
selection artifacts and prompts are included. The frozen population is the
reproducibility target; regenerating summaries can select a different population.
Other datasets reuse the already selected evidence, completion prefixes and
aliases. Materialization performs no new population filtering or rewriting.

## Protocol and scope

Use zero-shot natural completion, BF16, greedy decoding, KV cache, batch **32**,
at most **32 answer tokens**, normal EOS stopping, and a **4096-token total window**.
There is no new universal 512-token filter, silent truncation, question dropping,
few-shot example, `Context:` header or question-in-quotes wrapper.

The six Groundedness datasets run golden and retrieval evidence for four methods
(Vanilla, FCP, KLLM, Co-LMLM) and four architectures (SmolLM2-135M, 360M, 1.7B,
Gemma-1B). The four Faithfulness datasets run **360M golden evidence only**.
This is a 208-cell code scope; publishing it does not release held cluster jobs.

Golden evidence uses the released supplied contexts. Retrieval evidence uses
the frozen full-Wikipedia retrieval results for the same questions, prefixes,
answers and order. Vanilla/FCP/KLLM share the Qwen3-Embedding-8B Top-3 passages.
Co-LMLM instead retrieves from its trained-model-specific global fact index.
There are no retrieval-evidence Faithfulness cells.

Method inputs:

```python
# Vanilla
context + "\n\n" + completion
# FCP: original-question-guided Qwen3-8B high-recall v4
fcp_prompt(triples) + completion
# FCP: unusable extraction or transformed-input overflow
fcp_prompt("") + full_context + "\n\n" + completion
```

FCP extraction receives only the original question and context (CounterFact uses
its original completion). Split at 512 chunk-tokenizer tokens; extract at 2048,
retry exhausted/empty outputs at 4096; retain complete nonempty blocks, merge
and deduplicate. Labels and aliases never enter extraction. Regenerating
retrieval evidence invalidates golden triples and requires new extraction.

KLLM applies Flair NER and input-only anonymization to context plus completion,
then restores generated identifiers. Its type/identifier tokens consume the
32-token budget. A changed input requires new anonymization maps.

Golden Co-LMLM annotates and encodes each supplied context independently,
including counterfactual contexts. Its generation prompt is **only the completion**:
the raw context is used for index construction, never prepended to the prompt.
Retrieved facts are injected through the normal Co-LMLM mechanism. Retrieval
Co-LMLM uses the same completion-only generation and retrieval decoder, with the
independent full-Wikipedia index built with that checkpoint instead.
Both use Top-1, inclusive cosine threshold 0.7, no retrieval-count cap, and native
rollback followed by ordinary greedy generation on a miss. Only visible content
tokens count toward 32; injected facts still consume the total window.

Golden evidence names the shared supplied evidence, not a guarantee that every
method preserves or successfully uses it. This is a complete-system comparison:
extraction, annotation, anonymization and retrieval can affect answer quality.
Keep every frozen question, including preprocessing or lookup failures; do not
select successful cases using scoring labels. KLLM missing an entity mention
can leave it unchanged in the text rather than remove that information.

This Co-LMLM prompt policy is `completion_only_context_index_v1`. Older golden
Co-LMLM runs received `context + completion` as well as the local index. Their
scores are a separate configuration and must not be resumed or merged as this
policy. Model weights, annotator/embedding/index construction, Top-1/0.7,
retrieval fallback, answer budget, batch size and decoder settings are unchanged.

The independent FP32 cache audits, native/singleton checks, fault detection and
Gemma sliding-window rollback compaction remain enabled. BF16 batch-1/batch-32
token differences are diagnostic, not an exact-equality acceptance gate.

## Commands

Run from the repository root with local checkpoints and dependency environments.
Use separate output directories for each architecture, method and evidence suite.

```bash
python eval/nq/pre-processing.py --method fcp --output /tmp/nq.json
python eval/nq/generation.py --architecture smollm360m --method fcp \
  --checkpoint /path/to/FCP-360M-20B --out /path/to/results/nq/fcp
python eval/nq/evaluation.py /path/to/results/nq/fcp/predictions.jsonl

# Fixed retrieval evidence, already extracted with the same question-guided prompt
python eval/nq/generation.py --architecture smollm360m --method fcp \
  --suite retrieval_evidence --checkpoint /path/to/FCP-360M-20B \
  --out /path/to/results/retrieval/nq/fcp
python eval/nq/evaluation.py /path/to/results/retrieval/nq/fcp/predictions.jsonl \
  --suite retrieval_evidence

# Regenerate representations; --out is forwarded to the selected stage.
python eval/nq/pre-processing.py --stage extract --model /path/to/Qwen3-8B \
  --chunk-tokenizer /path/to/pinned-tokenizer.json --out /path/to/new-triples
python eval/nq/pre-processing.py --stage anonymize --model /path/to/flair-model.pt \
  --out /path/to/new-anonymous.json
# Pass --data and --anonymous-data together when using changed inputs.

python eval/nq/generation.py --architecture smollm360m --method colmlm \
  --checkpoint /path/to/Co-LMLM-360M-20B --vendor-src /path/to/Co-LMLM/src \
  --annotator-model /path/to/CoLMLM-Fact-Span-Annotator \
  --out /path/to/results/nq/colmlm
```

Replace `nq` with another dataset directory. Vanilla/KLLM use the same generation
interface with their own matching trained checkpoints. Frozen KLLM maps are
included and bound to input hashes. The packaged dataset hashes are checked
before every entry point; edited inputs must be supplied explicitly via `--data`.

For regenerated verified subsets, use `--stage summarize --model PATH
--evidence-tokenizer PATH --out PATH` under `triviaqa` or `sealqa`. The model
independently answers its summaries without labels; selection compares those
answers with references afterwards. `source_reference/` preserves original
cluster provenance only; the portable entry point uses `_current/summarize.py`.

For full-index Co-LMLM and optional Wikipedia retrieval regeneration, see
[the index interface](INDEXES.md). Large Wikipedia indexes and model weights are
external assets, not included in Git. No index is built from answers or aliases.

## Metrics and timing

The primary metric is accepted-alias containment after symmetric Unicode and
number-aware punctuation normalization. SealQA requires every required alias
group to be matched. The scorer also reports historical alias matching as a
separate field. Neither is whole-output exact match or semantic LLM grading.
All predictions must match the complete source ID order; missing or duplicate
rows fail scoring. Report unweighted six-set Groundedness and four-set
Faithfulness means only when every member is complete.

These are **quality** entry points. Baseline generation timing excludes offline
retrieval/extraction/NER, whereas online Co-LMLM includes context indexing.
Do not compare those timing fields as end-to-end inference costs. The separate
200-question, three-repeat, batch-1 speed experiment is not run by these scripts.

Dependencies include PyTorch, Transformers, tokenizers, safetensors, FlashAttention,
vLLM (extraction/filtering), Flair (NER), FAISS and the Co-LMLM vendor dependencies.
GPU runtime compatibility is checked by the retained audits. CPU packaging tests
do not establish GPU correctness or new benchmark scores.

## Canonical runtime and corrected benchmark releases

All subsequent cluster quality evaluations, including the current NQ 20B replay,
execute these per-dataset entry points from an immutable Git commit. Cluster
wrappers only select assets, launch processes and collect receipts; they do not
carry separate generation or scoring implementations. Record that commit and
input SHA-256 with every result. Never follow a moving branch during a run.

After single-round DeepSeek completion repair and the required independent
post-generation spotcheck pass, corrected inputs are published in the existing
**model** repository `meihant/AnonymousModel-mht`, under
`factoid_qa_benchmarks_for_base_model/<dataset>/`. This is a benchmark directory
inside that repository, not a separately created Hugging Face dataset repository.
All ten datasets share the field schema defined by `_current/benchmark_data.py`.
The directory name also contains the four Faithfulness datasets. All text,
metadata and documentation in the release are English.

`evaluation.json` contains supplied-context evidence. The six Groundedness
folders additionally contain `retrieval_evaluation.json`. All files contain
exactly seven fields: `id`, `evidence`, `question`, `completion`, `answer`,
`alias`, and `required_alias_groups`. `alias` contains existing accepted variants
other than the primary answer and is empty when none exist. SealQA preserves
its AND-of-OR answer groups; the other datasets use one OR group.

Only the final completion is published. No previous completion, rewrite log,
triples or anonymization map is included in the public benchmark records.
Dataset names, evidence types, source/code versions and checksums are stored
in the dataset-level manifest and README. The loader adapts the seven fields
to the existing scorer and verifies the file against the release manifest.

Use corrected files through `--data`. For FCP, prepare a derived local input by
joining the unchanged original question-guided triples on stable IDs. All current
datasets have a nonempty original question, and neither that question nor the
context is rewritten, so the existing triples are reused. Do not run FCP directly
on a plain benchmark file without adding its method representation.
For KLLM, regenerate only rows whose context or completion changed using
`pre-processing.py --stage anonymize`, merge unchanged mappings in source order,
and bind the merged map to the complete new input hash. Supply that map through
`--anonymous-data`. No model-facing transformation sees answers or aliases.
