# Co-LMLM TOFU evaluation

Reproducible TOFU (unlearning) evaluation for our **LMLM-retriever (Co-LMLM)** models.
The canonical TOFU metric math is vendored verbatim under `open_unlearning/` (from
open-unlearning, MIT License) and wired to our own `lmlm` retrieval/generation/index
stack (no Hydra — a pyrallis entrypoint composes the fixed metric DAG; see
`metric_config.py`).

## What it computes

The TOFU benchmark's 6 summary metrics, headlined by:
- **Forget Quality** — KS-test p-value between the *unlearned* and *retain* models'
  per-example forget truth-ratio distributions (>0.05 ⇒ effective forgetting).
- **Model Utility** — harmonic mean of 9 retain/real-authors/world-facts submetrics
  (Prob × ROUGE × Truth-Ratio).

For Co-LMLM, "unlearning" = **deleting the forget facts from the retrieval DB**, no
gradient updates. So a full result is **3 runs** over 2 checkpoints × 3 indices:

| run | checkpoint | index | role |
|---|---|---|---|
| base | full | full DB | original model, pre-unlearning |
| unlearned | full | retain DB | unlearned (DB-deletion) model |
| retain | retain | retain DB | gold retain reference |

The retain run must run first: `forget_quality`/`privleak` of the other two compare
against its `TOFU_EVAL.json` (`retain_logs_path`).

The likelihood metrics score the model's *own* tokens with the retrieved
lookup span masked out, on eval answers that have **real retrievals baked in** —
so a retain-DB (wrong) retrieval lowers the correct span's probability. ROUGE uses
live retrieval-augmented generation.

> **Modeling format (v2).** The v2 fact layout is `<FACT>answer</FACT>span` (the
> retrieved answer sits between the FACT tags, the in-text span outside; no
> `<ANSWER>`/`</ANSWER>` tokens). The masking, eval-set builder, and retrieval-baking
> emit this form; `compute_retriever_org_mask` masks `<FACT> … </FACT>`. A v2 TOFU
> reproduction needs v2-format TOFU checkpoints + indices (trainable via the
> pipeline's `run_train`/`run_index` stages from a v2 base model).

### Merging the wiki index on the fly (real authors / world facts)

The TOFU indices only contain the synthetic author bios, so the out-of-domain
real-author / world-fact questions (part of Model Utility) cannot be answered from
them — live ROUGE generation would retrieve garbage. Set `extra_index_paths` (a
`lmlm.index.multi_index.MultiIndex`) to also search the **full wiki index** at eval
time and merge results by score; the pipeline does this by default
(`merge_wiki_index_in_eval: true`). This is sound because the TOFU checkpoints are
light finetunes of the wiki retriever, so they share its embedding space and scores
are comparable across indexes (verified: a TOFU retriever checkpoint retrieves
"Shakespeare"/"Orwell"/"Paris" from the wiki index at ~0.89 vs the native 0.92).
TOFU synthetic forget-authors are not in Wikipedia, so this does not leak forget
facts into the unlearned run. Only the ROUGE metrics change; all likelihood metrics
(forget_quality, probability, truth-ratio, privleak) are identical with or without
the merge. No index is copied on disk — each is searched in place and merged in RAM.

## Run it

The `configs/` directory holds **templates** (`*.template.yaml`) with `<...>`
placeholders — copy one, fill in your paths, and pass it via `--config_path`.

End-to-end (optionally train + index, then build eval set → bake retrievals →
3 eval runs → `RESULTS.md`):

```bash
cp src/lmlm/eval/tofu/configs/pipeline.template.yaml /tmp/my_pipeline.yaml
# edit /tmp/my_pipeline.yaml: fill in <...> paths
PYTHONPATH=src uv run python -m lmlm.eval.tofu.pipeline --config_path /tmp/my_pipeline.yaml
```

Set `run_train: true` / `run_index: true` (with filled-in `train_full_config`,
`train_retain_config`, `index_configs` from `train.template.yaml` /
`index.template.yaml`) to also train the checkpoints and build the indices first;
leave them false to run over existing artifacts.

### Stages individually

```bash
# 1. gold annotated eval set (combine fact-annotation shards + HF locuslab/TOFU)
PYTHONPATH=src uv run python -m lmlm.eval.tofu.build_evalset \
    --annot_root <annotation_inputs_*_v2> --output_dir <work_dir>/evalset_gold

# 2. bake real retrievals into the <FACT> answers (one per eval-set file; bake.template.yaml)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python -m lmlm.eval.tofu.bake_retrievals \
    --config_path <filled-in bake config>

# 3. one eval run (retain reference first, then unlearn + base with its logs; eval.template.yaml)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run python -m lmlm.eval.tofu.run_tofu_eval \
    --config_path <filled-in eval config>
```

## Eval-set data provenance

The likelihood/ROUGE metrics consume LMLM-annotated TOFU QA JSONs. `build_evalset.py`
reconstructs the raw TOFU rows from HF `locuslab/TOFU` (0-based index, verified to align
with the fact-annotation shard ids) and merges the per-field fact-annotation shards
under `annotation_inputs_*_v2/`. `bake_retrievals.py` then replaces the gold `<ANSWER>`
placeholders with real top-1 retrievals: forget/retain against the full TOFU index,
ra/wf against the full wiki index, and forget against the retain TOFU index for the
unlearning forget set (`TOFU_QA_forget-retain3.8k.json`).

## Plots (Co-LMLM vs Standard-NPO)

`plot_tofu_npo.py` reproduces the paper's Fig. 4/5 comparison (Forget Quality,
Model Utility, Forget/Retain Answer ROUGE vs unlearning steps) of our Co-LMLM
(Base → Unlearn) against a Standard-NPO baseline trajectory, with a Retain (Ideal)
reference star. The Co-LMLM Base/Unlearn points come from our pipeline's
`<runs_subdir>/{base,unlearn}` eval outputs (`--lmlm_results_dir`,
`--runs_subdir`). The Standard-NPO trajectory is read from `--npo_csv` and the
Retain (Ideal) star from `--retain_eval` — both belong to the **Standard** baseline
family (a SmolLM2-360M model, not our Co-LMLM), and default to paths under
`LMLM_TOFU_DATA_DIR` (unset by default). Either is skipped if unset or unreadable.

```bash
PYTHONPATH=src uv run python -m lmlm.eval.tofu.plot_tofu_npo \
    --lmlm_results_dir <work_dir> --npo_csv <NPO metrics.csv> \
    --out <work_dir>/figs/fig_Co-LMLM_TOFU_NPO.pdf
```

## Layout

```
run_tofu_eval.py     pyrallis entrypoint: build RetrieverEvalAdapter + run TOFUEvaluator
retriever_adapter.py RetrieverEvalAdapter + compute_retriever_org_mask (Co-LMLM glue)
metric_config.py     the composed TOFU metric/dataset DAG (replaces Hydra config tree)
build_evalset.py     gold annotated eval set (Step A): shards + HF -> JSON
bake_retrievals.py   real-retrieval baking (Step B)
pipeline.py          end-to-end orchestrator (train -> index -> eval-set -> 3 runs -> RESULTS.md)
plot_tofu_npo.py     Co-LMLM vs Standard-NPO comparison plot (paper Fig. 4/5)
open_unlearning/     vendored open-unlearning eval runtime (metric math, de-Hydra'd)
configs/             pyrallis config templates (*.template.yaml) for every stage
```
