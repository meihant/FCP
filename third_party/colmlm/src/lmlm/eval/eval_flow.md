Evaluation of LMLM models is done with a target dataset and a background dataset.

The target dataset is used to calculate perplexity and the background dataset is used to create the index for fact
retrieval.

We will demonstrate these steps by using a paired Simple/English Wikipedia dataset (an annotated
`(target, background)` pair; substitute your own dataset id below).

# Unified evaluation (recommended)

For LMLM-asker and LMLM-retriever models, [full_eval.py](full_eval.py) runs steps 2–4 in a
single script: static/normalized perplexity → index building → dynamic replacement → dynamic
perplexity. Output directories are derived automatically, and intermediate outputs can be
deleted after the report with `cleanup: true`.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/full_eval.py --config_path src/lmlm/eval/configs/full_eval/lmlm_asker.yaml
```

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/full_eval.py --config_path src/lmlm/eval/configs/full_eval/colmlm.yaml
```

See example configs in [configs/full_eval/](configs/full_eval/).

---

The individual steps below are still available for fine-grained control or for the LM baseline
(which only needs step 2).

# Step 1: annotate target & background datasets

Simply use the scripts from [src/annotation/annotate](../../annotation/annotate) to annotate the target and background
datasets.

e.g.:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/annotation/annotate/annotate_with_question_hybrid.py --config_path src/annotation/annotate/configs/question_hybrid/wiki_en_simple_pairs.yaml
```

# Step 2:

Calculate static & normalized perplexity using [compute_perplexity.py](compute_perplexity.py).

For the lm baseline:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/compute_perplexity.py --config_path src/lmlm/eval/configs/ppl/lm_baseline.yaml
```

For the lmlm asker:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/compute_perplexity.py --config_path src/lmlm/eval/configs/ppl/lmlm_asker.yaml
```

For the lmlm retriever:

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/compute_perplexity.py --config_path src/lmlm/eval/configs/ppl/colmlm.yaml
```

# Step 2:

Build the index for the background dataset using [build_index.py](../../index/build_index.py):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/index/build_index.py --config_path src/lmlm/eval/configs/index/lmlm_asker.yaml
```

or

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/index/build_index.py --config_path src/lmlm/eval/configs/index/colmlm.yaml
```

# Step 3:

Run dynamic replacement for the dynamic-ppl calculation, using the script for your model variant:

**LMLM-Asker** — [vllm_asker_dynamic_replace.py](vllm_asker_dynamic_replace.py) (vLLM-batched question generation + AskerIndex retrieval):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/vllm_asker_dynamic_replace.py --config_path src/lmlm/eval/configs/dynamic/vllm_lmlm_asker.yaml
```

**Co-LMLM (retriever)** — [batched_retriever_dynamic_replace.py](batched_retriever_dynamic_replace.py) (batched `<FACT>` hidden-state extraction + RetrieverIndex retrieval):

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src uv run src/lmlm/eval/batched_retriever_dynamic_replace.py --config_path src/lmlm/eval/configs/dynamic/batched_retriever.yaml
```

# Step 4:

Calculate perplexity using [compute_perplexity.py](compute_perplexity.py).