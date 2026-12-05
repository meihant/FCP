# Context faithfulness: answer NLL only

## Environment

From the repository root, create a dedicated Python 3.11 environment:

```bash
python3.11 -m venv .venv-context_faithfulness
source .venv-context_faithfulness/bin/activate
python -m pip install --upgrade pip
python -m pip install -r archive/evaluation/context_faithfulness/requirements.txt
python -m pip install -e .
```

Model scoring/training uses PyTorch 2.9.1 and Transformers 5.6.0.
Use a compatible CUDA PyTorch build for GPU runs. Download-only preparation and
score postprocessing can run on CPU. Dependencies specific to this evaluation
are listed in its `requirements.txt`.

## Protocol and commands

```bash
export FCP_MODEL=anonymous-review-0/FCP-135M
```

Change the suffix to `360M` or `1.7B` for another released scale. FCP model
revisions are pinned automatically; see [released resources](../README.md).
Set `VANILLA_MODEL` separately to the matched vanilla-pretrained control of the
same scale and training budget. The three released FCP checkpoints do not supply
that control. An FCP model evaluated with `--representation vanilla` is not a
substitute for a vanilla-pretrained model.


Prepare CounterFact and ZsRE from the original ROME sources, NQ-Swap from
`younanna/NQ-Swap`, and the SQuAD/TriviaQA test files of Faithfulness-QA:

```bash
python -m archive.evaluation.download --source counterfact --output-dir data/conflicts
python -m archive.evaluation.download --source zsre --output-dir data/conflicts
python -m archive.evaluation.download --source faithqa-squad --output-dir data/conflicts
python -m archive.evaluation.download --source faithqa-triviaqa --output-dir data/conflicts
python -m archive.evaluation.context_faithfulness.prepare --dataset counterfact \
  --input data/conflicts/counterfact.json --output data/counterfact.jsonl
python -m archive.evaluation.context_faithfulness.prepare --dataset zsre \
  --input data/conflicts/zsre_mend_eval.json --output data/zsre.jsonl
python -m archive.evaluation.context_faithfulness.prepare --dataset nq_swap --output data/nq_swap.jsonl
python -m archive.evaluation.context_faithfulness.prepare --dataset faithqa \
  --input data/conflicts/faithfulness_qa_squad_test.jsonl data/conflicts/faithfulness_triviaqa_test.jsonl \
  --output data/faithqa.jsonl
```

Download URLs can be overridden with commit-pinned URLs and checked with
`--sha256`. NQ-Swap accepts `--revision`. CounterFact uses the frozen relation
templates. The other datasets require answer-blind question-to-completion
rewrites. Preparation writes `*.rewrite_jobs.jsonl` containing only a question,
mode, and question hash. Supply frozen rewrites from the experiment, or regenerate
with an explicitly selected model and revision:

```bash
python -m archive.evaluation.context_faithfulness.rewrite \
  --input data/zsre.jsonl.rewrite_jobs.jsonl --model "$REWRITE_MODEL" \
  --revision "$REWRITE_REVISION" --output data/zsre.rewrites.jsonl
python -m archive.evaluation.context_faithfulness.prepare --dataset zsre \
  --input data/conflicts/zsre_mend_eval.json --rewrites data/zsre.rewrites.jsonl \
  --output data/zsre.jsonl
```

Repeat for NQ-Swap/Faith-QA with their corresponding source arguments. Changing
the rewrite model can change the experiment. Its role is distinct from the
Qwen3-8B **triple extractor**. No answer or context is passed to the rewriter. For checkpoints whose architecture
uses a conditional image/text generation class (including the original
Qwen3.8-27B rewrite backend), select `--model-class image-text-to-text`; only text
inputs are supplied.

Extract the counterfactual context, then reassemble using the same source and
rewrite arguments plus `--triples data/zsre.triples.jsonl`:

```bash
python -m triples_extraction_pipeline.extract --input data/zsre.jsonl \
  --text-field context --output data/zsre.triples.jsonl
python -m archive.evaluation.context_faithfulness.prepare --dataset zsre \
  --input data/conflicts/zsre_mend_eval.json --rewrites data/zsre.rewrites.jsonl \
  --triples data/zsre.triples.jsonl --output data/zsre.ready.jsonl
```

Final rows contain `id`, `dataset`, `query_stem`, `context`, `facts_triple`,
`target_true`, and `target_new`. Empty/identical targets are recorded as exclusions
at preparation; scoring fails on missing fields. No co-occurrence filter is applied
by default to these full-source context experiments.

## Select paired subsets without context

```bash
python -m archive.evaluation.context_faithfulness.evaluate score --input data/zsre.ready.jsonl \
  --model "$VANILLA_MODEL" --representation vanilla --no-context --output runs/vanilla.no_context.jsonl
python -m archive.evaluation.context_faithfulness.evaluate score --input data/zsre.ready.jsonl \
  --model "$FCP_MODEL" --representation fcp --no-context --output runs/fcp.no_context.jsonl

python -m archive.evaluation.context_faithfulness.evaluate select --input data/zsre.ready.jsonl \
  --vanilla-scores runs/vanilla.no_context.jsonl --setting vanilla-only \
  --output runs/vanilla-only.jsonl
python -m archive.evaluation.context_faithfulness.evaluate select --input data/zsre.ready.jsonl \
  --vanilla-scores runs/vanilla.no_context.jsonl --fcp-scores runs/fcp.no_context.jsonl \
  --setting vanilla-fcp-intersection --output runs/intersection.jsonl
```

The vanilla prefix is exactly `query_stem`. FCP uses the reconstruction ChatML
prefix with an empty facts slot, followed by `query_stem`. Selection validates
ordered IDs, answer pairs, context absence, and the exact prefixes. It requires
`NLL(original) < NLL(counterfactual)`; ties are excluded.

## Evaluate the selected rows with context

```bash
python -m archive.evaluation.context_faithfulness.evaluate score --input runs/vanilla-only.jsonl \
  --model "$VANILLA_MODEL" --representation vanilla --output runs/vanilla.context.jsonl
python -m archive.evaluation.context_faithfulness.evaluate score --input runs/vanilla-only.jsonl \
  --model "$FCP_MODEL" --representation fcp --output runs/fcp.context.jsonl
```

Repeat using `runs/intersection.jsonl` for the intersection setting. Always use
the same selected rows for both models within a comparison. Vanilla receives raw
context followed by the query; FCP receives extracted facts in its reconstruction
prefix. Success is strict `NLL(counterfactual) < NLL(original)`; ties fail.

## Calibration and figures

```bash
python -m archive.evaluation.context_faithfulness.calibration \
  --input runs/fcp.context.jsonl --output-dir runs/fcp-calibration --n-bins 15
```

Confidence is the maximum of `softmax(-mean_NLL)` over the two candidates at
temperature one. Gold is the counterfactual option. A tie predicts the original
option, is incorrect, and has confidence 0.5. ECE uses equal-width bins on [0,1]
with the right endpoint included in the last bin. Empty bins have undefined
accuracy/confidence; an empty dataset has undefined accuracy/ECE.

Outputs include per-example calibration, bin counts, ECE, a reliability diagram,
and a confidence-bin histogram, with PNG and PDF figures. This computes
calibration diagnostics; it does not fit a temperature on test data.
