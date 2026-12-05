# Separate FActScore evaluation

## Environment

Run this evaluation in a dedicated Python 3.11 environment:

```bash
python3.11 -m venv .venv-factscore
source .venv-factscore/bin/activate
python -m pip install --upgrade pip
python -m pip install -r archive/evaluation/parametric_knowledge_probing/factscore/requirements.txt
python -m pip install -e archive/evaluation/parametric_knowledge_probing/factscore/vendor
python -m pip install -e .
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

The vendored snapshot preserves the experiment's OpenFActScore implementation,
including its original MIT license. Install the matching Wikipedia database,
retrieval/NPM resources, and atomic-fact demonstrations before scoring; the
upstream downloader is available with `python -m factscore.download_data --help`.
Paths are explicit, and evaluation caches should be separate for each model/run.
GPU memory must accommodate the generation/verifier models used by this pipeline.

## Generate biographies

```bash
export FCP_MODEL=anonymous-review-0/FCP-135M
```

Replace `FCP-135M` with `FCP-360M` or `FCP-1.7B` for another scale. The generator
pins both tokenizer and model to the [released revision](../../README.md);
`--revision` overrides it. This checkpoint is the biography generator; the
FActScore judge and retrieval resources below are separate dependencies.

```bash
python -m archive.evaluation.parametric_knowledge_probing.factscore.generate \
  --model-path "$FCP_MODEL" --topics data/factscore/topics.txt \
  --output runs/factscore/fcp.jsonl --use-facts-template \
  --prompt-mode closed-book-prefix --max-new-tokens 128
```

For vanilla, omit `--use-facts-template`. Pin the topic list and decoding options
for comparisons; the command above is an invocation example, not a frozen table
configuration. Topic/entity exposure filtering is separate from relation-candidate
rank evaluation. The retained generator exposes sampling/greedy/beam options and
records generated biographies for the scorer.

## Score factual precision

```bash
python -m archive.evaluation.parametric_knowledge_probing.factscore.score \
  --input runs/factscore/fcp.jsonl \
  --afg-model models/OLMo-2-1124-7B-SFT --afv-model models/gemma-3-4b-it \
  --data-dir data/factscore --model-dir models/factscore \
  --cache-dir runs/factscore/cache-fcp --gamma 10
```

This uses the original atomic-fact generator/verifier split, NPM, generic
abstention detection, and gamma 10. The database snapshot, entity list, model
revisions, and exact decoding configuration must accompany any reported score.
FActScore is not a substitute for same-relation answer-NLL rank accuracy.
