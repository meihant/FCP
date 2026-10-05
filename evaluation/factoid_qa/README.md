# Factoid QA: NQ, SQuAD, TriviaQA

## Environment

From the repository root:

```bash
python3.11 -m venv .venv-qa
source .venv-qa/bin/activate
python -m pip install --upgrade pip
python -m pip install -r evaluation/factoid_qa/requirements.txt
python -m pip install -e .
```

This reader environment uses PyTorch 2.9.1, Transformers 5.6.0, and Datasets
4.0.0. The provided reader training/evaluation implementation expects a CUDA GPU
and uses BF16. KILT/NQ source preparation and optional DPR retrieval additionally
need Pyserini, FAISS, and a compatible Java installation:

```bash
python -m pip install -r evaluation/factoid_qa/requirements-retrieval.txt
java -version
python -c "import pyserini, faiss; print('retrieval imports OK')"
```

Use a separate retrieval environment if its FAISS/Java constraints differ from
your GPU environment. The KILT Wikipedia index is an external download; supply
its local path explicitly with `--kilt-index`. The index snapshot affects the
resolved evidence and must match the experiment.

## Prepare, train, and score

```bash
python -m evaluation.factoid_qa.build_oracle_qa_data --dataset squad_open \
  --split train --output data/squad_train.jsonl
python -m evaluation.factoid_qa.build_oracle_qa_data --dataset squad_open \
  --split validation --output data/squad_validation.jsonl
```

Use `nq` or `triviaqa` for the other datasets. NQ resolves KILT provenance;
SQuAD uses its original context; the retained TriviaQA builder chooses an
answer-bearing Wikipedia evidence page and a passage window. These are explicit
**oracle-context** protocols, not closed-book QA or a claim of retrieval success.
Keep the exact evidence snapshot, frozen IDs, and preprocessing configuration
when reproducing a particular table.

```bash
python -m evaluation.factoid_qa.train_oracle_qa \
  --model "$FCP_MODEL" --train-data data/squad_train.jsonl \
  --output runs/squad-fcp --prefix-mode fcp_context --epochs 1 --seed 42
python -m evaluation.factoid_qa.evaluate_oracle_qa \
  --model runs/squad-fcp --data data/squad_validation.jsonl \
  --prefix-mode fcp_context --output runs/squad-fcp/predictions.jsonl
```

For vanilla, use `--prefix-mode none`. `fcp_context` inserts the supplied evidence
into the facts slot; supply extracted triples as `context` when evaluating the
triple representation. `fcp` instead appends the ordinary QA prompt after an empty
facts slot. These input representations are distinct experimental conditions.
The retained evaluator saves per-example predictions, exact match, token F1, and
truncation statistics. It does not use the context-faithfulness selection filter.

For oracle-plus-DPR zero-shot inputs, use `build_oracle_dpr10` and
`evaluate_oracle_zeroshot`; inspect `--help` for explicit index/output paths.
`baseline_raw`, `fcp_raw`, and `fcp_triples` specify the evidence representation.
Do not mix oracle-only and oracle-plus-DPR results in one table column.
