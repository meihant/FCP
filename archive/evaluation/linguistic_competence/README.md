# Linguistic competence

## Environment

From the repository root, create a dedicated Python 3.11 environment:

```bash
python3.11 -m venv .venv-linguistic_competence
source .venv-linguistic_competence/bin/activate
python -m pip install --upgrade pip
python -m pip install -r archive/evaluation/linguistic_competence/requirements.txt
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

Use `FCP-360M` or `FCP-1.7B` for another scale. The tokenizer and model load the
same pinned release revision automatically; `--revision` overrides it. See
[released resources](../README.md). Supervised tasks fine-tune the selected
pretraining checkpoint; BLiMP directly evaluates it.


Prepare MRPC, PAWS, CoLA, and all BLiMP configurations:

```bash
python -m archive.evaluation.linguistic_competence.lingprobe.obtain_eval_data \
  --tasks linguistic_competence --data_dir data/linguistic --allow_download --blimp_configs all
```

For MRPC/PAWS/CoLA, repeat supervised fine-tuning with seeds 42, 43, 44, 45, and 46:

```bash
python -m archive.evaluation.linguistic_competence.lingprobe.generate_predictions \
  --model_path "$FCP_MODEL" --model_name fcp --tasks mrpc,paws,cola \
  --data_dir data/linguistic --output_dir runs/linguistic/seed42 \
  --seed 42 --num_train_epochs 3 --learning_rate 2e-5 --max_length 256 \
  --per_device_train_batch_size 16 --per_device_eval_batch_size 32 --bf16 \
  --use_facts_text_template
```

For vanilla, omit `--use_facts_text_template`. Keep splits and hyperparameters
fixed. Report MRPC F1, PAWS F1, and CoLA Matthews correlation. MRPC/CoLA evaluate
on validation; PAWS evaluates on test. Aggregate repetitions with mean and sample
standard deviation (`ddof=1`). The CLI also writes additional diagnostic metrics.

BLiMP is one zero-shot pairwise likelihood run, without fine-tuning:

```bash
python -m archive.evaluation.linguistic_competence.lingprobe.generate_predictions \
  --model_path "$FCP_MODEL" --model_name fcp --tasks blimp \
  --data_dir data/linguistic --output_dir runs/linguistic/blimp \
  --blimp_eval_configs all --lm_batch_size 8 --bf16
```

BLiMP compares the raw good/bad sentences by mean token log probability, with
strict good-over-bad wins; ties fail. The supervised facts-template flag does
not alter this BLiMP implementation.

Use the unmodified pairwise sentence-likelihood implementation for BLiMP. The
answer-length normalization rule for parametric/context probing is a different
protocol and should not be substituted here.
