# FCP

**Fact-Conditional Pretraining** trains language models to reconstruct text from factual triples, reducing factual memorization and improving evidence-grounded generation.

## Released models and pretraining corpus

| Resource | Hugging Face |
|---|---|
| FCP-135M | [Model](https://huggingface.co/anonymous-review-0/FCP-135M) |
| FCP-360M | [Model](https://huggingface.co/anonymous-review-0/FCP-360M) |
| FCP-1.7B | [Model](https://huggingface.co/anonymous-review-0/FCP-1.7B) |
| Pretraining corpus | [Dataset](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B) · [Build](triples_extraction_pipeline/) |

## Inference

```bash
export FCP_WORK_DIR=/path/to/work
conda create -p "$FCP_WORK_DIR/envs/inference" python=3.12 -y
conda activate "$FCP_WORK_DIR/envs/inference"
python -m pip install -r eval/requirements.txt
python -m pip install -e . --no-deps
```

For [FActScore setup and evaluation](experiments/factscore/README.md), use the same Python environment for generation and scoring.

### Text evidence (two GPUs)

```bash
python inference.py --evidence-text "Marie Curie was born in Warsaw." \
  --completion "Marie Curie was born in"
```

### Triple evidence (one GPU)

```bash
python inference.py --evidence-triples "[Start]Marie Curie[Mid-SR]place_of_birth[Mid-RO]Warsaw[End]" \
  --completion "Marie Curie was born in"
```

Default: FCP-360M. Change with `--model`. Interactive: [playground.ipynb](playground.ipynb).

### Baseline evaluation

```bash
python -m baseline.vanilla.generation --dataset nq --architecture smollm360m \
  --checkpoint "$FCP_WORK_DIR/models/vanilla" --out "$FCP_WORK_DIR/results/vanilla-nq"
```

Use `baseline.kllm.generation` or `baseline.colmlm.generation` for the other methods;
`--help` lists representation and Co-LMLM dependency options.

## Train

```bash
conda create -p "$FCP_WORK_DIR/envs/train" python=3.12 -y
conda activate "$FCP_WORK_DIR/envs/train"
pip install -r train/requirements.txt
mkdir -p "$FCP_WORK_DIR/dependencies"
git clone https://github.com/lil-lab/Co-LMLM.git "$FCP_WORK_DIR/dependencies/Co-LMLM"
git -C "$FCP_WORK_DIR/dependencies/Co-LMLM" checkout 5c69b338c8259bd35db6f58397406aa74e0beba1
export FCP_COLMLM_SRC="$FCP_WORK_DIR/dependencies/Co-LMLM/src"
python train/preprocessing.py --output-dir "$FCP_WORK_DIR/data"
torchrun --standalone --nproc_per_node=4 train/train.py --data-dir "$FCP_WORK_DIR/data" --checkpoint-root "$FCP_WORK_DIR/checkpoints" --smoke --stop-step 1
torchrun --standalone --nproc_per_node=4 train/train.py --data-dir "$FCP_WORK_DIR/data" --checkpoint-root "$FCP_WORK_DIR/checkpoints" --smoke
torchrun --standalone --nproc_per_node=4 train/train.py --data-dir "$FCP_WORK_DIR/data" --checkpoint-root "$FCP_WORK_DIR/checkpoints"
```

[Training](train/) · [Baselines](baseline/)

[Golden-evidence FActScore](experiments/factscore/) · [Noisy-evidence evaluation](experiments/noisy_evidence/)
