# Fact-Conditional Pretraining (FCP)

**Fact-Conditional Pretraining (FCP)** aims to improve the LLM's factuality when reliable evidence is provided from the knowledge source. 

FCP trains LLMs from scratch to autoregressively reconstruct the original text conditioned on factual triples extracted from it, with the training loss computed exclusively over the original text. 

For example, FCP conditions the model on two factual triples, \textit{(Eiffel Tower, located\_in, Paris)} and \textit{(Eiffel Tower, completion\_year, 1889)}, and trains it to reconstruct the original sentence \textit{``The Eiffel Tower, located in Paris, was completed in 1889.''}

<img width="1524" height="768" alt="FCP_with_Knowledge_Source 001" src="https://github.com/user-attachments/assets/f2270c16-35d9-4101-b90c-479c0160ba2c" />

For time-sensitive questions, FCP reads evidence from the latest knowledge source, which enables factual knowledge updates without costly retraining. The answer depends on what the retrieved pages report. 



## Released models and pretraining corpus

| Resource | Hugging Face |
|---|---|
| FCP-135M | [Model](https://huggingface.co/anonymous-review-0/FCP-135M) |
| FCP-360M | [Model](https://huggingface.co/anonymous-review-0/FCP-360M) |
| FCP-1.7B | [Model](https://huggingface.co/anonymous-review-0/FCP-1.7B) |
| Pretraining corpus | [Dataset](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B) · [Build](triples_extraction_pipeline/) |

## Inference Preparation


#### Build the Apptainer image
```bash
export FCP_WORK_DIR=/path/to/work
bash install_container.sh
```

#### Install additional dependencies

Run once inside the container to reuse the preinstalled PyTorch and vLLM packages. Omit `--nv` for installation on a CPU node.

```bash
export SIF="$FCP_WORK_DIR/images/vllm-0.11.2.sif"

export APPTAINERENV_FCP_WORK_DIR="$FCP_WORK_DIR"
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn
unset APPTAINERENV_PYTHONPATH

apptainer shell --nv --cleanenv \
    --bind "$FCP_WORK_DIR:$FCP_WORK_DIR" \
    --bind "$PWD:$PWD" \
    --pwd "$PWD" \
    "$SIF"
```

```bash
python3 -m venv --system-site-packages "$FCP_WORK_DIR/envs/inference-v3"
source "$FCP_WORK_DIR/envs/inference-v3/bin/activate"

python3 -m pip install -r requirement_inference.txt
```


#### Download third-party LLMs
```bash
bash download_models.sh
```


## Inference

#### Load the environment

From the repository root, launch the Apptainer container with GPU support.

```bash
export FCP_WORK_DIR=/path/to/work
export SIF="$FCP_WORK_DIR/images/vllm-0.11.2.sif"

export APPTAINERENV_FCP_WORK_DIR="$FCP_WORK_DIR"
export APPTAINERENV_PYTHONNOUSERSITE=1
export APPTAINERENV_VLLM_WORKER_MULTIPROC_METHOD=spawn

apptainer shell --nv --cleanenv \
    --bind "$FCP_WORK_DIR:$FCP_WORK_DIR" \
    --bind "$PWD:$PWD" \
    --pwd "$PWD" \
    "$SIF"
```

Inside the container, activate the virtual environment and specify the model paths.

```bash
source "$FCP_WORK_DIR/envs/inference-v3/bin/activate"

export FCP_CHECKPOINT="$FCP_WORK_DIR/models/FCP-360M"
export FCP_EXTRACTOR="$FCP_WORK_DIR/models/Qwen3-8B"
export FCP_RERANKER="$FCP_WORK_DIR/models/Qwen3-Reranker-4B"
```

#### Inference with External Knowledge

FCP retrieves passages from Wikipedia, reranks them with Qwen3-Reranker-4B, and extracts factual triples from the top-k passages to generate an answer.


```bash
export FCP_CHECKPOINT=/path/to/FCP-360M
export FCP_EXTRACTOR=/path/to/Qwen3-8B
export FCP_RERANKER=/path/to/Qwen3-Reranker-4B
```

**Using live Wikipedia (default):**

```python
python3 inference.py "Who is the current prime minister of Canada?" \
    --wiki live \
    --retrieve-k 20 \
    --top-k 10 \
    --show-evidence
```

**Using a local Wikipedia index:**

```bash
python inference.py "Who is the current prime minister of Canada?" \
    --wiki /path/to/wikipedia/index \
    --retrieve-k 100 \
    --top-k 10 \
    --show-evidence
```

Omit the question to type it interactively. Add `--show-evidence` to read the selected passages. Live search sends the search terms to English Wikipedia and requires network access. For offline retrieval, pass `--wiki /path/to/lucene-index` with [the evaluation retrieval setup](eval/README.md).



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
