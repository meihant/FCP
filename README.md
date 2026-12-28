# Fact-Conditional Pretraining (FCP)

**Fact-Conditional Pretraining (FCP)** aims to improve the LLM's factuality when reliable evidence is provided from the knowledge source. 

FCP trains LLMs from scratch to autoregressively reconstruct the original text conditioned on factual triples extracted from it, with the training loss computed exclusively over the original text. For example, FCP conditions the model on two factual triples, \textit{(Eiffel Tower, located\_in, Paris)} and \textit{(Eiffel Tower, completion\_year, 1889)}, and trains it to reconstruct the original sentence \textit{``The Eiffel Tower, located in Paris, was completed in 1889.''}

During inference, FCP reads evidence from the knowledge base, which enables instant knowledge verification, updating, and correction. Here is a pipeline for using FCP with Wikipedia.

<p align="center">
  <a href="assets/FCP-overview.pdf">
    <img src="assets/FCP-overview.png" alt="FCP Overview">
  </a>
</p>
<img width="100%"  alt="FCP_with_Knowledge_Source 001" src="https://github.com/user-attachments/assets/64d427d1-11c6-480c-bf46-b12d12e11d5f" />




## Released models and pretraining corpus

| Resource | Hugging Face |
|---|---|
| FCP-135M | [Model](https://huggingface.co/anonymous-review-0/FCP-135M) |
| FCP-360M | [Model](https://huggingface.co/anonymous-review-0/FCP-360M) |
| FCP-1.7B | [Model](https://huggingface.co/anonymous-review-0/FCP-1.7B) |
| Pretraining corpus | [Dataset](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B) · [Build](triples_extraction_pipeline/) |

## Preparation


#### Build the Apptainer image
```bash
export FCP_WORK_DIR=/path/to/work
bash install_container.sh
```

#### Download third-party LLMs
```bash
bash download_models.sh
```


## Inference

We retrieve passages from Wikipedia, rerank them with Qwen3-Reranker-4B, and extract factual triples from the top-k passages to generate an answer.

**Using live Wikipedia (default):**

```bash
bash run.sh inference.py \
    "Who is the current prime minister of Canada?" \
    --checkpoint "$FCP_WORK_DIR/models/FCP-1.7B"
    --wiki live \
    --retrieve-k 20 \
    --top-k 10 \
    --show-evidence
```

**Using a local Wikipedia index:**

```bash
bash run.sh inference.py "Who is the current prime minister of Canada?" \
    --wiki /path/to/wikipedia/index \
    --checkpoint "$FCP_WORK_DIR/models/FCP-1.7B"
    --retrieve-k 100 \
    --top-k 10 \
    --show-evidence
```

Omit the question to type it interactively. Add `--show-evidence` to read the selected passages. Live search sends the search terms to English Wikipedia and requires network access. For offline retrieval, pass `--wiki /path/to/lucene-index` with [the evaluation retrieval setup](eval/README.md).



## Train

FCP pretrains SmolLM2-360M from scratch on 20B source tokens. Run these commands
from the repository root with the same `FCP_WORK_DIR` used in [Preparation](#preparation).

**Install training dependencies**

```bash
bash install_train.sh
```

This reuses the vLLM image and `inference-v4`, installs [the training packages](requirement_train.txt)
and checks the local FCP trainer. Skip `download_models.sh` for pretraining.

**Prepare the FCP corpus**

```bash
DATA="$FCP_WORK_DIR/data"
bash run.sh train/preprocessing.py --output-dir "$DATA" --shards 0 --limit 64
bash run.sh train/preprocessing.py --output-dir "$DATA" --workers 4
```

The first command prepares a small batch for the checkpoint test. The second
downloads and restores the full corpus, then packs documents into 8,192-token
sequences. Only the reconstructed text and document endings contribute to the loss.

**Pretrain on four GPUs**

```bash
TRAIN=(bash run.sh -m torch.distributed.run --standalone --nproc-per-node=4
       train/train.py --data-dir "$DATA" --checkpoint-root "$FCP_WORK_DIR/checkpoints")
"${TRAIN[@]}" --smoke --stop-step 1
"${TRAIN[@]}" --smoke
"${TRAIN[@]}"
```

The first two runs save and resume a test checkpoint. The last run starts
pretraining or resumes it from `$FCP_WORK_DIR/checkpoints/fcp/recovery`.

[Training](train/) · [Baselines](baseline/)

[Golden-evidence FActScore](experiments/factscore/) · [Noisy-evidence evaluation](experiments/noisy_evidence/)
