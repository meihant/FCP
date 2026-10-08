# Evaluation with the released FCP resources

The final pretraining checkpoints are public:

| Model | Hugging Face repository |
|---|---|
| 135M | [anonymous-review-0/FCP-135M](https://huggingface.co/anonymous-review-0/FCP-135M) |
| 360M | [anonymous-review-0/FCP-360M](https://huggingface.co/anonymous-review-0/FCP-360M) |
| 1.7B | [anonymous-review-0/FCP-1.7B](https://huggingface.co/anonymous-review-0/FCP-1.7B) |

Choose a model before running the commands in any evaluation README:

```bash
export FCP_MODEL=anonymous-review-0/FCP-135M
export PRETRAIN_DATASET=anonymous-review-0/FCP-pretrained-20B
export PRETRAIN_REVISION=15391edfe8e46ee60a6047b2f68d61383e618193
```

Change `FCP-135M` to `FCP-360M` or `FCP-1.7B` for the other scales. The evaluation
entry points automatically pin these model IDs to the validated revisions in
[fcp_resources.py](../fcp_resources.py). `--revision` explicitly overrides a model
pin. Local fine-tuned checkpoints and other model IDs remain supported.

The [pretraining corpus](https://huggingface.co/datasets/anonymous-review-0/FCP-pretrained-20B)
has 49,946,998 records in 98 shards. Its `text` field is used for document
co-occurrence counts; `facts` contains the extracted training triples. It is
training data, not a replacement for downstream benchmark test sets. Scanning
only a sample does not reproduce the `>50` filtering protocol.

Matched vanilla checkpoints have not been published in this anonymous release.
Supply the corresponding local checkpoint or an explicitly selected Hub ID as
`VANILLA_MODEL` for comparisons and context-faithfulness selection. An FCP
checkpoint with a vanilla prompt is not a vanilla-pretrained control.

## Integration smoke checks

Each experiment has its own environment instructions. For a single environment
that exercises the shared evaluation paths, use Python 3.11 from the repository
root:

```bash
python3.11 -m venv .venv-eval-smoke
source .venv-eval-smoke/bin/activate
python -m pip install --upgrade pip
python -m pip install -r evaluation/requirements-smoke.txt
python -m pip install -e .
python -m unittest discover -s tests -v
python -m evaluation.smoke --output runs/released-model-smoke.json
```

The integration check downloads the three checkpoints, streams three corpus
records, compares answer NLL against masked model loss, and checks candidate
ranking, context scores/calibration, QA prompts, linguistic likelihoods, and
direct-triple generation. Use `--models anonymous-review-0/FCP-135M` for one scale.
A CUDA GPU is recommended; checkpoints are loaded sequentially. These are
integration checks with synthetic prompts, not reported paper results. They do
not run full benchmark fine-tuning, full-corpus counting, Qwen extraction, or
FActScore judging.

The completed validation record is available in
[released_resources_validation.json](../tests/released_resources_validation.json).

## Experiments

- [Parametric knowledge probing](parametric_knowledge_probing/README.md)
- [FActScore](parametric_knowledge_probing/factscore/README.md)
- [Linguistic competence](linguistic_competence/README.md)
- [Factoid QA](factoid_qa/README.md)
- [Context faithfulness](context_faithfulness/README.md)
- [Multi-hop reasoning](multi_hop_reasoning/README.md)

- [2B ablation training: KLLM and random-prefix controls](ablation_study/README.md)
