# Evaluation

Use [fcp_demo.ipynb](fcp_demo.ipynb) to enter evidence and a completion prefix,
extract query-guided triples, and generate an FCP answer on one CUDA GPU. Install
`requirements.txt` and vLLM in the activated conda environment; set `FCP_WORK_DIR`
to a work filesystem before running. The notebook stores downloads and outputs there.

The ten-dataset interface uses a pinned golden-evidence Hugging Face release:

```bash
python eval/factoid_qa_eval/preprocessing.py --help
python eval/factoid_qa_eval/generation.py --dataset nq --method fcp --architecture smollm360m --checkpoint /work/model --extractor /work/Qwen3-8B --chunk-tokenizer /work/tokenizer.json --out /work/nq-fcp
python eval/factoid_qa_eval/evaluation.py /work/nq-fcp/predictions.jsonl
```

Full generation requires the same entrypoint's GPU smoke and resume check.
CPU regression checks: `python -B -m unittest discover -s eval/tests -v`.
