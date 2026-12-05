# Evaluation

Text/triple inference and Conda setup: [project README](../README.md#inference).

```bash
python -m eval.benchmark --config assets.json --out "$FCP_WORK_DIR/results"
python -m eval.benchmark --config assets.json --out "$FCP_WORK_DIR/results" --collect
```

`assets.json`: `models[architecture][method]`, `extractor`, `ner_model`, `vendor_src`, `annotator_model`.
Dataset preparation: `factoid_qa_eval/prepare_dataset.py`. Shared generation: `generation.py`. Scoring: `evaluation.py`.
