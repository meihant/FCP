# Training

Environment and FCP commands: [project README](../README.md#train).

| Method | Prepare | Train |
|---|---|---|
| FCP | `train/preprocessing.py` | `train/train.py` |
| Vanilla | `baseline/vanilla/prepare_corpus.py` | `baseline/vanilla/train_model.py` |
| Co-LMLM | `baseline/colmlm/prepare_corpus.py` | `baseline/colmlm/train_model.py` |
| KLLM | `baseline/kllm/prepare_corpus.py` | `baseline/kllm/train_model.py` |

Use separate data/checkpoint directories per method. Run each entrypoint with `--help`.
