# Archive

- `evaluation/`: historical experiments.
- `triple_quality_eval/`: human and LLM judge evaluation.
- `tests/`: regression and smoke checks.
- `audit_release.py`: release audit.
- [Third-party notices](THIRD_PARTY.md).

```bash
python -m unittest discover -s archive/tests -v
python -m unittest discover -s archive/tests/eval -v
```
