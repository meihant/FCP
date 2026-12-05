# Archive

- `evaluation/`: historical experiments.
- `tests/`: regression and smoke checks.
- `audit_release.py`: release audit.
- [Third-party notices](THIRD_PARTY.md).

```bash
python -m unittest discover -s archive/tests -v
python -m unittest discover -s archive/tests/eval -v
```
