# Archive

- [Triple quality evaluation](triple_quality_eval/) includes the human annotations and LLM judge tools.
- [Tests](tests/) cover training, inference, evaluation and experiments.
- [Release audit](audit_release.py) and [third-party notices](THIRD_PARTY.md) document the release.
- [Earlier evaluation code and validation records](https://github.com/meihant/FCP/tree/2df4fc2047bc11d560de7fe69056a73e2d7f6dd8/archive) remain available in Git history.

Run from the repository root in the project environment.

```bash
python -m unittest discover -s archive/tests -v
python -m unittest discover -s archive/tests/eval -v
python -m unittest discover -s archive/tests/experiments -v
```
