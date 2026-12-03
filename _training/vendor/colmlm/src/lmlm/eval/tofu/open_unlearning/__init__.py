"""Vendored subset of the open-unlearning TOFU eval runtime.

Source: github.com/locuslab/open-unlearning (MIT License), via the Co-LMLM fork
github.com/Linxi-ZHAO/LMLM_unlearning. Only the TOFU metric/data/evaluator layer
is vendored (verbatim metric math), with the Hydra entrypoint dropped and the
model/retrieval/index/generation work delegated to our ``lmlm`` package. See
../README.md and ../metric_config.py.
"""
