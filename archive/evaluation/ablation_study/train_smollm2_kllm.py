#!/usr/bin/env python3
"""Train the matched KLLM arm with standard next-token prediction."""

import train_smollm2_baseline as baseline
from kllm_anonymization import KLLM_SPECIAL_TOKENS


# Preserve all tokens used by the existing baseline/ours arms and add the
# entity-type plus 100 identity tokens required by the anonymized corpus.
baseline.SPECIAL_TOKENS = list(dict.fromkeys(baseline.SPECIAL_TOKENS + list(KLLM_SPECIAL_TOKENS)))


if __name__ == "__main__":
    baseline.main()
