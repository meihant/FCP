"""Baseline-only adapters and annotation downloads, reusing the complete FCP corpus workflow."""
import importlib
import json
import os
from pathlib import Path
from train import preprocessing

METHODS = ('vanilla', 'colmlm', 'kllm')


def get_baseline_special_tokens(method):
    """List one baseline's own structural tokens. Inputs: method name. Outputs: independent marker list."""
    if method == 'vanilla':
        return ['<end>']
    if method == 'colmlm':
        return ['<end>', '<FACT>', '</FACT>', '<FACT-q>']
    if method == 'kllm':
        from baseline.kllm.prepare_corpus import KLLM_SPECIAL_TOKENS
        return ['<end>'] + list(KLLM_SPECIAL_TOKENS)
    raise ValueError(f'Unsupported baseline: {method}')


def configure_baseline_environment(method):
    """Bind a baseline's extension points before workers or ranks import the pipeline.

    Inputs: supported baseline name.
    Outputs: no return value; set serializable adapter/token/code settings inherited by spawned workers.
    """
    if method not in METHODS:
        raise ValueError(f'Unsupported baseline: {method}')
    os.environ['FCP_CORPUS_ADAPTER'] = f'baseline.{method}.prepare_corpus'
    os.environ['FCP_STRUCTURAL_TOKENS'] = json.dumps(get_baseline_special_tokens(method))
    root = Path(__file__).resolve().parents[2]
    files = [path for directory in [root / 'baseline/common', *(root / 'baseline' / name for name in METHODS)]
             for path in directory.glob('*.py')]
    os.environ['FCP_EXTRA_CODE_PATHS'] = json.dumps(sorted(str(path.relative_to(root)) for path in files))


def download_annotation_shard(index, method):
    """Download baseline annotations with archive hash checks.

    Inputs: FCP source shard index and baseline name.
    Outputs: no return value; materialize only matching Co-LMLM or KLLM source files.
    """
    if method == 'vanilla':
        return
    family, parts, total = {'colmlm': ('Co-LMLM', 8, 784), 'kllm': ('KLLM', 4, 392)}[method]
    preprocessing.download_archive_file(f'datasets/{family}-20B/manifest.json')
    manifest = preprocessing.read_json(preprocessing.ROOT / f'archive/datasets/{family}-20B/manifest.json')
    wanted = {f'data/train-{index * parts + i:05d}-of-{total:05d}.jsonl.gz' for i in range(parts)}
    entries = [entry for entry in manifest['files'] if entry['path'] in wanted]
    assert len(entries) == parts
    for entry in entries:
        preprocessing.download_archive_file(f'datasets/{family}-20B/' + entry['path'], entry['sha256'])


def preprocess_baseline_corpus(method):
    """Prepare one baseline through FCP's restoration and packing functions.

    Inputs: baseline name; CLI supplies corpus paths and worker settings.
    Outputs: no return value; create validated method-specific packed shards.
    """
    configure_baseline_environment(method)
    preprocessing.preprocess_training_corpus(method)
