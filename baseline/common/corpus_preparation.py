"""Baseline-only adapters and annotation downloads, reusing the complete FCP corpus workflow."""
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from train import preprocessing

METHODS = ('vanilla', 'colmlm', 'kllm')


COLMLM_REPOSITORY = 'https://github.com/lil-lab/Co-LMLM.git'
COLMLM_REVISION = '5c69b338c8259bd35db6f58397406aa74e0beba1'

def verify_colmlm_without_git(source):
    """Check the revision and tracked source files in a container without Git.

    Input: the pinned checkout's src directory. Raise on a mismatch.
    """
    from dulwich.object_store import iter_tree_contents
    from dulwich.objects import Blob
    from dulwich.repo import Repo

    with Repo(str(source.parent)) as repo:
        head = repo.head()
        if head.decode() != COLMLM_REVISION:
            raise ValueError('Use the pinned Co-LMLM revision: ' + COLMLM_REVISION)
        _, tree = repo[repo[head].tree][b'src']
        for entry in iter_tree_contents(repo.object_store, tree):
            path = source / os.fsdecode(entry.path)
            if (path.is_symlink() or not path.is_file()
                    or bool(path.stat().st_mode & 0o100) != bool(entry.mode & 0o100)
                    or Blob.from_string(path.read_bytes()).id != entry.sha):
                raise ValueError(f'Modified Co-LMLM source: {path}')


def resolve_colmlm_source(source=None, verify=True):
    """Resolve the immutable upstream dependency without copying it into FCP.

    Inputs: optional source directory; verify controls Git identity checks.
    Outputs: absolute upstream src path; raises on missing or modified code.
    """
    work = Path(os.environ.get('FCP_WORK_DIR', Path.cwd() / 'fcp-work'))
    source = Path(source or os.environ.get('FCP_COLMLM_SRC', work / 'dependencies/Co-LMLM/src')).resolve()
    if verify:
        if shutil.which('git') is None:
            verify_colmlm_without_git(source)
        else:
            root = source.parent
            revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
            if revision != COLMLM_REVISION:
                raise ValueError('Use the pinned Co-LMLM revision: ' + COLMLM_REVISION)
            subprocess.run(['git', '-C', str(root), 'diff', '--exit-code', COLMLM_REVISION, '--', 'src'], check=True, stdout=subprocess.DEVNULL)
        if not (source / 'lmlm/colmlm/trainer.py').is_file():
            raise FileNotFoundError(source)
    return source


def load_training_source():
    """Put the verified external trainer on the path for baseline workers only."""
    source = resolve_colmlm_source()
    if str(source) not in sys.path:
        sys.path.insert(1, str(source))
    return source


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
    if method == 'colmlm':
        load_training_source()
    preprocessing.preprocess_training_corpus(method)
