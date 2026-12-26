"""Read pinned QA releases from Hugging Face and validate their public records."""
import os
import re
from pathlib import Path

from eval.share import EVALUATION_ROOT, hash_file, hash_json, read_json

TASKS = (
    'nq', 'triviaqa', 'squad', 'sealqa', 'hotpotqa', '2wikimultihopqa',
    'counterfact', 'zsre', 'nq_swap', 'faithfulnessqa',
)
TEXT_FIELDS = ('id', 'evidence', 'question', 'completion', 'answer')
FIELDS = TEXT_FIELDS + ('alias', 'required_alias_groups')
SCHEMA = 'factoid_qa_eval_v1'


def _valid_aliases(values):
    """Return whether a candidate alias list contains only nonblank strings."""
    return isinstance(values, list) and all(isinstance(s, str) and s.strip() for s in values)


def validate_benchmark_records(rows):
    """Return the original ordered QA rows after checking fields, IDs and answer groups."""
    if not rows or len(rows) != len({r['id'] for r in rows}):
        raise ValueError('Empty dataset or duplicate IDs')
    for row in rows:
        if set(row) != set(FIELDS):
            raise ValueError('Expected the seven public fields')
        for key in TEXT_FIELDS:
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Invalid {key} for {row.get('id')}")
        if not _valid_aliases(row['alias']):
            raise ValueError('Invalid aliases')
        groups = row['required_alias_groups']
        if not isinstance(groups, list) or not groups or not all(g and _valid_aliases(g) for g in groups):
            raise ValueError('Invalid AND-of-OR answer groups')
    return rows


def add_hub_arguments(parser, optional=False):
    """Register QA source options on the parser, leaving optional receipt fields unset."""
    defaults = {} if optional else read_json(EVALUATION_ROOT / 'factoid_qa_eval/defaults.json')
    parser.add_argument('--repo-id', default=defaults.get('repo_id'))
    parser.add_argument('--repo-type', choices=['model', 'dataset'], default=defaults.get('repo_type'))
    parser.add_argument('--revision', default=defaults.get('revision'))
    parser.add_argument('--prefix', default=defaults.get('prefix'))
    parser.add_argument('--cache-dir', type=Path, default=os.environ.get('FCP_EVAL_CACHE'))
    parser.add_argument('--local-files-only', action='store_true')


def download_benchmark_bundle(task, repo_id, repo_type, revision, prefix, cache_dir=None, local_files_only=False):
    """Load a pinned QA split from the Hub or local cache and return its rows and receipt."""
    from huggingface_hub import HfApi, hf_hub_download

    if task not in TASKS:
        raise ValueError(task)
    if local_files_only:
        if not re.fullmatch('[0-9a-f]{40}', revision):
            raise ValueError('Offline use requires an immutable Hub commit')
        commit = revision
    else:
        commit = HfApi().repo_info(repo_id, repo_type=repo_type, revision=revision).sha

    def download(name):
        """Resolve one release-relative filename to a local path at the pinned commit."""
        filename = '/'.join(part for part in (prefix.strip('/'), name) if part)
        return Path(hf_hub_download(
            repo_id, filename, repo_type=repo_type, revision=commit,
            cache_dir=cache_dir, local_files_only=local_files_only,
        ))

    source = dict(dataset=task, repo_id=repo_id, repo_type=repo_type, revision=commit)
    if repo_type == 'dataset' and not prefix.strip('/'):
        import pyarrow.parquet as pq

        data = download(task + '.parquet')
        digest = hash_file(data)
        blob = Path(os.readlink(data)).name if data.is_symlink() else data.name
        if re.fullmatch('[0-9a-f]{64}', blob) and digest != blob:
            raise ValueError('Dataset checksum mismatch')
        rows = validate_benchmark_records(pq.read_table(data).to_pylist())
        return rows, dict(
            **source, prefix='', file=task + '.parquet', split='test',
            data_sha256=digest, records_sha256=hash_json(rows), n=len(rows),
            completion_version='published_completion_v1', schema=SCHEMA, storage_format='parquet',
        )

    # Older versioned releases store per-task JSON files and a shared manifest.
    manifest_file = download('MANIFEST.json')
    manifest = read_json(manifest_file)
    if manifest.get('schema') != SCHEMA or not manifest.get('passed'):
        raise ValueError('Unvalidated or incompatible benchmark manifest')
    spec = manifest['datasets'][task]
    if spec['file'] != task + '/evaluation.json':
        raise ValueError('Invalid dataset path in manifest')
    data = download(spec['file'])
    digest = hash_file(data)
    if digest != spec['sha256']:
        raise ValueError('Dataset checksum mismatch')
    rows = validate_benchmark_records(read_json(data))
    if len(rows) != spec['n']:
        raise ValueError('Dataset population mismatch')
    return rows, dict(
        **source, prefix=prefix, manifest_sha256=hash_file(manifest_file), data_sha256=digest,
        n=len(rows), completion_version=spec['completion_version'], schema=SCHEMA,
    )
