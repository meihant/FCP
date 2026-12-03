"""Versioned seven-field benchmark bundles, loaded directly from the Hub."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

ROOT = Path(__file__).resolve().parent
TASKS = ('nq','triviaqa','squad','sealqa','hotpotqa','2wikimultihopqa',
         'counterfact','zsre','nq_swap','faithfulnessqa')
FIELDS = ('id','evidence','question','completion','answer','alias','required_alias_groups')
SCHEMA = 'factoid_qa_eval_v1'


def read(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path, 'rt', encoding='utf-8') as f:
        return json.load(f)


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.{uuid.uuid4().hex}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''): digest.update(block)
    return digest.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def code_identity():
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(list(ROOT.rglob('*.py'))+[ROOT/'protocol.json',ROOT/'defaults.json'])}


def validate(rows):
    if not rows or len(rows) != len({r['id'] for r in rows}):
        raise ValueError('Empty dataset or duplicate IDs')
    for row in rows:
        if set(row) != set(FIELDS): raise ValueError('Expected the seven public fields')
        for key in ('id','evidence','question','completion','answer'):
            if not isinstance(row[key],str) or not row[key].strip():
                raise ValueError(f'Invalid {key} for {row.get("id")}')
        if not isinstance(row['alias'],list) or any(not isinstance(a,str) or not a.strip() for a in row['alias']):
            raise ValueError('Invalid aliases')
        groups = row['required_alias_groups']
        if not isinstance(groups,list) or not groups or any(not isinstance(g,list) or not g or any(not isinstance(a,str) or not a.strip() for a in g) for g in groups):
            raise ValueError('Invalid AND-of-OR answer groups')
    return rows


def public_row(row):
    if set(row) == set(FIELDS): return dict(row)
    answer = row['target']; aliases = list(dict.fromkeys(a for a in row['answers'] if a != answer))
    return dict(id=str(row['source_id']), evidence=row['context'], question=row['question'],
                completion=row['completion'], answer=answer, alias=aliases,
                required_alias_groups=row.get('required_alias_groups') or [[answer]+aliases])


def runtime_rows(rows, version):
    return [dict(source_id=r['id'],context=r['evidence'],question=r['question'],completion=r['completion'],
                 target=r['answer'],answers=[r['answer']]+r['alias'],required_alias_groups=r['required_alias_groups'],
                 completion_version=version) for r in validate(rows)]


def hub_arguments(parser, optional=False):
    defaults = read(ROOT/'defaults.json')
    parser.add_argument('--repo-id', default=None if optional else defaults['repo_id'])
    parser.add_argument('--repo-type', choices=['model','dataset'], default=None if optional else defaults['repo_type'])
    parser.add_argument('--revision', default=None if optional else defaults['revision'])
    parser.add_argument('--prefix', default=None if optional else defaults['prefix'])
    parser.add_argument('--cache-dir', type=Path, default=os.environ.get('FCP_EVAL_CACHE'))
    parser.add_argument('--local-files-only', action='store_true')


def fetch_bundle(task, repo_id, repo_type, revision, prefix, cache_dir=None, local_files_only=False):
    from huggingface_hub import HfApi, hf_hub_download
    if task not in TASKS: raise ValueError(task)
    if local_files_only:
        if not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('Offline use requires an immutable Hub commit')
        commit = revision
    else:
        commit = HfApi().repo_info(repo_id, repo_type=repo_type, revision=revision).sha
    def download(name):
        return Path(hf_hub_download(repo_id, prefix.rstrip('/')+'/'+name, repo_type=repo_type,
                    revision=commit, cache_dir=cache_dir, local_files_only=local_files_only))
    manifest_file = download('MANIFEST.json'); manifest = read(manifest_file)
    if manifest.get('schema') != SCHEMA or not manifest.get('passed'):
        raise ValueError('Unvalidated or incompatible benchmark manifest')
    spec = manifest['datasets'][task]; filename = spec['file']
    if filename != task+'/evaluation.json': raise ValueError('Invalid dataset path in manifest')
    data = download(filename)
    if sha(data) != spec['sha256']: raise ValueError('Dataset checksum mismatch')
    rows = validate(read(data))
    if len(rows) != spec['n']: raise ValueError('Dataset population mismatch')
    receipt = dict(dataset=task,repo_id=repo_id,repo_type=repo_type,revision=commit,prefix=prefix,
                   manifest_sha256=sha(manifest_file),data_sha256=sha(data),n=len(rows),
                   completion_version=spec['completion_version'],schema=SCHEMA)
    return rows, receipt


def load_args(args, task):
    return fetch_bundle(task, **{k:getattr(args,k) for k in
        ('repo_id','repo_type','revision','prefix','cache_dir','local_files_only')})


def write_bundle(out, datasets, versions, provenance):
    out = Path(out); specs = {}
    for task, rows in datasets.items():
        validate(rows); path = out/task/'evaluation.json'; save(path,rows)
        specs[task] = dict(file=task+'/evaluation.json',sha256=sha(path),n=len(rows),
                          completion_version=versions[task])
    manifest = dict(schema=SCHEMA,passed=True,datasets=specs,fields=list(FIELDS),provenance=provenance)
    save(out/'MANIFEST.json',manifest)
    return manifest
