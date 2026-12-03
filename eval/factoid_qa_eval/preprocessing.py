"""Download, build and publish all ten factoid QA datasets through one interface."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from _data import (ROOT, TASKS, SCHEMA, code_identity, hub_arguments, load_args,
                   public_row, read, runtime_rows, save, sha, validate, write_bundle)


def validate_bundle(folder):
    manifest = read(folder/'MANIFEST.json')
    if manifest.get('schema') != SCHEMA or not manifest.get('passed'):
        raise ValueError('Unvalidated bundle')
    if manifest['provenance'].get('smoke'):
        raise ValueError('Smoke bundles cannot be published')
    if not manifest['datasets']: raise ValueError('Empty bundle')
    for task, spec in manifest['datasets'].items():
        if task not in TASKS or spec['file'] != task+'/evaluation.json':
            raise ValueError('Invalid dataset path')
        path = folder/spec['file']
        if sha(path) != spec['sha256'] or len(validate(read(path))) != spec['n']:
            raise ValueError('Bundle integrity failure: '+task)
    return manifest


def migrate(a):
    """Preserve the historical population and model inputs, without model calls."""
    original = read(a.legacy_root/'MANIFEST.json')
    protocol = read(a.legacy_root/'protocol.json')
    datasets = {}; versions = {}; lineage = {}
    for task in a.datasets:
        rel = task+'/data/evaluation.json.gz'; path = a.legacy_root/rel
        if sha(path) != original['files'][rel] or sha(path) != protocol['datasets'][task]['data_sha256']:
            raise ValueError('Legacy dataset checksum mismatch: '+task)
        old = read(path)
        if len(old) != protocol['datasets'][task]['n']: raise ValueError('Legacy population mismatch')
        # The CPU smoke exercises the same conversion/validation before the full pass.
        validate([public_row(r) for r in old[:32]])
        public = validate([public_row(r) for r in old])
        for before, after in zip(old, public):
            for oldkey, newkey in [('source_id','id'),('context','evidence'),('question','question'),
                                   ('completion','completion'),('target','answer')]:
                if str(before[oldkey]) != after[newkey]: raise ValueError('Migration changed '+oldkey)
            if set([before['target']]+before['answers']) != set([after['answer']]+after['alias']):
                raise ValueError('Migration changed scoring aliases')
        datasets[task] = public; versions[task] = 'pre-DeepSeek'
        lineage[task] = dict(source_sha256=sha(path),n=len(old))
    manifest = write_bundle(a.out,datasets,versions,dict(kind='lossless_legacy_migration',
        legacy_version=original['version'],legacy_manifest_sha256=sha(a.legacy_root/'MANIFEST.json'),
        datasets=lineage,smoke=False,model_requests=0))
    if a.representation_out:
        for task, public in datasets.items():
            old = read(a.legacy_root/task/'data/evaluation.json.gz')
            rows = runtime_rows(public,versions[task])
            for row, previous in zip(rows,old):
                for key in ('triples','fallback_to_raw','extraction_failed','output_exhausted'):
                    if key in previous: row[key] = previous[key]
            if any('triples' not in r for r in rows): raise ValueError('Missing legacy triples')
            rel = task+'/data/kllm.json.gz'; path = a.legacy_root/rel
            proof = read(path.with_suffix('.READY.json'))
            if sha(path)!=original['files'][rel] or proof['sha256']!=sha(path) or proof['data_sha256']!=lineage[task]['source_sha256'] or not proof['passed']:
                raise ValueError('Legacy KLLM cache is not input-bound')
            maps = read(path)
            if [r['source_id'] for r in rows] != [r['source_id'] for r in maps]: raise ValueError('Legacy map ordering')
            for method,values in [('fcp',rows),('kllm',maps)]:
                folder = a.representation_out/task/method; save(folder/'rows.json',values)
                save(folder/'READY.json',dict(passed=True,dataset=task,method=method,n=len(values),
                    data_sha256=manifest['datasets'][task]['sha256'],sha256=sha(folder/'rows.json'),
                    lineage=lineage[task],labels_in_requests=False,kind='lossless_legacy_migration'))
    print(json.dumps({t:s['n'] for t,s in manifest['datasets'].items()},indent=2))


def publish(a):
    from huggingface_hub import HfApi, CommitOperationAdd, hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    manifest = validate_bundle(a.bundle)
    prefix = a.prefix.strip('/')
    if not prefix or '..' in prefix.split('/'): raise ValueError('Use a dedicated release prefix')
    api = HfApi(); parent = api.repo_info(a.repo_id,repo_type=a.repo_type,revision=a.revision).sha
    # Releases are append-only. Never replace an existing benchmark version.
    try:
        existing = hf_hub_download(a.repo_id,prefix+'/MANIFEST.json',repo_type=a.repo_type,revision=parent)
    except EntryNotFoundError:
        existing = None
    if existing:
        if sha(existing) != sha(a.bundle/'MANIFEST.json'): raise ValueError('Release prefix already exists; choose a new version')
        for task in manifest['datasets']:
            from _data import fetch_bundle
            fetch_bundle(task,a.repo_id,a.repo_type,parent,prefix)
        commit = parent
    else:
        files = ['MANIFEST.json']+[s['file'] for s in manifest['datasets'].values()]
        result = api.create_commit(repo_id=a.repo_id,repo_type=a.repo_type,revision=a.revision,
            parent_commit=parent,commit_message='Publish versioned factoid QA benchmark '+prefix.split('/')[-1],
            operations=[CommitOperationAdd(path_in_repo=prefix+'/'+f,path_or_fileobj=str(a.bundle/f)) for f in files])
        commit = result.oid
    receipt = dict(repo_id=a.repo_id,repo_type=a.repo_type,revision=commit,prefix=prefix,
                   manifest_sha256=sha(a.bundle/'MANIFEST.json'))
    save(a.bundle/'PUBLISHED.json',receipt); print(json.dumps(receipt,indent=2))


def build(a):
    from _pipeline import build as transform
    if not a.workers > 0: raise ValueError('workers must be positive')
    if a.review_url and not (a.review_model and a.review_revision): raise ValueError('Review model and revision required')
    identity = dict(code=code_identity(),sources={t:sha(a.source_dir/t/'SOURCE.json') for t in a.datasets},
        evidence_tokenizer=sha(a.evidence_tokenizer),rewrite_tokenizer=str(a.rewrite_tokenizer),
        rewrite_model=a.rewrite_model,rewrite_revision=a.rewrite_revision,review_model=a.review_model,
        review_revision=a.review_revision,workers=a.workers)
    a.out.mkdir(parents=True,exist_ok=True)
    identity_file=a.out/'BUILD_IDENTITY.json'
    if identity_file.exists() and read(identity_file)!=identity: raise ValueError('Changed build configuration; use a new output')
    save(identity_file,identity)
    if not a.smoke:
        cmd=[sys.executable,str(ROOT/'preprocessing.py'),'build','--datasets',*a.datasets]
        for key in ('source_dir','evidence_tokenizer','rewrite_tokenizer','rewrite_url','rewrite_model','rewrite_revision',
                    'review_url','review_model','review_revision','workers'):
            value=getattr(a,key)
            if value is not None:cmd+=['--'+key.replace('_','-'),str(value)]
        cmd+=['--out',str(a.out/'smoke'),'--smoke'];subprocess.run(cmd,check=True)
        gate=read(a.out/'smoke/SMOKE_PASSED.json')
        if not gate['passed'] or gate['identity']!=identity:raise ValueError('Build smoke failed')
    manifest=transform(a,smoke=a.smoke)
    if a.smoke:save(a.out/'SMOKE_PASSED.json',dict(passed=True,identity=identity,
        counts={t:s['n'] for t,s in manifest['datasets'].items()},scope='Actual model endpoint, same worker count, up to 32 rows per dataset'))


def representation(a):
    public,receipt=load_args(a,a.dataset)
    identity=dict(data=receipt,code=code_identity(),method=a.method,extractor=str(a.extractor),
                  chunk_tokenizer=sha(a.chunk_tokenizer) if a.chunk_tokenizer else None,ner_model=a.ner_model)
    ready=a.out/'READY.json'
    if ready.exists():
        old=read(ready)
        if old.get('identity')!=identity or sha(a.out/'rows.json')!=old['sha256']:raise ValueError('Stale representations')
        return
    if not a.smoke:
        cmd=[sys.executable,str(ROOT/'preprocessing.py'),'representations','--dataset',a.dataset,'--method',a.method]
        for key in ('repo_id','repo_type','prefix','cache_dir','extractor','chunk_tokenizer','ner_model'):
            value=getattr(a,key)
            if value is not None:cmd+=['--'+key.replace('_','-'),str(value)]
        cmd+=['--revision',receipt['revision'],'--out',str(a.out/'smoke'),'--smoke']
        if a.local_files_only:cmd+=['--local-files-only']
        subprocess.run(cmd,check=True)
        if read(a.out/'smoke/READY.json')['identity']!=identity:raise ValueError('Representation smoke identity mismatch')
    if a.smoke:public=public[:32]
    rows=runtime_rows(public,receipt['completion_version']);source=a.out/'input.json';save(source,rows)
    env=dict(os.environ);env['PYTHONPATH']=str(ROOT/'_runtime')+os.pathsep+env.get('PYTHONPATH','')
    if a.method=='fcp':
        if not a.extractor or not a.chunk_tokenizer:raise ValueError('FCP requires --extractor and --chunk-tokenizer')
        cmd=[sys.executable,'-c','from extract import main; main('+repr(a.dataset)+')',
             '--data',str(source),'--out',str(a.out/'extraction'),'--model',str(a.extractor),'--chunk-tokenizer',str(a.chunk_tokenizer)]
        subprocess.run(cmd,env=env,check=True);values=read(a.out/'extraction/evaluation.json')
    else:
        if not a.ner_model:raise ValueError('KLLM requires --ner-model')
        cmd=[sys.executable,'-c','from anonymize import main; main('+repr(a.dataset)+')',
             '--data',str(source),'--out',str(a.out/'anonymized.json'),'--model',a.ner_model]
        subprocess.run(cmd,env=env,check=True);values=read(a.out/'anonymized.json')
    if [r['source_id'] for r in values]!=[r['source_id'] for r in rows]:raise ValueError('Representation population mismatch')
    save(a.out/'rows.json',values)
    save(ready,dict(passed=True,identity=identity,dataset=a.dataset,method=a.method,n=len(values),smoke=a.smoke,
                   data_sha256=receipt['data_sha256'],sha256=sha(a.out/'rows.json'),labels_in_requests=False))


def parser():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    def datasets(q):q.add_argument('--datasets',nargs='+',choices=TASKS,default=list(TASKS))
    q=sub.add_parser('download',help='Download original sources and normalize source fields');datasets(q)
    q.add_argument('--out',type=Path,required=True);q.add_argument('--cache-dir',type=Path)
    q.add_argument('--source-revision',default='main');q.add_argument('--limit',type=int,default=0)
    q.add_argument('--kilt-index');q.add_argument('--answer-groups',type=Path)
    q=sub.add_parser('build',help='Question-only completion rewriting, optional review, evidence filtering/summarization');datasets(q)
    q.add_argument('--source-dir',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q.add_argument('--evidence-tokenizer',type=Path,required=True);q.add_argument('--rewrite-tokenizer',type=Path,required=True)
    for name in ('rewrite-url','rewrite-model','rewrite-revision'):q.add_argument('--'+name,required=True)
    for name in ('review-url','review-model','review-revision'):q.add_argument('--'+name)
    q.add_argument('--workers',type=int,default=4);q.add_argument('--smoke',action='store_true')
    q=sub.add_parser('import-legacy',help='Losslessly migrate a checksummed previous release');datasets(q)
    q.add_argument('--legacy-root',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q.add_argument('--representation-out',type=Path)
    q=sub.add_parser('publish',help='Atomically upload a new release, preserving existing files')
    q.add_argument('--bundle',type=Path,required=True);q.add_argument('--repo-id',required=True)
    q.add_argument('--repo-type',choices=['model','dataset'],default='dataset');q.add_argument('--prefix',required=True)
    q.add_argument('--revision',default='main')
    q=sub.add_parser('representations',help='Input-bound FCP extraction or KLLM anonymization with a real GPU smoke')
    q.add_argument('--dataset',choices=TASKS,required=True);q.add_argument('--method',choices=['fcp','kllm'],required=True)
    q.add_argument('--out',type=Path,required=True);q.add_argument('--extractor',type=Path);q.add_argument('--chunk-tokenizer',type=Path)
    q.add_argument('--ner-model');q.add_argument('--smoke',action='store_true');hub_arguments(q)
    return p


def main(argv=None):
    a=parser().parse_args(argv)
    if a.command=='download':
        from _sources import acquire
        if a.limit<0:raise ValueError('limit must be nonnegative')
        groups=read(a.answer_groups) if a.answer_groups else None
        for task in a.datasets:
            acquire(task,a.out/task,a.cache_dir,a.source_revision,a.limit,a.kilt_index,groups)
    else:{'build':build,'import-legacy':migrate,'publish':publish,'representations':representation}[a.command](a)


if __name__=='__main__':main()
