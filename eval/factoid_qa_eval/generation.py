"""Zero-shot generation from a pinned Hub bundle, with a real GPU smoke gate."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from _data import ROOT,TASKS,code_identity,digest,hub_arguments,load_args,read,runtime_rows,save,sha


def model_identity(path):
    path=Path(path).resolve()
    if not (path/'config.json').is_file() or not list(path.glob('*.safetensors')):
        raise ValueError('Checkpoint must contain config.json and local safetensors weights')
    return dict(path=str(path),configuration={p.name:sha(p) for p in path.glob('*.json')},
                weights={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in path.glob('*.safetensors')})


def representations(args, rows, receipt, out):
    """Join input-bound method representations; never accept ID-only cached maps."""
    if args.method not in ('fcp','kllm'):return rows,None
    folder=args.representations
    if folder is None:
        folder=out.parent/(out.name+'.representations')
        cmd=[sys.executable,str(ROOT/'preprocessing.py'),'representations','--dataset',args.dataset,
             '--method',args.method,'--out',str(folder)]
        for name in ('repo_id','repo_type','prefix'):
            cmd+=['--'+name.replace('_','-'),getattr(args,name)]
        cmd+=['--revision',receipt['revision']]
        for name in ('extractor','chunk_tokenizer','ner_model','cache_dir'):
            value=getattr(args,name)
            if value is not None:cmd+=['--'+name.replace('_','-'),str(value)]
        if args.local_files_only:cmd+=['--local-files-only']
        if not (folder/'READY.json').exists():subprocess.run(cmd,check=True)
    proof=read(folder/'READY.json')
    if proof.get('smoke') and not args.smoke:raise ValueError('Smoke representations cannot serve a full run')
    if not proof['passed'] or proof['method']!=args.method or proof['dataset']!=args.dataset:
        raise ValueError('Wrong representations')
    if proof['data_sha256']!=receipt['data_sha256']:raise ValueError('Representations belong to other inputs')
    path=folder/'rows.json'
    if sha(path)!=proof['sha256']:raise ValueError('Representations changed')
    values=read(path)
    if len(values)!=len({r['source_id'] for r in values}):raise ValueError('Duplicate representations')
    byid={r['source_id']:r for r in values}
    selected=[byid[r['source_id']] for r in rows]
    if args.method=='fcp':
        for row,rep in zip(rows,selected):
            for key in ('source_id','context','question','completion','target','answers','required_alias_groups'):
                if row[key]!=rep[key]:raise ValueError('FCP input mismatch: '+key)
            if 'triples' not in rep:raise ValueError('Missing FCP triples')
        return [dict(rep,completion_version=receipt['completion_version']) for rep in selected],None
    return rows,selected


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=TASKS,required=True)
    p.add_argument('--method',choices=['vanilla','fcp','kllm','colmlm'],required=True)
    p.add_argument('--architecture',choices=['smollm135m','smollm360m','smollm17b','gemma1b'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--vendor-src',type=Path);p.add_argument('--annotator-model',type=Path)
    p.add_argument('--representations',type=Path);p.add_argument('--extractor',type=Path)
    p.add_argument('--chunk-tokenizer',type=Path);p.add_argument('--ner-model')
    p.add_argument('--smoke',action='store_true',help='32 length-stratified real rows, same batch and runtime')
    hub_arguments(p);return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.dataset in TASKS[6:] and args.architecture!='smollm360m':
        raise ValueError('The registered Faithfulness protocol uses 360M only')
    if args.method=='colmlm' and (not args.vendor_src or not args.annotator_model):
        raise ValueError('Co-LMLM requires --vendor-src and --annotator-model')
    public,receipt=load_args(args,args.dataset)
    identity=dict(data=receipt,code=code_identity(),checkpoint=model_identity(args.checkpoint),
                  method=args.method,architecture=args.architecture,batch=32,max_answer_tokens=32,
                  prompt_policy='context_completion_context_index_v1' if args.method=='colmlm' else args.method)
    if args.method=='colmlm':
        identity['annotator']=model_identity(args.annotator_model)
        identity['vendor']={str(p.relative_to(args.vendor_src)):sha(p) for p in sorted(args.vendor_src.rglob('*.py'))}
    if args.representations:identity['representations']=sha(args.representations/'READY.json')
    for key in ('extractor','chunk_tokenizer','ner_model'):
        if getattr(args,key) is not None:identity[key]=str(getattr(args,key))
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity_file=args.out/'run_identity.json'
        if identity_file.exists() and read(identity_file)!=identity:
            raise ValueError('Inputs, code or model changed: use a new output directory')
        save(identity_file,identity)
        if not args.smoke:
            smoke=args.out/'smoke'
            cmd=[sys.executable,str(Path(__file__).resolve())]
            for key in ('dataset','method','architecture','checkpoint','vendor_src','annotator_model',
                        'representations','extractor','chunk_tokenizer','ner_model','repo_id','repo_type','prefix','cache_dir'):
                value=getattr(args,key)
                if value is not None:cmd+=['--'+key.replace('_','-'),str(value)]
            cmd+=['--revision',receipt['revision'],'--out',str(smoke),'--smoke']
            if args.local_files_only:cmd+=['--local-files-only']
            subprocess.run(cmd,check=True)
            before=sha(smoke/'predictions.jsonl')
            subprocess.run(cmd,check=True)
            if sha(smoke/'predictions.jsonl')!=before:raise ValueError('Smoke resume changed predictions')
            gate=read(smoke/'SMOKE_PASSED.json')
            if not gate['passed'] or gate['identity']!=identity:raise ValueError('Stale or failed GPU smoke')
        if args.smoke:
            ordered=sorted(range(len(public)),key=lambda i:len(public[i]['evidence']))
            count=min(32,len(public));indices=sorted({ordered[round(i*(len(ordered)-1)/max(1,count-1))] for i in range(count)})
            public=[public[i] for i in indices]
        data_receipt=dict(receipt,smoke=args.smoke,selected_ids=[r['id'] for r in public] if args.smoke else None)
        save(args.out/'data_receipt.json',data_receipt)
        rows=runtime_rows(public,receipt['completion_version'])
        rows,anonymous=representations(args,rows,receipt,args.out)
        datafile=args.out/'runtime_input.json';save(datafile,rows)
        os.environ['EVAL_ANSWER_TOKENS']='32'
        sys.path.insert(0,str(ROOT/'_runtime'))
        forwarded=['--checkpoint',str(args.checkpoint),'--out',str(args.out),'--data',str(datafile)]
        if args.method=='colmlm':
            forwarded+=['--vendor-src',str(args.vendor_src),'--annotator-model',str(args.annotator_model)]
            from online_eval import main as run
        else:
            forwarded+=['--method',args.method]
            if anonymous is not None:
                ap=args.out/'anonymous.json';save(ap,anonymous)
                save(ap.with_suffix('.READY.json'),dict(passed=True,data_sha256=sha(datafile),sha256=sha(ap),labels_used=False))
                forwarded+=['--anonymous-data',str(ap)]
            from baseline_eval import main as run
        sys.argv=[sys.argv[0]]+forwarded;run(args.dataset)
        # Read the Hub again at the immutable generation commit, through the public scorer.
        command=[sys.executable,str(ROOT/'evaluation.py'),str(args.out/'predictions.jsonl'),
                 '--output',str(args.out/'score.json')]
        if args.smoke:command+=['--allow-smoke']
        if args.cache_dir:command+=['--cache-dir',str(args.cache_dir)]
        if args.local_files_only:command+=['--local-files-only']
        subprocess.run(command,check=True)
        score=read(args.out/'score.json');done=read(args.out/'completed.json')
        if score['n']!=len(rows) or not done['passed'] or score['predictions_sha256']!=done['predictions_sha256']:
            raise ValueError('Generation/scoring integrity failure')
        predictions=[json.loads(line) for line in (args.out/'predictions.jsonl').open() if line.strip()]
        if not read(args.out/'preflight.json')['passed']:raise ValueError('Missing runtime preflight')
        for row,prediction in zip(rows,predictions):
            if args.method=='colmlm':
                audit=prediction['index_audit'];generated=prediction['contextual']
                expected=hashlib.sha256((row['context']+'\n\n'+row['completion']).encode()).hexdigest()
                if audit['generation_prompt_sha256']!=expected or audit['context_usage']!='generation_and_index':
                    raise ValueError('Co-LMLM prompt policy changed')
                if len(generated['content_tokens'])>32:raise ValueError('Answer budget exceeded')
                if generated['num_retrievals']!=len(generated['retrieved']):raise ValueError('Retrieval audit mismatch')
                if any(hit['metadata']['question_index_id']!=audit['index_id'] for hit in generated['retrieved']):
                    raise ValueError('Cross-question retrieval')
            elif len(prediction['generated_token_ids'])>32:raise ValueError('Answer budget exceeded')
        if args.smoke:
            texts=[p['contextual']['answer'] if 'contextual' in p else p['generated_text'] for p in predictions]
            if not any(t.strip() for t in texts):raise ValueError('Smoke generated only empty answers')
            save(args.out/'SMOKE_PASSED.json',dict(passed=True,identity=identity,n=len(rows),
                 predictions_sha256=score['predictions_sha256'],scope='Actual GPU annotation/representation and batch32 decoding/scoring; small subset'))
        print('COMPLETE',args.dataset,args.method,score['alias_hit_percent'],flush=True)


if __name__=='__main__':main()
