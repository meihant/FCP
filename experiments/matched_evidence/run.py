"""Four matched NQ evidence arms using pinned public loading, decoding and scoring APIs."""
import gc
import hashlib
import json
import sys
from pathlib import Path

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config',type=Path,required=True)
parser.add_argument('--stage',choices=['prepare','evaluate','report'],required=True)
ARGS=parser.parse_args()
CONFIG=ARGS.config.resolve()
SPEC=json.loads(CONFIG.read_text())
OUT=Path(SPEC['out'])
PUBLIC=Path(SPEC['public_runtime'])
BUDGET=SPEC['max_new_tokens']
BATCH=SPEC.get('batch_size',32)
WINDOW=SPEC.get('total_window',4096)
DATASET=SPEC['dataset']
assert BUDGET>0 and BATCH>0
sys.path.insert(0, str(PUBLIC))
from eval.share import hash_file, hash_json, read_json, write_json, generate_cached_answers, load_generation_model, verify_cached_generation, get_runtime_versions
from eval.evaluation import score_dataset_prediction
from train.preprocessing import build_reconstruction_prompt

MODELS = ['vanilla', 'fcp']
REPS = ['raw', 'guided_triples']

def plain(text):
    """Remove field markers and replace relation underscores, retaining field text/order."""
    import re
    blocks = re.findall(r'\[Start\](?:(?!\[Start\]|\[End\]).)*\[End\]',text,re.S)
    assert re.sub(r'\[Start\](?:(?!\[Start\]|\[End\]).)*\[End\]','',text,flags=re.S).strip()==''
    result=[]
    for block in blocks:
        body=block[len('[Start]'):-len('[End]')]
        if '[Mid-SR]' in body:
            subject,rest=body.split('[Mid-SR]',1)
            relation,sep,obj=rest.partition('[Mid-RO]')
            body=subject+' '+relation.replace('_',' ')+(' '+obj if sep else '')
        result.append(body.replace('[Mid-SR]',' ').replace('[Mid-RO]',' ').strip())
    return '\n'.join(result)

def check():
    """Validate frozen adapter, public source, model files and prepared evidence."""
    spec=read_json(CONFIG)
    for p,h in spec['files'].items(): assert hash_file(p)==h,p
    return spec

def prepare():
    """Load pinned public Hub NQ and its input-bound shared query-guided cache."""
    from eval.factoid_qa_eval.prepare_dataset import download_benchmark_bundle,build_runtime_records
    from eval.triple_cache import load_cached_triples
    from transformers import AutoTokenizer
    spec=check()
    public,receipt=download_benchmark_bundle(DATASET,repo_id=spec['dataset_repo'],repo_type='dataset',
        revision=spec['dataset_revision'],prefix='',cache_dir=Path(spec['hub_cache']),local_files_only=True)
    data=build_runtime_records(public,receipt['completion_version'])
    data=load_cached_triples(data,spec['triple_cache'],extractor=None)
    assert len(data)==spec['expected_n'] and all(isinstance(r.get('triples'),str) for r in data)
    audit={}
    for m in MODELS:
        tok=AutoTokenizer.from_pretrained(spec['models'][m],local_files_only=True,padding_side='left')
        for rep in REPS:
            sequences=inputs(data,m,rep,tok)
            audit[m+'_'+rep]=dict(n=len(data),max_tokens=max(len(r['ids']) for r in sequences),
                inputs_sha256=hash_json([r['ids'] for r in sequences]))
    write_json(OUT/'data.json',data)
    write_json(OUT/'data_receipt.json',receipt)
    write_json(OUT/'INPUTS_READY.json',dict(passed=True,n=len(data),empty_triples=sum(not r['triples'].strip() for r in data),
        data_sha256=hash_file(OUT/'data.json'),plan_sha256=hash_file(CONFIG),arms=audit))
    print('INPUTS_READY',json.dumps(read_json(OUT/'INPUTS_READY.json')),flush=True)

def inputs(data,method,rep,tok):
    """Encode raw or shared triples with ordinary/ChatML model-native prompts."""
    result=[]
    for row in data:
        content=row['context'] if rep=='raw' else (plain(row['triples']) if method=='vanilla' else row['triples'])
        text=content+'\n\n'+row['completion'] if method=='vanilla' else build_reconstruction_prompt(content)+row['completion']
        ids=tok.encode(text,add_special_tokens=True)
        assert 0<len(ids)<=WINDOW-BUDGET,(row['source_id'],method,rep,len(ids))
        result.append(dict(row,ids=ids,prompt_sha256=hashlib.sha256(text.encode()).hexdigest()))
    return result

def validate_outputs(outputs,eos):
    """Reject missing/over-budget outputs or inconsistent EOS termination."""
    for p in outputs:
        ids=p['generated_token_ids']
        assert 0<len(ids)<=BUDGET
        if p['stop']=='eos': assert ids[-1] in eos and not any(t in eos for t in ids[:-1])
        else: assert p['stop']=='max_new_tokens' and len(ids)==BUDGET and not any(t in eos for t in ids)

def evaluate():
    """Require actual GPU state audits and repeated smoke before scoring each full arm."""
    import torch
    spec=check();ready=read_json(OUT/'INPUTS_READY.json')
    assert ready['passed'] and ready['plan_sha256']==hash_file(CONFIG)
    assert ready['data_sha256']==hash_file(OUT/'data.json')
    data=read_json(OUT/'data.json');torch.manual_seed(42)
    for m in MODELS:
        model,tok,eos,_=load_generation_model(Path(spec['models'][m]))
        for rep in REPS:
            key=m+'_'+rep;group=inputs(data,m,rep,tok)
            assert hash_json([r['ids'] for r in group])==ready['arms'][key]['inputs_sha256']
            stress=sorted(group,key=lambda r:len(r['ids']),reverse=True)[:BATCH]
            audit=verify_cached_generation(model,tok,eos,stress)
            write_json(OUT/'validation'/key/'state.json',audit)
            first=generate_cached_answers(model,tok,eos,stress,budget=BUDGET)
            write_json(OUT/'validation'/key/'first.json',first)
            second=generate_cached_answers(model,tok,eos,stress,budget=BUDGET)
            write_json(OUT/'validation'/key/'second.json',second)
            assert len(first)==len(second)==len(stress)
            validate_outputs(first+second,eos)
            write_json(OUT/'validation'/key/'PASSED.json',dict(passed=True,state=audit,
                differing_rows=sum(a['generated_token_ids']!=b['generated_token_ids'] for a,b in zip(first,second)),
                repeats='Diagnostic only; differences do not block',ids=[r['source_id'] for r in stress]))
            predictions=[]
            for start in range(0,len(group),BATCH):
                batch=group[start:start+BATCH];decoded=generate_cached_answers(model,tok,eos,batch,budget=BUDGET)
                assert len(decoded)==len(batch);validate_outputs(decoded,eos)
                for row,p in zip(batch,decoded):
                    predictions.append(dict(p,source_id=row['source_id'],prompt_sha256=row['prompt_sha256'],
                        match=score_dataset_prediction(DATASET,p['generated_text'],row)))
                if start%320==0:print(key,len(predictions),'/',len(group),flush=True)
            write_json(OUT/'predictions'/(key+'.json'),predictions)
            score=dict(n=len(predictions),alias_hit_percent=100*sum(p['match']['correct'] for p in predictions)/len(predictions),
                predictions_sha256=hash_file(OUT/'predictions'/(key+'.json')),plan_sha256=hash_file(CONFIG),
                runtime=get_runtime_versions())
            write_json(OUT/'scores'/(key+'.json'),score);print('COMPLETE',key,score,flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
    report()

def report():
    """Rescore all records, validate identity and write paired-bootstrap results."""
    import numpy as np
    spec=check();data=read_json(OUT/'data.json');scores={};predictions={}
    for m in MODELS:
        for rep in REPS:
            key=m+'_'+rep;score=read_json(OUT/'scores'/(key+'.json'))
            assert score['plan_sha256']==hash_file(CONFIG)
            assert score['predictions_sha256']==hash_file(OUT/'predictions'/(key+'.json'))
            assert read_json(OUT/'validation'/key/'PASSED.json')['passed']
            pp=read_json(OUT/'predictions'/(key+'.json'))
            assert len(pp)==score['n']==len(data)==spec['expected_n']
            assert [r['source_id'] for r in pp]==[r['source_id'] for r in data]
            for p,r in zip(pp,data):assert p['match']==score_dataset_prediction(DATASET,p['generated_text'],r)
            assert abs(score['alias_hit_percent']-100*sum(p['match']['correct'] for p in pp)/len(pp))<1e-9
            scores[key]=score;predictions[key]=pp
    rng=np.random.default_rng(42);deltas={}
    for rep in REPS:
        d=np.array([int(f['match']['correct'])-int(v['match']['correct']) for v,f in zip(predictions['vanilla_'+rep],predictions['fcp_'+rep])])
        boot=[100*rng.choice(d,len(d),replace=True).mean() for _ in range(2000)]
        deltas[rep]=dict(fcp_minus_vanilla_pp=float(100*d.mean()),ci95_pp=np.percentile(boot,[2.5,97.5]).tolist())
    write_json(OUT/'summary.json',dict(complete=True,scores=scores,paired_differences=deltas,protocol=spec['protocol']))
    print('FINAL',json.dumps(read_json(OUT/'summary.json')),flush=True)

if __name__=='__main__':
    {'prepare':prepare,'evaluate':evaluate,'report':report}[ARGS.stage]()
