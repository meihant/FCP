from answer_budget import MAX_ANSWER_TOKENS
"""Atomic batch receipts bound to immutable model, inputs and runtime files."""
import hashlib,json,os
from pathlib import Path

HERE=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def guard(args,task,method):
    from suite import ROOT,data,rescore,lines
    cp=args.checkpoint
    signature=dict(protocol='evidence20b_32_v1',task=task,method=method,checkpoint=str(cp),
        configuration={p.name:sha(p) for p in cp.glob('*.json')},
        weights={p.name:[p.stat().st_size,p.stat().st_mtime_ns] for p in cp.glob('*.safetensors')},
        data=sha(args.data or ROOT/task/'data/evaluation.json.gz'),
        runtime={str(p.relative_to(HERE)):sha(p) for p in list(HERE.rglob('*.py'))},
        batch=32,dtype='bfloat16',greedy=True,use_cache=True,answer_tokens=MAX_ANSWER_TOKENS,
        frozen_plan=sha(ROOT/'protocol.json'))
    if method=='kllm':signature['anonymous_data']=sha(args.anonymous_data or ROOT/task/'data/kllm.json.gz')
    if method=='colmlm':
        signature['vendor_src']=str(args.vendor_src)
        signature['retrieval_policy']=read(ROOT/'protocol.json')['colmlm_retrieval']
        signature['generation_input']='completion_only' if getattr(args,'index_manifest',None) else 'context_plus_completion'
        signature['prompt_policy']=getattr(args,'prompt_policy','completion_only_global_index_v1')
    if getattr(args,'index_manifest',None):signature['index_manifest_sha256']=sha(args.index_manifest)
    path=args.out/'signature.json'
    if path.exists():assert read(path)==signature,'Resume signature changed'
    else:save(path,signature)
    done=args.out/'completed.json'
    if done.exists():
        receipt=read(done);assert receipt['passed'] and receipt['predictions_sha256']==sha(args.out/'predictions.jsonl')
        result=rescore(task,lines(args.out/'predictions.jsonl'),data(task,args.data))
        assert result['n']==receipt['n'] and result['correct']==receipt['correct']
        print('ALREADY_COMPLETE',task,method,flush=True);return True
    return False

def load_chunk(out,offset,group):
    path=out/'chunks'/f'{offset:06d}.json'
    if not path.exists():return None
    record=read(path)
    assert record['source_ids']==[r['source_id'] for r in group]
    assert [r['source_id'] for r in record['predictions']]==record['source_ids']
    return record

def save_chunk(out,offset,group,predictions,timing):
    save(out/'chunks'/f'{offset:06d}.json',dict(source_ids=[r['source_id'] for r in group],predictions=predictions,timing=timing))
