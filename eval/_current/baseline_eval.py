from answer_budget import MAX_ANSWER_TOKENS
"""Portable BF16, B32, greedy, cached 32-token evaluation on frozen inputs."""
import argparse,json,time
from pathlib import Path
from suite import *
import resume

def main(task):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method',choices=['vanilla','fcp','kllm','raw_fact'],required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path);p.add_argument('--anonymous-data',type=Path)
    a=p.parse_args()
    if resume.guard(a,task,a.method):return
    import torch
    from engine import load_model,versions
    from cached_decode import generate
    from blind_anonymization import restore_prediction
    torch.manual_seed(42);rows=data(task,a.data);anon={}
    if a.method=='kllm':
        ap=a.anonymous_data or ROOT/task/'data/kllm.json.gz'
        if not a.anonymous_data:assert sha(ap)==read(ROOT/'MANIFEST.json')['files'][str(ap.relative_to(ROOT))]
        aa=read(ap);assert [r['source_id'] for r in aa]==[r['source_id'] for r in rows]
        anon={r['source_id']:r for r in aa}
        # Frozen maps are manifest-checked; regenerated maps must bind to this input.
        if a.anonymous_data:
            proof=read(ap.with_suffix('.READY.json'))
            assert proof['passed'] and proof['data_sha256']==sha(a.data or ROOT/task/'data/evaluation.json.gz') and proof['sha256']==sha(ap)
    model,tok,eos,_=load_model(a.checkpoint);model.config.use_cache=True
    for r in rows:
        r['input_overflow_fallback']=False
        text=model_input(a.method,r,anon.get(r['source_id']))
        if a.method=='fcp' and len(tok.encode(text,add_special_tokens=True))>(4096-MAX_ANSWER_TOKENS):
            r.update(fallback_to_raw=True,input_overflow_fallback=True);text=model_input('fcp',r,force_raw=True)
        r['ids']=tok.encode(text,add_special_tokens=True)
        assert 0<len(r['ids'])<=(4096-MAX_ANSWER_TOKENS),(r['source_id'],'input overflow: no truncation or item dropping')
    def decode(group):
        pp=generate(model,tok,eos,group,budget=MAX_ANSWER_TOKENS)
        if a.method=='kllm':
            for r,out in zip(group,pp):
                raw=tok.decode([t for t in out['generated_token_ids'] if t not in eos],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                restored,unknown=restore_prediction(raw,anon[r['source_id']]['reverse_mapping'])
                out.update(raw_generated_text=raw,generated_text=restored,unknown_identifiers=unknown)
        return pp
    stress=sorted(rows,key=lambda r:len(r['ids']),reverse=True)[:32]
    batch=decode(stress);single=decode(stress[:1])
    parity=single[0]['generated_token_ids']==batch[0]['generated_token_ids']
    diagnostic=dict(singleton_parity=parity,batch32_tokens=batch[0]['generated_token_ids'],batch1_tokens=single[0]['generated_token_ids'],source_id=stress[0]['source_id'])
    save(a.out/'bf16_batch_diagnostic.json',diagnostic)
    from cache_validation import verify
    reference=verify(model,tok,eos,stress)
    free,total=torch.cuda.mem_get_info();assert free/total>=.1
    save(a.out/'preflight.json',dict(passed=True,batch=32,**diagnostic,fp32_cache_reference=reference,software=versions(),free_fraction=free/total))
    result=[];seconds=0.
    for off in range(0,len(rows),32):
        group=rows[off:off+32]
        existing=resume.load_chunk(a.out,off,group)
        if existing:
            result+=existing['predictions'];seconds+=existing['timing']['seconds'];continue
        torch.cuda.synchronize();start=time.perf_counter();pp=decode(group);torch.cuda.synchronize();elapsed=time.perf_counter()-start
        batch_rows=[dict(source_id=r['source_id'],match=score(task,out['generated_text'],r),fallback_to_raw=r.get('fallback_to_raw',False) if a.method=='fcp' else False,**out) for r,out in zip(group,pp)]
        
        for r,item in zip(group,batch_rows):
            item['first_10_text']=tok.decode(item['generated_token_ids'][:10],skip_special_tokens=True,clean_up_tokenization_spaces=False)
            if a.method=='kllm':
                partial=tok.decode([t for t in item['generated_token_ids'][:10] if t not in eos],skip_special_tokens=False,clean_up_tokenization_spaces=False)
                item['first_10_text'],_=restore_prediction(partial,anon[r['source_id']]['reverse_mapping'])
            item['first_10_match']=score(task,item['first_10_text'],r)
        resume.save_chunk(a.out,off,group,batch_rows,dict(seconds=elapsed));result+=batch_rows;seconds+=elapsed
        print('EVAL',task,a.method,min(off+32,len(rows)),len(rows),flush=True)
    dest=a.out/'predictions.jsonl';dest.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
    save(a.out/'completed.json',dict(passed=True,**rescore(task,result,rows),method=a.method,protocol='evidence20b_32_v1',
        checkpoint=str(a.checkpoint),checkpoint_config_sha256=sha(a.checkpoint/'config.json'),tokenizer_sha256=sha(a.checkpoint/'tokenizer.json'),
        input_sha256=sha(a.data or ROOT/task/'data/evaluation.json.gz'),predictions_sha256=sha(dest),batch=32,dtype='bfloat16',greedy=True,use_cache=True,max_new_tokens=MAX_ANSWER_TOKENS,
        seconds=seconds,gpu=torch.cuda.get_device_name(),warmup_calls=2,measured_repeats=1,output_tokens=sum(len(p['generated_token_ids']) for p in result),timing_scope='Generate including prefill; KLLM restoration included; extraction and NER excluded. Not end-to-end latency.'))
