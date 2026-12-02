"""Rebuild verified subsets using question-conditioned summaries and blind answers.

The source documents and frozen references are separate files. References are
opened only after all generation calls. Sufficiency self-reports are diagnostics,
not additional selection gates. Regeneration can vary across runtime versions.
"""
import argparse,hashlib,importlib,json,time
from pathlib import Path
from suite import *

def main(task):
    assert task in ['triviaqa','sealqa']
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',type=Path,required=True);p.add_argument('--evidence-tokenizer',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();assert not a.out.exists(),'Use a new output directory'
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    prompts=importlib.import_module('summary_prompts_'+task)
    pins=read(ROOT/task/'data/filter_model.json')
    for name,h in pins['model_files'].items():assert sha(a.model/name)==h,name
    assert sha(a.evidence_tokenizer)==pins['evidence_tokenizer_sha256']
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    small=Tokenizer.from_file(str(a.evidence_tokenizer));small.no_padding();small.no_truncation()
    llm=LLM(model=str(a.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=32768,max_num_seqs=4,max_num_batched_tokens=16384,gpu_memory_utilization=.85,seed=42,enable_prefix_caching=True,enable_chunked_prefill=True,gdn_prefill_backend='triton',limit_mm_per_prompt={'image':0,'video':0})
    params=SamplingParams(temperature=0,max_tokens=1536,seed=42)
    def prompt(instruction,payload):
        assert set(payload).isdisjoint({'target','answers','aliases','reference_answer','original_aliases'})
        text=tok.apply_chat_template([dict(role='system',content=prompts.SYSTEM),dict(role='user',content=instruction+'\n'+json.dumps(payload,ensure_ascii=False))],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        return tok.encode(text,add_special_tokens=False)
    def infer(stage,jobs,instruction):
        result={}
        for off in range(0,len(jobs),4):
            group=jobs[off:off+4];inputs=[prompt(instruction,j['payload']) for j in group]
            assert all(len(ids)+1536<=32768 for ids in inputs)
            started=time.perf_counter();outputs=llm.generate([dict(prompt_token_ids=i) for i in inputs],params,use_tqdm=False);elapsed=time.perf_counter()-started
            for j,o in zip(group,outputs):
                output=o.outputs[0];r=dict(key=j['key'],request_sha256=hashlib.sha256(json.dumps(j,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),raw=output.text,finish_reason=output.finish_reason,passed=False,seconds_share=elapsed/len(group))
                try:
                    assert output.finish_reason!='length','output_exhausted'
                    text=output.text.split('</think>')[-1];start=text.find('{');assert start>=0,'missing_json'
                    obj=json.JSONDecoder().raw_decode(text[start:])[0]
                    assert type(obj.get('sufficient')) is bool
                    assert isinstance(obj.get('answer' if stage=='blind_answer' else 'summary'),str)
                    r.update(passed=True,result=obj)
                except (ValueError,AssertionError,TypeError,AttributeError) as e:r['error']=str(e)
                result[j['key']]=r;save(a.out/stage/(hashlib.sha256(j['key'].encode()).hexdigest()+'.json'),r)
            print(stage,min(off+4,len(jobs)),len(jobs),flush=True)
        return result
    inputs=read(ROOT/task/'data/source_inputs.json.gz');direct=[];maps=[];fragments={}
    for r in inputs:
        sid=r['source_id'];payload=dict(question=r['question'],documents=r['documents'])
        if len(prompt(prompts.SUMMARIZE,payload))+1536<=32768:direct.append(dict(key=sid,payload=payload));continue
        fragments[sid]=[]
        for di,d in enumerate(r['documents']):
            offsets=tok(d['text'],add_special_tokens=False,return_offsets_mapping=True)['offset_mapping'];last=0
            for start in range(0,len(offsets),11872):
                end=min(start+12000,len(offsets));left=0 if start==0 else offsets[start][0];right=len(d['text']) if end==len(offsets) else offsets[end][0]
                assert left<=last or start==0;last=right
                key=f'{sid}:{di}:{start}';fragments[sid].append(key)
                doc=dict(title=d['title'],text=d['text'][left:right],char_start=left,char_end=right)
                if task=='sealqa':
                    # Match the recorded LongSeal fragment fields exactly.
                    doc=dict(title=d['title'],date=d.get('date'),text=d['text'][left:right],char_start=left,char_end=right)
                maps.append(dict(key=key,payload=dict(question=r['question'],documents=[doc])))
                if end==len(offsets):break
            assert last==len(d['text'])
    proposed=infer('direct',direct,prompts.SUMMARIZE);mapped=infer('map',maps,prompts.MAP);reductions=[]
    for r in inputs:
        sid=r['source_id']
        if sid not in fragments or not all(mapped[k]['passed'] for k in fragments[sid]):continue
        payload=dict(question=r['question'],documents=[dict(fragment=k,**mapped[k]['result']) for k in fragments[sid]])
        if len(prompt(prompts.REDUCE,payload))+1536<=32768:reductions.append(dict(key=sid,payload=payload))
    proposed.update(infer('reduce',reductions,prompts.REDUCE))
    repairs=[dict(key=r['source_id'],payload=dict(question=r['question'],evidence=proposed[r['source_id']]['result']['summary'])) for r in inputs if proposed.get(r['source_id'],{}).get('passed') and len(small.encode(proposed[r['source_id']]['result']['summary'],add_special_tokens=False).ids)>512]
    for sid,r in infer('length_repair',repairs,prompts.SUMMARIZE+'\nShorten this existing evidence passage to at most 170 English words. Preserve all supported question constraints. Do not add facts.').items():
        if r['passed']:proposed[sid]=r
    blind=infer('blind_answer',[dict(key=r['source_id'],payload=dict(question=r['question'],evidence=proposed[r['source_id']]['result']['summary'])) for r in inputs if proposed.get(r['source_id'],{}).get('passed')],prompts.VERIFY)
    # Model-facing work has finished. Only now read reference labels and aliases.
    refs=read(ROOT/task/'data/scoring_references.json.gz')
    completions=read(ROOT/task/'data/completions.json')
    selected=[];audit=[]
    for ref in refs:
        sid=ref['source_id'];r=proposed.get(sid,{});b=blind.get(sid,{})
        text=r.get('result',{}).get('summary','');answer=b.get('result',{}).get('answer','')
        count=len(small.encode(text,add_special_tokens=False).ids)
        hit=bool(b.get('passed') and score(task,answer,ref)['correct'])
        keep=bool(r.get('passed') and text.strip() and 0<count<=512 and hit)
        audit.append(dict(source_id=sid,selected=keep,context=text,context_tokens=count,blind_answer=answer,blind_answer_hit=hit))
        if keep:
            prefix=completions[sid];assert prefix and 'answer to the question' not in prefix.casefold() and '?' not in prefix
            row={k:ref[k] for k in ['source_id','question','target','answers','required_alias_groups','answer_original','original_aliases'] if k in ref}
            row.update(context=text,context_tokens=count,completion=prefix,automatic_answer_match=True,selection_blind_answer=answer)
            selected.append(row)
    save(a.out/'evaluation.json',selected);save(a.out/'selection_audit.json',audit)
    save(a.out/'READY.json',dict(passed=True,n=len(selected),parent_n=len(refs),input_sha256=sha(a.out/'evaluation.json'),protocol='golden_evidence',custom_llm_filtered_subset=True,labels_used_only_after_generation=True))
