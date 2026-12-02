"""Original Qwen3-8B high-recall v4 prompt; original question and context only."""
import argparse,hashlib,time
from pathlib import Path
from suite import *
from relaxed_blocks_reference import blocks
from triple_extraction_reference import SYSTEM,USER_TMPL

def unique(raw):return list(dict.fromkeys(' '.join(b.split()) for b in blocks(raw)))
def retained(raw):
    seen=set();result=[]
    for b in blocks(raw):
        key=' '.join(b.split())
        if key not in seen:seen.add(key);result.append(b)
    return result
def split(text,tok):
    offsets=tok.encode(text,add_special_tokens=False).offsets;bounds=[0];pos=0
    while pos<len(offsets):
        end=offsets[min(pos+511,len(offsets)-1)][1]
        if end>=len(text):break
        assert end>bounds[-1];bounds.append(end);pos+=512
        while pos<len(offsets) and offsets[pos][0]<end:pos+=1
    bounds.append(len(text));parts=[text[a:b] for a,b in zip(bounds,bounds[1:])]
    if len(parts)>1 and not parts[-1].strip():
        tail=parts.pop();parts[-1]+=tail
    assert ''.join(parts)==text
    return parts
def requests_for(rows,chunker):
    requests={};mapping={}
    for r in rows:
        query=r.get('question') or r['completion'];ids=[]
        for part in split(r['context'],chunker):
            payload='QUESTION:\n'+query+'\n\nPASSAGE:\n'+part
            cid=hashlib.sha256(payload.encode()).hexdigest();requests[cid]=payload;ids.append(cid)
        mapping[r['source_id']]=ids
    return requests,mapping
def main(task):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',type=Path,required=True)
    p.add_argument('--chunk-tokenizer',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path)
    a=p.parse_args();assert not a.out.exists(),'Use a new output directory'
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    assert sha(a.chunk_tokenizer)==read(ROOT/'protocol.json')['extraction']['chunk_tokenizer_sha256']
    rows=data(task,a.data);chunker=Tokenizer.from_file(str(a.chunk_tokenizer));chunker.no_padding();chunker.no_truncation()
    tok=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
    requests,mapping=requests_for(rows,chunker)
    llm=LLM(model=str(a.model),dtype='bfloat16',tensor_parallel_size=1,max_model_len=8192,max_num_seqs=32,max_num_batched_tokens=8192,gpu_memory_utilization=.85,seed=42,enable_prefix_caching=True,enable_chunked_prefill=True)
    records={};seconds=0.
    for budget in [2048,4096]:
        pending=list(requests) if budget==2048 else [k for k,v in records.items() if v[-1]['finish_reason']=='length' or not v[-1]['blocks']]
        params=SamplingParams(temperature=0,max_tokens=budget,seed=42,repetition_penalty=1.,frequency_penalty=0.)
        for off in range(0,len(pending),32):
            keys=pending[off:off+32];prompts=[]
            for key in keys:
                text=tok.apply_chat_template([dict(role='system',content=SYSTEM),dict(role='user',content=USER_TMPL.format(TEXT=requests[key]))],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                ids=tok.encode(text,add_special_tokens=False);assert len(ids)+budget<=8192
                prompts.append(dict(prompt_token_ids=ids))
            start=time.perf_counter();out=llm.generate(prompts,params,use_tqdm=False);seconds+=time.perf_counter()-start
            for key,pred in zip(keys,out):
                o=pred.outputs[0];records.setdefault(key,[]).append(dict(raw_output=o.text,finish_reason=o.finish_reason,budget=budget,blocks=retained(o.text)))
            print('EXTRACT',budget,min(off+32,len(pending)),len(pending),flush=True)
    facts={k:retained('\n'.join(b for attempt in v for b in attempt['blocks'])) for k,v in records.items()}
    for r in rows:
        ids=mapping[r['source_id']];failed=any(not facts[k] for k in ids)
        r.update(triples='' if failed else '\n'.join(retained('\n'.join(b for k in ids for b in facts[k]))),extraction_failed=failed,fallback_to_raw=failed,output_exhausted=any(records[k][-1]['finish_reason']=='length' for k in ids))
    save(a.out/'evaluation.json',rows);save(a.out/'extractions.json',records);save(a.out/'question_chunks.json',mapping)
    save(a.out/'READY.json',dict(passed=True,n=len(rows),input_sha256=sha(a.data or ROOT/task/'data/evaluation.json.gz'),sha256=sha(a.out/'evaluation.json'),labels_in_requests=False,seconds=seconds,failures=sum(r['fallback_to_raw'] for r in rows),prompt_sha256=sha(Path(__file__).with_name('triple_extraction_reference.py'))))
