"""32 visible-token Co-LMLM replay over unchanged full-Wikipedia indexes."""
import copy,os,time,types
import json
from pathlib import Path
from suite import *
def run(task,args,source):
    from suite import data,score,rescore
    from runtime_paths import activate_colmlm
    activate_colmlm(args.vendor_src)
    os.environ['LIGER_KERNEL_IMPL_ROPE']='nvidia-triton'
    import torch
    from transformers import GenerationConfig
    from lmlm.colmlm.checkpoint import load_retriever_checkpoint
    from lmlm.generate import RetrievalConfig
    from inference import BoundedGenerator,System
    from audited_batch import BatchSystem
    import validated_preflight as validation
    import resume
    from retrieval import FullIndex
    cp=args.checkpoint;dest=args.out;args.data=source;arch=args.architecture
    if resume.guard(args,task,'colmlm'):return
    save(dest/'index_signature.json',dict(manifest_sha256=sha(args.index_manifest)))
    ck=load_retriever_checkpoint(str(cp),torch_dtype=torch.bfloat16,device='cuda',attn_implementation='flash_attention_2')
    torch.set_num_threads(1)
    native=types.SimpleNamespace(tok=ck.tokenizer,index=FullIndex(args.index_manifest,cp))
    native.gen=BoundedGenerator(model=ck.model,tokenizer=ck.tokenizer,index=native.index,
        generation_config=GenerationConfig(do_sample=False,max_new_tokens=4096,pad_token_id=ck.tokenizer.pad_token_id,eos_token_id=ck.tokenizer.eos_token_id,use_cache=True),
        retrieval_config=RetrievalConfig(retrieval_top_k=1,similarity_threshold=.7,max_retrievals=None),max_content_tokens=32)
    native.generate=types.MethodType(System.generate,native)
    system=types.SimpleNamespace(native=native,loaded=ck);bat=BatchSystem(native)
    rows=data(task,source);prompts=[r['completion'] for r in rows]
    assert max(len(ck.tokenizer.encode(p,add_special_tokens=True)) for p in prompts)<=4064
    chosen=sorted(range(len(rows)),key=lambda i:len(ck.tokenizer.encode(prompts[i])),reverse=True)[:32]
    sample=[prompts[i] for i in chosen]
    nn=[copy.deepcopy(native.generate(p)) for p in sample]
    ss=[bat.generate([p])[0] for p in sample]
    save(dest/'bf16_native_singleton_diagnostics.json',dict(native=nn,singleton=ss))
    bb=bat.generate(sample,audit=True)
    audit=validation.verify(system,sample,[native.index]*len(sample),dict(bat.audit),nn,bb)
    save(dest/'preflight.json',dict(passed=True,state_audit=audit,batch=32))
    bat.generate(prompts[:32]);pred=[];seconds=0.
    # Historical indexes expose diagnostic calls; do not accumulate millions of entries.
    for off in range(0,len(rows),32):
        group=rows[off:off+32];saved=resume.load_chunk(dest,off,group)
        if saved:
            pred+=saved['predictions'];seconds+=saved['timing']['seconds'];continue
        torch.cuda.synchronize();start=time.perf_counter()
        outputs=bat.generate(prompts[off:off+32]);torch.cuda.synchronize();elapsed=time.perf_counter()-start
        pp=[dict(source_id=r['source_id'],contextual=p,match=score(task,p['answer'],r),
            coverage=score(task,'\n\n'.join(x['value'] for x in p['retrieved']),r)) for r,p in zip(group,outputs)]
        resume.save_chunk(dest,off,group,pp,dict(seconds=elapsed));pred+=pp;seconds+=elapsed
        native.index.calls.clear()
        print('RETRIEVAL',arch,task,len(pred),len(rows),flush=True)
    path=dest/'predictions.jsonl';path.write_text(''.join(json.dumps(p,ensure_ascii=False)+'\n' for p in pred))
    save(dest/'completed.json',dict(passed=True,**rescore(task,pred,rows),protocol='evidence20b_32_v1',suite='retrieval_evidence',method='colmlm',
        checkpoint=str(cp),checkpoint_config_sha256=sha(cp/'config.json'),tokenizer_sha256=sha(cp/'tokenizer.json'),input_sha256=sha(source),predictions_sha256=sha(path),
        max_content_tokens=32,batch=32,greedy=True,dtype='bfloat16',use_cache=True,total_window=4096,
        cache_rollback_policy='compact_sliding_attention_v1',index_scope='full_Wikipedia_independent_model_index',
        retrieval_policy=dict(retrieval_top_k=1,similarity_threshold=.7,max_retrievals=None),
        seconds=seconds,ms_per_query=1000*seconds/len(rows),mean_successful_retrievals=sum(len(p['contextual']['retrieved']) for p in pred)/len(rows)))
