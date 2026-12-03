from answer_budget import MAX_ANSWER_TOKENS
"""Per-question Co-LMLM annotation, encoding, indexing, retrieval and generation."""
import argparse,copy,json,os,sys,time
from pathlib import Path
from suite import *
import resume

def main(task):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--vendor-src',type=Path,required=True)
    p.add_argument('--annotator-model',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path)
    a=p.parse_args()
    a.prompt_policy='context_completion_context_index_v1'
    if resume.guard(a,task,'colmlm'):return
    assert (a.vendor_src/'lmlm').is_dir()
    from runtime_paths import activate_colmlm
    activate_colmlm(a.vendor_src)
    from protocol import golden_prompts,GOLDEN_PROMPT_POLICY
    os.environ['COLMLM_ANNOTATOR_MODEL']=str(a.annotator_model)
    os.environ['LIGER_KERNEL_IMPL_ROPE']='nvidia-triton'
    import torch,faiss
    from online_system import OnlineSystem
    import validated_preflight as validation
    faiss.omp_set_num_threads(1);rows=data(task,a.data)
    system=OnlineSystem(a.checkpoint);validation.install(system);tok=system.loaded.tokenizer
    prompts=golden_prompts((r['context'] for r in rows),(r['completion'] for r in rows))
    lengths=[len(tok.encode(t,add_special_tokens=True)) for t in prompts];assert max(lengths)<=(4096-MAX_ANSWER_TOKENS)
    chosen=sorted(range(len(rows)),key=lambda i:lengths[i],reverse=True)[:32]
    indexes,_,_=system.prepare_indexes([rows[i]['context'] for i in chosen],[f'preflight:{i}' for i in chosen])
    sample=[prompts[i] for i in chosen];native_results=[];singleton_diagnostics=[]
    for row_number,prompt,index in zip(chosen,sample,indexes):
        system.native.index=index;system.native.gen.index=index
        native=copy.deepcopy(system.native.generate(prompt));native_results.append(native)
        singleton=system.batched.generate([prompt],indexes=[index])[0]
        content_match=native['content_tokens']==singleton['content_tokens']
        retrieval_match=[h['id'] for event in native['retrieved'] for h in event]==[h['id'] for h in singleton['retrieved']]
        singleton_diagnostics.append(dict(source_id=rows[row_number]['source_id'],native=native,singleton=singleton,
            content_match=content_match,retrieval_match=retrieval_match))
        if not (content_match and retrieval_match):
            save(a.out/'native_singleton_mismatch.json',dict(source_id=rows[row_number]['source_id'],
                native=native,singleton=singleton,content_match=content_match,retrieval_match=retrieval_match))
    save(a.out/'bf16_native_singleton_diagnostics.json',singleton_diagnostics)
    batched=system.batched.generate(sample,indexes=indexes,audit=True)
    audit=validation.verify(system,sample,indexes,dict(system.batched.audit),native_results,batched)
    free,total=torch.cuda.mem_get_info();assert free/total>=.1
    save(a.out/'preflight.json',dict(passed=True,state_audit=audit,batch=32,prompt_policy=GOLDEN_PROMPT_POLICY,
        singleton_parity_dtype='float32',singleton_parity=audit['fp32_native_singleton']['passed'],
        bf16_singleton_mismatches=sum(not(d['content_match'] and d['retrieval_match']) for d in singleton_diagnostics),free_fraction=free/total))
    result=[];timings=[]
    for off in range(0,len(rows),32):
        group=rows[off:off+32]
        existing=resume.load_chunk(a.out,off,group)
        if existing:
            result+=existing['predictions'];timings.append(existing['timing']);continue
        # No gold or alias enters this API. Fresh representations for each call.
        pp,aa,tt=system.run([r['context'] for r in group],[r['completion'] for r in group],[task+':'+r['source_id'] for r in group])
        batch_rows=[dict(source_id=r['source_id'],contextual=o,index_audit=x,match=score(task,o['answer'],r)) for r,o,x in zip(group,pp,aa)]
        tt=dict(n=len(group),**tt);resume.save_chunk(a.out,off,group,batch_rows,tt)
        result+=batch_rows;timings.append(tt);print('ONLINE',task,min(off+32,len(rows)),len(rows),flush=True)
    path=a.out/'predictions.jsonl';path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
    save(a.out/'timings.json',timings)
    save(a.out/'completed.json',dict(passed=True,**rescore(task,result,rows),protocol='evidence20b_32_v1',method='colmlm_online',cache_rollback_policy='compact_sliding_attention_v1',
        checkpoint=str(a.checkpoint),checkpoint_config_sha256=sha(a.checkpoint/'config.json'),tokenizer_sha256=sha(a.checkpoint/'tokenizer.json'),
        input_sha256=sha(a.data or ROOT/task/'data/evaluation.json.gz'),predictions_sha256=sha(path),batch=32,dtype='bfloat16',greedy=True,use_cache=True,max_content_tokens=MAX_ANSWER_TOKENS,
        index_scope='per_question_supplied_context',context_cache=False,prompt_policy=GOLDEN_PROMPT_POLICY,context_usage='generation_and_index',
        retrieval_policy=dict(retrieval_top_k=1,similarity_threshold=0.7,max_retrievals=None,version='top1_cosine07_unlimited_v1',fallback='native rollback and ordinary greedy generation',raw_budget='remaining 4096-token window'),seconds_per_query=sum(t['seconds'] for t in timings)/len(rows),
        timing_scope='Online context annotation, encoding, index build, retrieval, fact injection and generation; resident loading and preflight excluded.'))
