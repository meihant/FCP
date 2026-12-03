"""Shared raw-to-benchmark transformations; labels never enter model requests."""
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import sys
from _data import ROOT,FIELDS,read,save,sha,write_bundle
from _rewrite import SYSTEM as REWRITE_SYSTEM,request as rewrite_request,parse as parse_rewrite
from _review_prompts import SYSTEM as REVIEW_SYSTEM,AUDIT
from _client import Client


def build(args, smoke=False):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    evidence_tok=Tokenizer.from_file(str(args.evidence_tokenizer));evidence_tok.no_truncation();evidence_tok.no_padding()
    prompt_tok=AutoTokenizer.from_pretrained(args.rewrite_tokenizer)
    client=Client(args.rewrite_url,args.rewrite_model,args.rewrite_revision,args.out/'requests/qwen')
    reviewer=Client(args.review_url,args.review_model,args.review_revision,args.out/'requests/deepseek',768) if args.review_url else None
    sys.path.insert(0,str(ROOT/'_runtime'))
    from scoring import score
    from seal_scoring import score as seal_score
    def count(text):return len(evidence_tok.encode(text,add_special_tokens=False).ids)
    def fits(system,instruction,payload):
        messages=[dict(role='system',content=system),dict(role='user',content=instruction+'\n'+json.dumps(payload,ensure_ascii=False))]
        return len(prompt_tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False))+1536<=32768
    def summarize(task,row):
        prompts=importlib.import_module('summary_prompts_'+task)
        docs=row.get('documents',[])
        if not docs:return None,dict(reason='missing_gold_documents')
        payload=dict(question=row['question'],documents=docs)
        if fits(prompts.SYSTEM,prompts.SUMMARIZE,payload):
            summary=client.infer(prompts.SYSTEM,prompts.SUMMARIZE,payload)
        else:
            pieces=[]
            for document in docs:
                text=document['text'];offsets=prompt_tok(text,add_special_tokens=False,return_offsets_mapping=True)['offset_mapping']
                covered=0
                for start in range(0,len(offsets),11872):
                    end=min(start+12000,len(offsets));left=0 if start==0 else offsets[start][0];right=len(text) if end==len(offsets) else offsets[end][0]
                    if left>covered:raise ValueError('Gap in document coverage')
                    covered=right
                    fragment=dict(document,text=text[left:right],char_start=left,char_end=right)
                    payload=dict(question=row['question'],documents=[fragment])
                    if not fits(prompts.SYSTEM,prompts.MAP,payload):raise ValueError('Fragment exceeds model window')
                    result=client.infer(prompts.SYSTEM,prompts.MAP,payload)
                    pieces.append(dict(summary=result['summary'],sufficient=result.get('sufficient',False)))
                    if end==len(offsets):break
                if text and covered!=len(text):raise ValueError('Incomplete document coverage')
            payload=dict(question=row['question'],documents=pieces)
            if not fits(prompts.SYSTEM,prompts.REDUCE,payload):return None,dict(reason='reduce_overflow')
            summary=client.infer(prompts.SYSTEM,prompts.REDUCE,payload)
        text=summary['summary']
        if count(text)>512:
            summary=client.infer(prompts.SYSTEM,prompts.SUMMARIZE+'\nShorten to at most 170 English words without dropping question constraints.',dict(question=row['question'],evidence=text))
            text=summary['summary']
        answer=client.infer(prompts.SYSTEM,prompts.VERIFY,dict(question=row['question'],evidence=text))['answer']
        # Reference labels are used only after the blind answer request finishes.
        ref=dict(target=row['answer'],answers=[row['answer']]+row['alias'],required_alias_groups=row['required_alias_groups'])
        matched=(seal_score if task=='sealqa' else score)(answer,ref)['correct']
        accepted=bool(text.strip() and 0<count(text)<=512 and matched)
        return (text if accepted else None),dict(reason='selected' if accepted else 'summary_length_or_blind_answer_mismatch',
             evidence_tokens=count(text),blind_answer=answer,blind_answer_match=matched)
    def transform(task,row):
        row=dict(row);audit=dict(id=row['id'],selected=False)
        if task in ('triviaqa','sealqa'):
            evidence,detail=summarize(task,row);audit.update(detail)
            if evidence is None:return None,audit
            row['evidence']=evidence
        if not row.get('completion'):
            mode=row.get('mode','query')
            boolean=row['answer'].casefold() in ('yes','no')
            if boolean:
                result=client.infer(REWRITE_SYSTEM,'Rewrite only the question as an answer-final Boolean clause ending in "(yes or no):". Do not choose yes or no. Return {"completion":"..."}.',dict(question=row['question']))
                prefix=result['completion']
                if not prefix.endswith('(yes or no):'):raise ValueError('Lost Boolean answer slot')
            else:
                result=client.infer(REWRITE_SYSTEM,rewrite_request(dict(mode=mode,question=row['question'])),{})
                parsed=parse_rewrite(json.dumps(result),mode,row['question'])
                prefix=parsed['query_completion'] if mode=='pair' else parsed['completion']
                if mode=='pair':row['evidence']=parsed['context_completion'].rstrip()+' '+row['answer']+'.'
            row['completion']=prefix
        if reviewer:
            result=reviewer.infer(REVIEW_SYSTEM,AUDIT,dict(original_question=row['question'],current_prefix=row['completion'],
                                  mode=row.get('mode','boolean' if row['answer'].casefold() in ('yes','no') else 'query')))
            if result['decision']=='review':raise ValueError('Unresolved completion review: '+row['id'])
            if result['decision']=='keep' and result['completion']!=row['completion']:raise ValueError('Keep must be verbatim')
            if result['decision'] not in ('keep','rewrite'):raise ValueError('Invalid review decision')
            prefix=result['completion']
            if row['completion'].endswith('(yes or no):') and not prefix.endswith('(yes or no):'):
                raise ValueError('Review lost Boolean answer slot')
            if not isinstance(prefix,str) or not prefix.strip() or '\n' in prefix:raise ValueError('Invalid reviewed prefix')
            row['completion']=prefix
        # Original evidence is kept whole or excluded, never truncated.
        length=count(row['evidence']);audit.update(evidence_tokens=length)
        if not 0<length<=512:return None,dict(audit,reason='evidence_empty_or_over_512')
        out={k:row[k] for k in FIELDS}
        return out,dict(audit,selected=True,reason='selected')
    datasets={};versions={};provenance={}
    for task in args.datasets:
        source=args.source_dir/task/'source.json';meta=read(args.source_dir/task/'SOURCE.json')
        if sha(source)!=meta['sha256']:raise ValueError('Source checksum changed')
        if meta['smoke'] and not smoke:raise ValueError('A limited source cannot produce a full benchmark')
        rows=read(source)
        if smoke:rows=rows[:min(32,len(rows))]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results=list(pool.map(lambda r:transform(task,r),rows))
        selected=[r for r,a in results if r is not None]
        save(args.out/'audit'/(task+'.json'),[a for r,a in results])
        if not selected:raise ValueError('No selected rows for '+task)
        datasets[task]=selected;versions[task]='deepseek_single_round_v1' if reviewer else 'qwen_question_only_rebuild_v1'
        provenance[task]=dict(source=meta,kept=len(selected),excluded=len(rows)-len(selected),summary=task in ('triviaqa','sealqa'),
                             evidence_limit=512,tokenizer_sha256=sha(args.evidence_tokenizer),source_sha256=sha(source))
    provenance.update(rewrite_model=args.rewrite_model,rewrite_revision=args.rewrite_revision,
                      review_model=args.review_model if reviewer else None,review_revision=args.review_revision if reviewer else None,
                      review_rounds=1 if reviewer else 0,labels_in_model_requests=False,smoke=smoke,
                      note='A fresh raw rebuild is a new version; its population is not asserted identical to historical releases.')
    return write_bundle(args.out,datasets,versions,provenance)
