"""Dataset adapters. Hub revisions and all selection decisions are recorded."""
import json
from pathlib import Path
import urllib.request
from _data import save,sha
from _counterfact import stems

SOURCES = {
 'nq':('facebook/kilt_tasks','nq','validation'),
 'triviaqa':('mandarjoshi/trivia_qa','rc.wikipedia','validation'),
 'squad':('rajpurkar/squad',None,'validation'),
 'sealqa':('vtllms/sealqa','seal_hard','test'),
 'hotpotqa':('facebook/kilt_tasks','hotpotqa','validation'),
 '2wikimultihopqa':('xanhho/2WikiMultihopQA',None,'dev'),
 'nq_swap':('younanna/NQ-Swap',None,'dev'),
 'faithfulnessqa':('Laurie/faithfulness-qa-dataset','all','test'),
}
URLS = {t:'https://rome.baulab.info/data/dsets/'+f for t,f in
        [('counterfact','counterfact.json'),('zsre','zsre_mend_eval.json')]}


def row(identity,question,answer,aliases,evidence='',**extra):
    aliases=list(dict.fromkeys([answer]+list(aliases)))
    return dict(id=str(identity),question=question,answer=answer,alias=[a for a in aliases if a!=answer],
                required_alias_groups=[aliases],evidence=evidence,completion='',**extra)


def adapt(task, records, *, wiki=None, golds=None, answer_groups=None):
    for i,r in enumerate(records):
        if task in ('nq','hotpotqa'):
            aliases=list(dict.fromkeys(o['answer'] for o in r['output'] if o.get('answer')))
            if not aliases:continue
            contexts=[]
            for o in r['output']:
                parts=[]
                for p in o.get('provenance',[]):
                    paragraphs=wiki(str(p['wikipedia_id']))
                    start,end=p.get('start_paragraph_id'),p.get('end_paragraph_id')
                    if start is None or end is None or start<0 or end<start:break
                    text=' '.join(paragraphs[max(0,start-1):end]).strip()
                    if not text:break
                    parts.append(text)
                else:
                    if parts:contexts=parts;break
            if contexts:yield row(r.get('id',i),r['input'],aliases[0],aliases,'\n\n'.join(contexts))
        elif task=='squad':
            answers=list(dict.fromkeys(r['answers']['text']))
            if answers:yield row(r['id'],r['question'],answers[0],answers,r['context'])
        elif task=='triviaqa':
            a=r['answer'];pages=r.get('entity_pages') or {}
            documents=[dict(title=t,text=c) for t,c in zip(pages.get('title',[]),pages.get('wiki_context',[])) if c.strip()]
            yield row(r['question_id'],r['question'],a['value'],a.get('aliases',[]),documents=documents)
        elif task=='2wikimultihopqa':
            context=r['context'];support=r['supporting_facts']
            if isinstance(context,dict):context=list(zip(context['title'],context.get('sentences',context.get('content'))))
            titles=set(support['title'] if isinstance(support,dict) else [x[0] for x in support])
            evidence='\n\n'.join(' '.join(sentences) for title,sentences in context if title in titles)
            if evidence:yield row(r.get('_id',r.get('id',i)),r['question'],r['answer'],[],evidence)
        elif task=='counterfact':
            rewrite=r['requested_rewrite'];context,query=stems(rewrite['relation_id'],rewrite['subject'])
            target=rewrite['target_new']['str'];x=row('counterfact:'+str(i),query,target,[],context+' '+target+'.')
            x.update(completion=query,mode='original_completion');yield x
        elif task=='zsre':
            if r['alt'].strip():yield row('zsre:'+str(i),r['src'],r['alt'].strip(),[],mode='pair')
        elif task=='nq_swap':
            targets=r['substituted_answers'];originals=r['original_answers']
            target=next((a for a in targets if a.casefold() not in {x.casefold() for x in originals}),targets[0])
            yield row('nq_swap:'+str(i),r['question'],target,targets,r['substituted_context'])
        elif task=='faithfulnessqa':
            yield row('faithfulnessqa:'+str(r.get('id',i)),r['question'],r['faithful_answer'],[],r['modified_context'])
        elif task=='sealqa':
            identity='seal-hard:'+str(i).zfill(3);question=r['question']
            groups=(answer_groups or {}).get(identity)
            if groups and isinstance(groups,dict):
                if groups['question']!=question:raise ValueError('SealQA annotation/source question mismatch')
                groups=groups['required_alias_groups']
            if not groups:groups=r.get('required_alias_groups')
            if not groups:
                raise ValueError('SealQA requires existing AND-of-OR annotations via --answer-groups; do not invent aliases')
            answer=r.get('answer',r.get('answer_original'))
            if not isinstance(answer,str):raise ValueError('SealQA reference answer must be a string')
            x=row(identity,question,answer,[a for g in groups for a in g],documents=(golds or {}).get(question,[]))
            x['required_alias_groups']=groups;yield x
        else:raise ValueError(task)


def acquire(task,out,cache_dir=None,revision='main',limit=0,kilt_index=None,answer_groups=None):
    from huggingface_hub import HfApi
    out=Path(out);out.mkdir(parents=True,exist_ok=True);audit={};wiki=None;golds=None
    if task in URLS:
        url=URLS[task];path=out/'original.json'
        if not path.exists():
            with urllib.request.urlopen(url,timeout=120) as response:path.write_bytes(response.read())
        records=json.loads(path.read_text());audit.update(url=url,source_sha256=sha(path))
    else:
        from datasets import load_dataset
        repo,config,split=SOURCES[task];commit=HfApi().repo_info(repo,repo_type='dataset',revision=revision).sha
        records=load_dataset(repo,config,split=split,revision=commit,cache_dir=cache_dir,streaming=True)
        audit.update(repo_id=repo,revision=commit,config=config,split=split)
        if task=='sealqa':
            long=load_dataset(repo,'longseal',split='test',revision=commit,cache_dir=cache_dir)
            golds={r['question']:r['golds'] for r in long}
        if task in ('nq','hotpotqa'):
            from pyserini.search.lucene import LuceneSearcher
            searcher=LuceneSearcher(kilt_index) if kilt_index else LuceneSearcher.from_prebuilt_index('wikipedia-kilt-doc')
            def wiki(identity):
                document=searcher.doc(identity)
                return str(json.loads(document.raw()).get('contents','')).splitlines()[1:] if document else []
            audit['evidence_index']=kilt_index or 'wikipedia-kilt-doc'
    output=[]
    for value in adapt(task,records,wiki=wiki,golds=golds,answer_groups=answer_groups):
        output.append(value)
        if limit and len(output)>=limit:break
    save(out/'source.json',output)
    audit.update(dataset=task,n=len(output),smoke=bool(limit),adapter='factoid_qa_eval_v1',sha256=sha(out/'source.json'))
    save(out/'SOURCE.json',audit);return output,audit
