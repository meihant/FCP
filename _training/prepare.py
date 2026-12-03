"""Restore document identity, align annotations, split each representation identically, then BFD pack."""
import argparse
import bisect
import contextlib
import gzip
import heapq
import itertools
import pickle
import random
import sys
import time
from collections import deque
from config import *
from protocol import *

def rows(path):
    with gzip.open(path, 'rt') as f:
        for line in f: yield json.loads(line)

def source_rows(index, tok, methods=METHODS):
    base = ROOT / 'archive/datasets'
    def merged(method, parts, total):
        streams = [rows(base / f'{method}-20B/data/train-{index*parts+i:05d}-of-{total:05d}.jsonl.gz') for i in range(parts)]
        return iter(heapq.merge(*streams, key=lambda r: r['source_row']))
    col = merged('Co-LMLM', 8, 784) if 'colmlm' in methods else iter(())
    kllm = merged('KLLM', 4, 392) if 'kllm' in methods else iter(())
    c, k = next(col, None), next(kllm, None)
    for j, f in enumerate(rows(base / f'FCP-20B/readable/data/train-{index:05d}.jsonl.gz')):
        assert (f['source_shard'], f['source_row']) == (index, j)
        original = f['original_text']
        if 'kllm' in methods:
            assert k and (k['source_shard'], k['source_row']) == (index, j) and k['original_text'] == original
        annotated = None
        if c and c['source_row'] == j:
            assert c['source_shard'] == index and c['text'] == original
            annotated = c['annotated_text']; c = next(col, None)
        else:
            assert c is None or c['source_row'] > j
        marker = '<|im_end|>\n<|im_start|>assistant\n'
        assert marker in f['text'], 'Archived FCP prefix was truncated'
        prefix = f['text'].split(marker, 1)[0]
        assert 'Factual triples:\n' in prefix
        facts = prefix.split('Factual triples:\n', 1)[1]
        yield dict(source_row=j, original=original, facts=facts, annotated=annotated,
                   anonymized=k['text'] if k else None, source_tokens=len(tok.encode(original.strip(), add_special_tokens=False)))
        k = next(kllm, None)

def raw_documents(index):
    import pyarrow.parquet as pq
    inventory = ROOT / 'raw_READY.json'
    if not inventory.exists(): inventory = ROOT / 'raw_progress.json'
    spec = read(inventory)
    lo, hi = index*200000, (index+1)*200000
    assert spec['rows'] >= hi
    for item in spec['files']:
        if item['end'] <= lo or item['start'] >= hi: continue
        pf = pq.ParquetFile(item['path']); offset = item['start']
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if offset+n > lo and offset < hi:
                tab = pf.read_row_group(rg, columns=['text', 'id'], use_threads=False)
                for j, row in enumerate(tab.slice(max(0, lo-offset), min(n, hi-offset)-max(0, lo-offset)).to_pylist(), max(lo, offset)):
                    if norm(row['text']):
                        yield dict(doc_id=row['id'], raw_row=j, text=row['text'].strip(), normalized=norm(row['text']))
            offset += n

def documents(index, source, audit):
    """Join only proven contiguous source intervals; never invent missing text.

    Some archived extractions omitted a chunk or a document tail. Such selected
    intervals retain their verified document identity but do not receive an end
    token unless they actually reach the raw document's final character.
    """
    raw=iter(raw_documents(index));buffer=deque();pending=[];start=cursor=0;combined=''
    def fill():
        while len(buffer)<64:
            r=next(raw,None)
            if r is None:break
            buffer.append(r)
    def interval():
        d=dict(buffer[0]);bounds=char_boundaries(d['text'])
        d['text']=''.join(d['text'][bounds[a]:bounds[b]] for r in pending for a,b in r['_raw_ranges'])
        d['normalized']=norm(d['text']);d['original_start']=start;d['original_end']=cursor
        normalized_boundary_map(combined,d['normalized'])
        return d
    def locate(s,d,offset=0):
        return locate_source(s,d['normalized'],offset)
    fill()
    for row in source:
        s=norm(row['original'])
        pos=locate(s,buffer[0],cursor) if buffer else None
        if pos is None:
            candidates=[(i,locate(s,d)) for i,d in enumerate(buffer) if i>0]
            candidates=[(i,p) for i,p in candidates if p is not None]
            assert candidates,('unmapped source chunk',index,row['source_row'],s[:160])
            if pending:
                audit['incomplete_source_fragments']+=1
                yield interval(),pending,False
                pending=[];combined=''
            chosen,pos=candidates[0]
            for _ in range(chosen):buffer.popleft()
            start=cursor=0
        if pending and pos[0]!=cursor:
            audit['incomplete_source_fragments']+=1
            yield interval(),pending,False
            pending=[];combined=''
        if not pending:start=pos[0]
        row['_raw_ranges']=pos[2]
        if len(pos[2])>1:audit['source_internal_gap_rows']=audit.get('source_internal_gap_rows',0)+1
        pending.append(row);combined+=s;cursor=pos[1]
        if cursor==len(buffer[0]['normalized']):
            doc=interval()
            audit['complete_documents']+=int(start==0)
            audit['verified_document_ends']+=1
            yield doc,pending,True
            buffer.popleft();pending=[];combined='';start=cursor=0;fill()
    if pending:
        audit['budget_partial_documents']+=1
        yield interval(),pending,False

def restore_units(doc, units):
    joined=''.join(norm(r['original']) for r in units)
    mapping=normalized_boundary_map(joined,doc['normalized'])
    bounds=char_boundaries(doc['text']); offset=0
    for r in units:
        end=offset+len(norm(r['original']))
        r['text']=doc['text'][bounds[mapping[offset]]:bounds[mapping[end]]]
        assert r['text'].strip(), ('empty restored chunk',r['source_row'])
        offset=end
    assert ''.join(r['text'] for r in units)==doc['text']

def plain_sample(ids, prefix=0):
    labels=[-100]*prefix+ids[prefix:]
    labels[0]=-100
    return dict(input_ids=ids,labels=labels,fact_start_label_mask=[0]*len(ids),
                answer_content_mask=[0]*len(ids),rest_mask=[int(x!=-100) for x in labels],
                fact_positions=[],fact_to_question_idx=[],question_input_ids=[],
                question_attention_masks=[],question_fact_q_positions=[])

def render(units, tok, ending, method):
    """Only the representation differs; all methods use split_units and BFD."""
    suffix=[tok.convert_tokens_to_ids('<end>')] if ending else []
    if method in ('vanilla','fcp'):
        body=tok.encode(''.join(r['text'] for r in units),add_special_tokens=False)
        prefix=[]
        if method=='fcp':
            from fcp_format import prompt
            facts='\n'.join(r['facts'] for r in units)  # NO deduplication
            prefix=tok.encode(prompt(facts),add_special_tokens=False)
        s=plain_sample(prefix+body+suffix,len(prefix))
    elif method=='kllm':
        anonymous=''.join(r['kllm_text'] for r in units)
        s=plain_sample(tok.encode(anonymous,add_special_tokens=False)+suffix)
    else:
        assert method=='colmlm'
        from lmlm.colmlm.tokenizer_utils import tokenize_sample
        annotated=''.join(r['col_text'] for r in units)
        old_eos=tok.eos_token;tok.eos_token=None
        try:
            sample=tokenize_sample(annotated,'',tok,tok.convert_tokens_to_ids('<FACT>'),
                tok.convert_tokens_to_ids('</FACT>'),tok.convert_tokens_to_ids('<FACT-q>'),
                max_seq_length=10_000_000,max_question_length=128)
        finally:tok.eos_token=old_eos
        s={k:list(getattr(sample,k)) for k in ['input_ids','labels','fact_start_label_mask','answer_content_mask','rest_mask','fact_positions']}
        s['question_input_ids']=[];s['question_attention_masks']=[];s['question_fact_q_positions']=[];s['fact_to_question_idx']=[]
        for i,q in enumerate(sample.question_input_ids):
            s['fact_to_question_idx'].append(len(s['question_input_ids']) if q else -1)
            if q:
                s['question_input_ids'].append(q);s['question_attention_masks'].append(sample.question_attention_masks[i]);s['question_fact_q_positions'].append(sample.question_fact_q_positions[i])
        s['input_ids']+=suffix;s['labels']+=suffix
        for k in ['fact_start_label_mask','answer_content_mask']:s[k]+=[0]*len(suffix)
        s['rest_mask']+=[1]*len(suffix);s['labels'][0]=-100;s['rest_mask'][0]=0
    assert len(s['input_ids'])==len(s['labels']) and any(x!=-100 for x in s['labels'][1:]),method
    assert s['input_ids'].count(tok.convert_tokens_to_ids('<end>'))==int(ending),method
    return s

def pack_samples(samples):
    fields=['input_ids','labels','fact_start_label_mask','answer_content_mask','rest_mask']
    for members in bfd([len(s['input_ids']) for s in samples],WINDOW):
        out={k:[] for k in fields+['seq_lengths','fact_positions','fact_to_question_idx','question_input_ids','question_attention_masks','question_fact_q_positions','question_seq_lengths']}
        out.update(_source_rows=0,_source_tokens=0,_training_tokens=0,_ends=0,_fragments=[])
        qcount=qoffset=offset=0
        for i in members:
            s=samples[i];n=len(s['input_ids']);assert s['labels'][0]==-100
            for k in fields:out[k].extend(s[k])
            out['seq_lengths'].append(n)
            out['fact_positions'].extend(p+offset for p in s['fact_positions'])
            out['fact_to_question_idx'].extend(p+qcount if p>=0 else -1 for p in s['fact_to_question_idx'])
            for q,p in zip(s['question_input_ids'],s['question_fact_q_positions']):
                out['question_input_ids'].extend(q);out['question_seq_lengths'].append(len(q));out['question_fact_q_positions'].append(p+qoffset);qoffset+=len(q)
            qcount+=len(s['question_input_ids']);offset+=n
            for k in ['_source_rows','_source_tokens','_ends']:out[k]+=s[k]
            out['_fragments'].append(s['_fragment'])
        out['_training_tokens']=offset
        assert offset<=WINDOW and sum(out['seq_lengths'])==offset
        yield out

def shard_root(index,limit=0,method=None):
    root=ROOT/('pilot' if limit else 'prepared')
    if method:root=root/method
    return root/f'{index:03d}'

def prepare(index,limit=0,method=None):
    methods=(method,) if method else METHODS
    started=time.monotonic()
    started_code=data_signature()
    from transformers import AutoTokenizer
    from restore import shard
    shard(index,methods)
    tok=AutoTokenizer.from_pretrained(ROOT/'tokenizer',local_files_only=True)
    native=AutoTokenizer.from_pretrained(ROOT/'native',local_files_only=True)
    budget=read(ROOT/'archive/datasets/FCP-20B/source2b/source_READY.json')
    sm=budget['shards'][index];bounds=[s['end_row'] for s in budget['segments']]
    root=shard_root(index,limit,method);root.mkdir(parents=True,exist_ok=True)
    if (root/'READY.json').exists():
        old=read(root/'READY.json')
        if limit and old['code']!=data_signature():
            (root/'READY.json').replace(root/'READY.previous.json')
        else:
            assert old['code']==data_signature();return
    audit=dict(complete_documents=0,budget_partial_documents=0,raw_documents_without_source=0,
               source_rows=0,source_tokens=0,colmlm_plain_fallback_rows=0,fragments_by_method={m:0 for m in methods},split_documents_by_method={m:0 for m in methods},
               incomplete_source_fragments=0,verified_document_ends=0)
    buffers={m:[] for m in methods};chunks={m:[] for m in methods};segment=None
    buffered_docs=flush_index=0
    buffered_ids=set()
    with contextlib.ExitStack() as stack:
        files={m:stack.enter_context((root/(m+'.pkl.partial')).open('wb')) for m in methods}
        proof=stack.enter_context(gzip.open(root/'documents.jsonl.gz','wt',compresslevel=1))
        def flush():
            nonlocal buffered_docs,flush_index
            if not buffered_docs:return
            # Bound length sorting to 1000 ORIGINAL documents. Shuffle the
            # documents and output bins, so short residual packs do not form a
            # predictable suffix in each buffer or at the end of the corpus.
            order=list(dict.fromkeys(s['_fragment']['raw_row'] for s in buffers[methods[0]]))
            rng=random.Random(C['seed']+index*1_000_003+flush_index)
            rng.shuffle(order);positions={d:i for i,d in enumerate(order)}
            for m in methods:
                if not buffers[m]:continue
                buffers[m].sort(key=lambda s:positions[s['_fragment']['raw_row']])
                packs=list(pack_samples(buffers[m]));rng.shuffle(packs)
                pos=files[m].tell();pickle.dump(packs,files[m],protocol=5)
                chunks[m].append(dict(path=str(root/(m+'.pkl')),offset=pos,packs=len(packs),segment=segment,
                    records=sum(r['_source_rows'] for r in packs),source_tokens=sum(r['_source_tokens'] for r in packs),
                    training_tokens=sum(r['_training_tokens'] for r in packs),ends=sum(r['_ends'] for r in packs)))
                buffers[m].clear()
            buffered_docs=0;buffered_ids.clear();flush_index+=1
        selected_rows=itertools.islice(source_rows(index,native,methods),min(sm['rows'],budget['rows']-sm['start_row']))
        for doc,units,end in documents(index,selected_rows,audit):
            if doc['raw_row'] not in buffered_ids and len(buffered_ids)==1000:flush()
            current=bisect.bisect_right(bounds,sm['start_row']+units[0]['source_row'])
            if segment is not None and current!=segment:flush()
            segment=current;restore_units(doc,units)
            for r in units:
                if 'colmlm' in methods:r['col_text']=restore_colmlm(r['original'],r['annotated'],r['text'],audit) if r['annotated'] is not None else r['text']
                if 'colmlm' in methods:audit['colmlm_plain_fallback_rows']+=int(r['annotated'] is None)
                if 'kllm' in methods:r['kllm_text']=restore_kllm(r['original'],r['anonymized'],r['text'])
            parts={m:[] for m in methods}
            for m in methods:
                for encoded,group,terminal in split_units(units,lambda g,e:render(g,tok,e,m),WINDOW,end):
                    fragment=dict(doc_id=doc['doc_id'],raw_row=doc['raw_row'],source_shard=index,
                        source_rows=[r['source_row'] for r in group],document_end=terminal,
                        triples_sha256=hashlib.sha256('\n'.join(r['facts'] for r in group).encode()).hexdigest(),
                        text_sha256=hashlib.sha256(''.join(r['text'] for r in group).encode()).hexdigest())
                    parts[m].append(fragment)
                    encoded.update(_source_rows=len(group),_source_tokens=sum(r['source_tokens'] for r in group),_ends=int(terminal),_fragment=fragment)
                    buffers[m].append(encoded)
                assert sum(p['document_end'] for p in parts[m])==int(end),m
                assert [i for p in parts[m] for i in p['source_rows']]==[r['source_row'] for r in units],m
                audit['fragments_by_method'][m]+=len(parts[m])
                audit['split_documents_by_method'][m]+=int(len(parts[m])>1)
            audit['source_rows']+=len(units);audit['source_tokens']+=sum(r['source_tokens'] for r in units)
            buffered_ids.add(doc['raw_row']);buffered_docs=len(buffered_ids)
            proof.write(json.dumps(dict(doc_id=doc['doc_id'],parts=parts),ensure_ascii=False)+'\n')
            if audit['source_rows']%10000<len(units):print('PREPARING',index,audit,flush=True)
            if limit and audit['source_rows']>=limit:break
        flush()
    for m in methods:(root/(m+'.pkl.partial')).replace(root/(m+'.pkl'))
    for m in methods:
        assert sum(c['ends'] for c in chunks[m])==audit['verified_document_ends'],m
    if not limit:assert audit['source_rows']==min(sm['rows'],budget['rows']-sm['start_row'])
    assert data_signature()==started_code,'Preprocessing code changed during the run'
    save(root/'READY.json',dict(passed=True,index=index,pilot=bool(limit),audit=audit,chunks=chunks,
         code=started_code,seconds=time.monotonic()-started,tokenizer=tokenizer_identity(),files={m:sha(root/(m+'.pkl')) for m in methods}))
    print('PREPARED',index,audit,flush=True)

def finalize(method=None):
    methods=(method,) if method else METHODS
    budget=read(ROOT/'archive/datasets/FCP-20B/source2b/source_READY.json')
    reports=[read(shard_root(s['shard'],0,method)/'READY.json') for s in budget['shards'] if s['start_row']<budget['rows']]
    for r in reports:
        assert r['passed'] and r['code']==data_signature()
        for m in methods:assert sha(shard_root(r['index'],0,method)/(m+'.pkl'))==r['files'][m]
    assert sum(r['audit']['source_rows'] for r in reports)==budget['rows']
    for m in methods:
        chunks=[c for r in reports for c in r['chunks'][m]];segments=[];step=0
        for i in range(10):
            selected=[c for c in chunks if c['segment']==i];n=sum(c['packs'] for c in selected)
            nsteps=len(step_ranges(n));segments.append(dict(segment=i,packs=n,start_step=step,end_step=step+nsteps,
              chunks=selected,records=sum(c['records'] for c in selected),source_tokens=sum(c['source_tokens'] for c in selected),
              training_tokens=sum(c['training_tokens'] for c in selected),ends=sum(c['ends'] for c in selected)))
            step+=nsteps
        save(ROOT/m/'READY.json',dict(passed=True,method=m,code=data_signature(),segments=segments,total_steps=step,records=budget['rows'],hyperparameters=C,tokenizer=tokenizer_identity(),reusable_model_sizes=['135M','360M','1.7B']))
    save(ROOT/(f'{method}_DATA_READY.json' if method else 'DATA_READY.json'),dict(passed=True,code=data_signature(),rows=budget['rows'],audits=[r['audit'] for r in reports]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shard',type=int,default=int(os.environ.get('SLURM_ARRAY_TASK_ID','0')))
    p.add_argument('--limit',type=int,default=0);p.add_argument('--finalize',action='store_true');p.add_argument('--method',choices=METHODS);a=p.parse_args()
    finalize(a.method) if a.finalize else prepare(a.shard,a.limit,a.method)
