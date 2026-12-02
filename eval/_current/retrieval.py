"""Portable reader for the existing FAISS + SQLite + float16 shard layout."""
import argparse,json,sqlite3
from pathlib import Path
from suite import read,save,sha,data

class FullIndex:
    def __init__(self,manifest,checkpoint=None):
        import faiss
        self.path=Path(manifest).resolve();self.root=self.path.parent;self.meta=read(self.path)
        if checkpoint is not None:
            assert self.meta['checkpoint_config_sha256']==sha(Path(checkpoint)/'config.json')
            assert self.meta['tokenizer_sha256']==sha(Path(checkpoint)/'tokenizer.json')
            assert self.meta['weights_sha256'],'Index must identify the trained encoder weights'
            for name,h in self.meta['weights_sha256'].items():assert sha(Path(checkpoint)/name)==h
        self.index=faiss.read_index(str(self.resolve(self.meta['faiss'])))
        self.index.nprobe=self.meta['nprobe'];faiss.omp_set_num_threads(8)
        self.dbs={};self.vectors={};self.calls=[]
    def resolve(self,p):return self.root/Path(p)
    def hits(self,vector,k):
        import numpy as np,faiss
        q=np.asarray(vector,dtype='float32').reshape(1,self.meta['dim']).copy();faiss.normalize_L2(q)
        _,ids=self.index.search(q,self.meta['candidates']);scored=[]
        for fid in ids[0]:
            if fid<0:continue
            part,local=divmod(int(fid),self.meta.get('id_stride',10**9));spec=self.meta['parts'][str(part)]
            if part not in self.dbs:
                self.dbs[part]=sqlite3.connect('file:'+str(self.resolve(spec['database']))+'?mode=ro',uri=True)
                self.vectors[part]=np.memmap(self.resolve(spec['vectors']),dtype='float16',mode='r',shape=(spec['count'],self.meta['dim']))
            v=np.asarray(self.vectors[part][local],dtype='float32');v/=max(float(np.linalg.norm(v)),1e-12)
            scored.append((float(v@q[0]),part,local))
        out=[]
        for score,part,local in sorted(scored,reverse=True)[:k]:
            r=self.dbs[part].execute('SELECT id,value,metadata FROM entries WHERE local_id=?',(local,)).fetchone();assert r
            out.append(dict(id=r[0],text=r[1],metadata=json.loads(r[2]),score=score))
        return out
    def search(self,vector,top_k=1,similarity_threshold=None):
        from lmlm.index.core import SearchResult
        hits=[h for h in self.hits(vector,top_k) if similarity_threshold is None or h['score']>=similarity_threshold]
        self.calls.append(hits)
        return [SearchResult(id=h['id'],text_value=h['text'],metadata=h['metadata'],score=h['score']) for h in hits]

def prepare(task):
    p=argparse.ArgumentParser(description='Retrieve Top-3 Wikipedia passages using the original question, never labels.')
    p.add_argument('--data',type=Path,required=True);p.add_argument('--encoder',type=Path,required=True)
    p.add_argument('--index-manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();assert not a.out.exists()
    import torch
    from transformers import AutoTokenizer,AutoModel
    index=FullIndex(a.index_manifest,a.encoder);assert index.meta['candidates']==256
    tok=AutoTokenizer.from_pretrained(a.encoder,padding_side='left',local_files_only=True)
    model=AutoModel.from_pretrained(a.encoder,torch_dtype=torch.bfloat16,attn_implementation='sdpa',local_files_only=True).cuda().eval()
    rows=data(task,a.data);audit=[]
    for r in rows:
        before={k:v for k,v in r.items() if k!='context'}
        query='Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:'+r['question']
        x=tok([query],padding=True,truncation=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            v=model(**x,use_cache=False).last_hidden_state[:,-1,:].float();v=torch.nn.functional.normalize(v,p=2,dim=1).cpu().numpy()
        hits=index.hits(v,3);assert len(hits)==3;r['context']='\n\n'.join(h['text'] for h in hits)
        assert {k:v for k,v in r.items() if k!='context'}==before
        # Golden triples are invalid for newly retrieved contexts.
        r.pop('triples',None);r.pop('fallback_to_raw',None)
        audit.append(dict(source_id=r['source_id'],hits=hits))
    save(a.out/'evaluation.json',rows);save(a.out/'retrieval.json',audit)
    save(a.out/'READY.json',dict(passed=True,n=len(rows),input_sha256=sha(a.data),index_manifest_sha256=sha(a.index_manifest),labels_used=False,needs_fcp_extraction=True,needs_kllm_anonymization=True))
