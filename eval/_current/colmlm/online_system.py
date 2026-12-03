from answer_budget import MAX_ANSWER_TOKENS
"""Official span annotator + official retriever encoding + isolated Flat indexes."""
import time
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import GenerationConfig
from annotation.annotate.mlm_annotator import MLMAnnotator
from annotation.annotate.llm_interface import Prompt
from lmlm.colmlm.checkpoint import load_retriever_checkpoint
from lmlm.generate import RetrievalConfig
from lmlm.index.embed import extract_retriever_embeddings
from lmlm.index.core import DenseIndex,IndexConfig,IndexEntry
from inference import System,BoundedGenerator
from audited_batch import BatchSystem
from protocol import text_sha,golden_prompts,GOLDEN_PROMPT_POLICY
import os

class OnlineAnnotator(MLMAnnotator):
    def _create_inference_dataloader(self,texts,pin_memory):
        # Keep official sorting/tokenization, avoid spawning eight workers per request.
        loader,n=super()._create_inference_dataloader(texts,pin_memory)
        return DataLoader(loader.dataset,batch_size=loader.batch_size,
            collate_fn=loader.collate_fn,num_workers=0,pin_memory=pin_memory),n

class QuestionIndex:
    def __init__(self,entries,identity,dim):
        self.identity=identity;self.calls=[];self.n=len(entries)
        assert all(e.metadata['sample_id']==identity for e in entries)
        self.index=DenseIndex(IndexConfig(dim=dim,use_gpu=False,normalize=True))
        if entries:
            self.index.build([IndexEntry(id=e.id,vector=e.vector,text_value=e.fact_span,
                metadata=dict(e.metadata,question_index_id=identity)) for e in entries])
    def search(self,vector,top_k=1,similarity_threshold=None):
        hits=self.index.search(np.asarray(vector,dtype=np.float32),top_k,similarity_threshold)[0] if self.n else []
        assert all(h.metadata['question_index_id']==self.identity for h in hits)
        self.calls.append([dict(id=h.id,value=h.text_value,score=h.score,metadata=h.metadata) for h in hits])
        return hits

class OnlineSystem:
    def __init__(self,checkpoint):
        torch.set_num_threads(1);torch.manual_seed(42)
        self.loaded=load_retriever_checkpoint(str(checkpoint),torch_dtype=torch.bfloat16,
            device='cuda',attn_implementation='flash_attention_2')
        self.loaded.model.config.use_cache=True
        self.annotator=OnlineAnnotator(os.environ['COLMLM_ANNOTATOR_MODEL'],
            max_seq_length=4096,batch_size=32,device='cuda')
        self.native=System.__new__(System)
        self.native.tok=self.loaded.tokenizer
        self.native.index=QuestionIndex([], 'empty',self.loaded.model.config.hidden_size)
        self.native.gen=BoundedGenerator(model=self.loaded.model,tokenizer=self.loaded.tokenizer,
            index=self.native.index,generation_config=GenerationConfig(do_sample=False,max_new_tokens=4096,
            pad_token_id=self.loaded.tokenizer.pad_token_id,eos_token_id=self.loaded.tokenizer.eos_token_id,use_cache=True),
            retrieval_config=RetrievalConfig(retrieval_top_k=1,similarity_threshold=0.7,max_retrievals=None),max_content_tokens=MAX_ANSWER_TOKENS)
        self.batched=BatchSystem(self.native)

    def prepare_indexes(self,contexts,identities):
        assert len(contexts)==len(identities)==len(set(identities))
        assert all(self.annotator.count_tokens(c)<=4096 for c in contexts),'No silent annotation truncation'
        start=time.perf_counter()
        responses=self.annotator.annotate_batch([Prompt(prompt=c,id=i) for c,i in zip(contexts,identities)])
        torch.cuda.synchronize();annotation_s=time.perf_counter()-start
        annotated=[responses[i].text for i in identities]
        start=time.perf_counter()
        self.loaded.model.config.use_cache=False
        try:
            entries=extract_retriever_embeddings(identities,annotated,self.loaded,4096,8,0)
        finally:self.loaded.model.config.use_cache=True
        torch.cuda.synchronize();encoding_s=time.perf_counter()-start
        start=time.perf_counter();groups=defaultdict(list)
        for entry in entries:
            assert entry.metadata['sample_id'] in identities
            groups[entry.metadata['sample_id']].append(entry)
        indexes=[QuestionIndex(groups[i],i,self.loaded.model.config.hidden_size) for i in identities]
        build_s=time.perf_counter()-start
        audit=[dict(index_id=i,context_sha256=text_sha(c),annotated_text=a,facts=len(groups[i]))
               for i,c,a in zip(identities,contexts,annotated)]
        return indexes,audit,dict(annotation_seconds=annotation_s,encoding_seconds=encoding_s,index_build_seconds=build_s)

    def run(self,contexts,completions,identities):
        # Only raw context and completion cross this API. No answers or aliases.
        assert len(contexts)==len(completions)==len(identities)
        torch.cuda.synchronize();start=time.perf_counter()
        indexes,audit,times=self.prepare_indexes(contexts,identities)
        prompts=golden_prompts(contexts,completions)
        t=time.perf_counter();answers=self.batched.generate(prompts,indexes=indexes)
        torch.cuda.synchronize();times['retrieval_injection_generation_seconds']=time.perf_counter()-t
        times['seconds']=time.perf_counter()-start
        for index,a in zip(indexes,answers):
            assert all(h['metadata']['question_index_id']==index.identity for h in a['retrieved'])
        for item,prompt in zip(audit,prompts):
            item.update(prompt_policy=GOLDEN_PROMPT_POLICY,generation_prompt_sha256=text_sha(prompt),context_usage='generation_and_index')
        return answers,audit,times
