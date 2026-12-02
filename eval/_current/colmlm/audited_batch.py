from answer_budget import MAX_ANSWER_TOKENS
"""Actual batched KV-cached decoding with native Co-LMLM retrieval semantics.

Rows share model forwards, but retain independent positions, retrieval events,
injection queues and masks. The immutable native index handles each query.
"""
from collections import deque
import torch
from cache_rollback import uses_sliding_attention, initial_cache_kwargs, compact_cache

class BatchSystem:
    def __init__(self, native):
        self.native=native
        self.model=native.gen.model
        self.tok=native.tok
        self.ann=native.gen.ann_ids

    @torch.inference_mode()
    def generate(self, prompts, audit=False, indexes=None):
        if indexes is not None:assert len(indexes)==len(prompts)
        from inference import visible
        tok=self.tok;ann=self.ann;device=next(self.model.parameters()).device
        # Native results retain the calls list by reference. Start a new list,
        # rather than appending batch searches to the last native result.
        self.native.index.calls=[]
        self.audit=dict(checks=0,passed=True,max_logit_error=0.,min_query_cosine=1.,failed_checks=[],argmax_mismatches=0,all_finite=True)
        encoded=[tok.encode(p,add_special_tokens=True) for p in prompts]
        assert all(0<len(p)<=(4096-MAX_ANSWER_TOKENS) for p in encoded)
        size=len(encoded);width=max(map(len,encoded));pad=tok.pad_token_id
        if pad is None:pad=tok.eos_token_id
        ids=torch.tensor([[pad]*(width-len(p))+p for p in encoded],device=device)
        mask=torch.tensor([[0]*(width-len(p))+[1]*len(p) for p in encoded],device=device)
        position=(mask.cumsum(-1)-1).clamp_min(0)
        compact_rollback=uses_sliding_attention(self.model)
        self.audit['cache_compactions']=0
        output=self.model(input_ids=ids,attention_mask=mask,position_ids=position,use_cache=True,logits_to_keep=1,**initial_cache_kwargs(self.model))
        cache=output.past_key_values;assert cache is not None
        fed=[list(p) for p in encoded]
        def verify(output, selected, query_rows=()):
            if not audit:return
            for i in selected:
                refids=torch.tensor([fed[i]],device=device)
                ref=self.model(input_ids=refids,attention_mask=torch.ones_like(refids),
                    position_ids=torch.arange(len(fed[i]),device=device)[None,:],
                    use_cache=False,logits_to_keep=1,output_hidden_states=i in query_rows)
                actual=output.logits[i,-1].float();expected=ref.logits[0,-1].float()
                self.audit['all_finite'] &= bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
                error=float((actual-expected).abs().max())
                self.audit['max_logit_error']=max(self.audit['max_logit_error'],error)
                # BF16 batching changes reduction order. Verify the cached
                # state against an independent, unpadded full-prefix forward.
                close=bool(torch.allclose(actual,expected,rtol=.02,atol=.25))
                self.audit['passed'] &= close
                self.audit['argmax_mismatches'] += int(actual.argmax()!=expected.argmax())
                if not close:
                    delta=(actual-expected).abs();bad=delta>(.25+.02*expected.abs())
                    self.audit['failed_checks'].append(dict(row=i,prefix_length=len(fed[i]),bad_logits=int(bad.sum()),max_error=error,
                        actual_top=int(actual.argmax()),expected_top=int(expected.argmax()),
                        worst_actual=float(actual[delta.argmax()]),worst_expected=float(expected[delta.argmax()])))
                if i in query_rows:
                    cos=float(torch.nn.functional.cosine_similarity(output.hidden_states[-1][i,-1].float(),ref.hidden_states[-1][0,-1].float(),dim=0))
                    self.audit['min_query_cosine']=min(self.audit['min_query_cosine'],cos)
                    self.audit['passed'] &= cos>=.999
                self.audit['checks']+=1
        verify(output,range(size))
        raw=[[] for _ in prompts];queues=[deque() for _ in prompts]
        hits=[[] for _ in prompts];failures=[0]*size;rejected=[0]*size
        active=[True]*size;kind=['decode']*size;next_ids=[pad]*size
        before_trigger=[None]*size
        budgets=[4096-len(p) for p in encoded]
        retrieval_config=self.native.gen.retrieval_config
        fallback=[False]*size

        def choose(i,logits,forbid_trigger=False):
            if len(raw[i])>=budgets[i] or len(visible(raw[i],tok,ann))>=MAX_ANSWER_TOKENS:
                active[i]=False;return
            scores=logits.float().clone()
            if ann.question_end is not None:scores[ann.question_end]=-torch.inf
            limit=retrieval_config.max_retrievals
            if forbid_trigger or fallback[i] or (limit is not None and len(hits[i])>=limit):scores[ann.fact_start]=-torch.inf
            assert torch.isfinite(scores).any()
            token=int(scores.argmax())
            before_trigger[i]=logits.detach().clone() if token==ann.fact_start else None
            raw[i].append(token);next_ids[i]=token
            kind[i]='trigger' if token==ann.fact_start else 'decode'
            if token==tok.eos_token_id:active[i]=False

        for i in range(size):choose(i,output.logits[i,-1])
        steps=0
        while any(active):
            steps+=1;assert steps<=8192,'Unexpected retrieval loop'
            was_active=list(active);step_kind=list(kind)
            position=mask.sum(-1,keepdim=True)
            mask=torch.cat([mask,torch.tensor(was_active,device=device,dtype=mask.dtype)[:,None]],dim=1)
            ids=torch.tensor([next_ids[i] if was_active[i] else pad for i in range(size)],device=device)[:,None]
            for i in range(size):
                if was_active[i]:fed[i].append(next_ids[i])
            need_hidden=any(was_active[i] and step_kind[i]=='trigger' for i in range(size))
            output=self.model(input_ids=ids,attention_mask=mask,position_ids=position,past_key_values=cache,
                use_cache=True,logits_to_keep=1,output_hidden_states=need_hidden)
            cache=output.past_key_values
            verify(output,[i for i in range(size) if was_active[i]],
                   [i for i in range(size) if was_active[i] and step_kind[i]=='trigger'])
            rolled_back=False
            for i in range(size):
                if not was_active[i]:continue
                if step_kind[i]=='trigger':
                    vector=output.hidden_states[-1][i,-1].float().cpu().numpy()
                    index = indexes[i] if indexes is not None else self.native.index
                    results=index.search(vector,top_k=retrieval_config.retrieval_top_k,similarity_threshold=retrieval_config.similarity_threshold)
                    injection=self.native.gen._build_injection_tokens(results[0]) if results else []
                    if results and len(encoded[i])+len(raw[i])+len(injection)>4095:
                        rejected[i]+=1;results=[]
                    if results:
                        hit=results[0]
                        hits[i].append(dict(id=hit.id,score=hit.score,value=hit.text_value,metadata=hit.metadata))
                        raw[i].extend(injection);queues[i].extend(injection)
                        next_ids[i]=queues[i].popleft();kind[i]='inject'
                    else:
                        failures[i]+=1;raw[i].pop();fed[i].pop()
                        # Native fallback disables retrieval for the remaining answer segment.
                        fallback[i]=True
                        # Mask the rolled-back trigger in the shared cache, and
                        # reuse the previous prefix logits with the trigger forbidden.
                        mask[i,-1]=0
                        rolled_back=True
                        choose(i,before_trigger[i],forbid_trigger=True)
                elif step_kind[i]=='inject' and queues[i]:
                    next_ids[i]=queues[i].popleft();kind[i]='inject'
                else:
                    choose(i,output.logits[i,-1])
            if compact_rollback and rolled_back:
                mask=compact_cache(cache,mask)
                self.audit['cache_compactions']+=1
        result=[]
        for i in range(size):
            content=visible(raw[i],tok,ann)
            assert len(content)<=MAX_ANSWER_TOKENS and len(encoded[i])+len(raw[i])<=4096
            result.append(dict(answer=tok.decode(content,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                content_tokens=content,raw_generated_tokens=raw[i],num_retrievals=len(hits[i]),
                failed_retrievals=failures[i],budget_rejected=rejected[i],retrieved=hits[i]))
        self.native.index.calls=[]
        return result
