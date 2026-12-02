"""Greedy decoding with one prefill and incremental KV-cached forwards."""

def generate(model, tok, eos, rows, budget=10):
 import torch
 if not rows:return []
 device=next(model.parameters()).device
 sequences=[list(r['ids']) for r in rows]
 assert all(sequences) and budget>0
 width=max(map(len,sequences))
 ids=torch.tensor([[tok.pad_token_id]*(width-len(s))+s for s in sequences],device=device)
 mask=torch.tensor([[0]*(width-len(s))+[1]*len(s) for s in sequences],device=device)
 positions=(mask.cumsum(-1)-1).clamp_min(0)
 generated=[[] for _ in rows];stops=['max_new_tokens']*len(rows);active=[True]*len(rows)
 cache=None
 model.config.use_cache=True
 model.generation_config.use_cache=True
 # Explicit forward cache uses the architecture's native cache implementation.
 with torch.inference_mode():
  for step in range(budget):
   output=model(input_ids=ids,attention_mask=mask,position_ids=positions,
                past_key_values=cache,use_cache=True,logits_to_keep=1)
   cache=output.past_key_values
   assert cache is not None,'Model did not return KV cache'
   logits=output.logits[:,-1,:].float()
   assert torch.isfinite(logits).all(),'Nonfinite next-token logits'
   tokens=logits.argmax(-1)
   for i,t in enumerate(tokens.tolist()):
    if not active[i]:continue
    generated[i].append(t)
    if t in eos:active[i]=False;stops[i]='eos'
   if not any(active) or step+1==budget:break
   # Keep batch/cache row alignment fixed; completed rows are no longer scored.
   ids=tokens[:,None]
   positions=mask.sum(-1,keepdim=True)
   mask=torch.cat([mask,torch.ones_like(ids)],dim=-1)
 return [dict(generated_token_ids=g,generated_text=tok.decode(g,skip_special_tokens=True,clean_up_tokenization_spaces=False),stop=s) for g,s in zip(generated,stops)]
