from answer_budget import MAX_ANSWER_TOKENS
import time
import torch
from lmlm.eval.hf_generate import _CappedRetrieverGenerator
class BoundedGenerator(_CappedRetrieverGenerator):
 def _call_generate(self,input_ids,max_new_tokens,forbidden_ids,trigger_ids,past_key_values):
  # A failed lookup rolls back FACT but leaves the entire retained prefix
  # cached. HF generation needs one uncached token; otherwise it can append
  # the full prompt again. Recompute only the final retained token.
  if past_key_values is not None and past_key_values.get_seq_length()>=input_ids.shape[1]:
   assert past_key_values.get_seq_length()==input_ids.shape[1], 'Cache exceeds retained prefix'
   past_key_values.crop(input_ids.shape[1]-1)
  return super()._call_generate(input_ids,max_new_tokens,forbidden_ids,trigger_ids,past_key_values)
 def _perform_retrieval(self,ids):
  hits=super()._perform_retrieval(ids)
  if hits and len(ids)+len(self._build_injection_tokens(hits[0]))>4095:
   self.budget_rejected+=1;return []
  return hits

def visible(ids,tokenizer,ann):
 out=[];inside=False
 for token in ids:
  if token==ann.fact_start:inside=True;continue
  if token==ann.fact_end:inside=False;continue
  if inside:continue
  if token==tokenizer.eos_token_id:break
  out.append(token)
 return out

class System:
 def generate(self,prompt):
  torch.cuda.synchronize();start=time.perf_counter();self.index.calls=[];self.gen.budget_rejected=0
  prompt_ids=self.tok.encode(prompt,add_special_tokens=True);assert len(prompt_ids)<=(4096-MAX_ANSWER_TOKENS)
  self.gen.generation_config.max_new_tokens=4096-len(prompt_ids)
  result=self.gen.generate(prompt);tokens=result.token_ids[len(prompt_ids):];content=visible(tokens,self.tok,self.gen.ann_ids)
  assert len(content)<=MAX_ANSWER_TOKENS and len(result.token_ids)<=4096
  answer=self.tok.decode(content,skip_special_tokens=True,clean_up_tokenization_spaces=False);torch.cuda.synchronize();elapsed=time.perf_counter()-start
  return dict(answer=answer,content_tokens=content,raw_generated_tokens=tokens,num_retrievals=result.num_retrievals,failed_retrievals=result.failed_retrievals,retrieved=self.index.calls,budget_rejected=self.gen.budget_rejected,seconds=elapsed,generation_seconds=result.t_generate_s,query_encoding_seconds=result.t_encode_s,index_search_seconds=result.t_search_s,model_decoded_tokens=result.gen_decoded_tokens)
