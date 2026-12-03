"""Native checkpoint tokenization and exact greedy whitespace continuation."""
import importlib.metadata
import platform
from pathlib import Path
MAX_OUTPUT = 10


def whitespace(text):
    return bool(text) and text.isspace()


def decode(tok,ids):
    return tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)


def continue_batch(next_tokens,tok,prompts,eos_ids,window):
    sequences=[list(ids) for ids in prompts]
    assert all(0<len(ids)<=window-MAX_OUTPUT for ids in sequences)
    generated=[[] for _ in prompts];stops=[None]*len(prompts);active=list(range(len(prompts)))
    for _ in range(MAX_OUTPUT):
        if not active:break
        assert all(len(sequences[i])<window for i in active)
        tokens=next_tokens([sequences[i] for i in active]);assert len(tokens)==len(active)
        remaining=[]
        for i,token in zip(active,tokens):
            token=int(token);generated[i].append(token);sequences[i].append(token)
            if token in eos_ids:stops[i]='eos'
            elif whitespace(decode(tok,[token])):remaining.append(i)
            else:stops[i]='non_whitespace'
        active=remaining
    for i in active:stops[i]='whitespace_budget_exhausted'
    assert all(stops)
    return [dict(generated_token_ids=g,generated_text=decode(tok,g),first_token_id=g[0],
                 first_token=decode(tok,g[:1]),scored_token_id=g[-1],scored_token=decode(tok,g[-1:]),
                 stop=s,skipped_whitespace_tokens=len(g) if s=='whitespace_budget_exhausted' else len(g)-1)
            for g,s in zip(generated,stops)]


def versions():
    import torch
    result=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(),total_device_bytes=torch.cuda.get_device_properties(0).total_memory)
    for name in ['transformers','tokenizers','flash-attn','safetensors']:
        result[name]=importlib.metadata.version(name)
    return result


def load_model(path):
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM
    from safetensors import safe_open
    path=Path(path)
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True,padding_side='left')
    if tok.pad_token_id is None:
        assert tok.eos_token_id is not None;tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,
        attn_implementation='flash_attention_2',device_map={'':'cuda'}).eval()
    # Match the validated Qwen evaluator: restore checkpoint FP32 dynamics terms.
    pending={n:p for n,p in model.named_parameters() if n.endswith(('A_log','dt_bias'))};restored={}
    for weight in sorted(path.glob('*.safetensors')):
        with safe_open(weight,framework='pt',device='cpu') as tensors:
            for name in set(tensors.keys()) & set(pending):
                value=tensors.get_tensor(name)
                pending.pop(name).data=value.to(device='cuda',dtype=torch.float32)
                restored[name]=str(value.dtype)
    assert not pending,('Missing checkpoint dynamics parameters',list(pending))
    model.config.use_cache=False
    eos_ids=set()
    for value in [tok.eos_token_id,model.config.eos_token_id,model.generation_config.eos_token_id]:
        if value is not None:eos_ids.update(value if isinstance(value,list) else [value])
    assert eos_ids
    return model,tok,eos_ids,restored


def distribution(model,tok,sequences):
    import torch
    width=max(map(len,sequences))
    ids=torch.tensor([[tok.pad_token_id]*(width-len(x))+x for x in sequences],device='cuda')
    mask=torch.tensor([[0]*(width-len(x))+[1]*len(x) for x in sequences],device='cuda')
    positions=(mask.cumsum(-1)-1).clamp_min(0)
    with torch.inference_mode():
        logits=model(input_ids=ids,attention_mask=mask,position_ids=positions,
                     use_cache=False,logits_to_keep=1).logits[:,-1,:].float()
        assert torch.isfinite(logits).all(),'Nonfinite next-token logits'
        return logits.softmax(-1).cpu()


def unsupported_conv_engine(error):
    text=str(error)
    return ('FIND was unable to find an engine' in text or 'GET was unable to find an engine' in text)


def next_tokens(model,tok,sequences):
    return distribution(model,tok,sequences).argmax(-1).tolist()
