from answer_budget import MAX_ANSWER_TOKENS
"""FP32 state audit with FP64 linear accumulation; production remains BF16."""
def _verify_state(model,tok,eos,rows):
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from cached_decode import generate
    dtype=next(model.parameters()).dtype
    assert dtype==torch.bfloat16
    backend=model.config._attn_implementation
    tf32=torch.backends.cuda.matmul.allow_tf32;cudnn=torch.backends.cudnn.allow_tf32
    parameter_dtypes={n:p.dtype for n,p in model.named_parameters()}
    buffer_dtypes={n:b.dtype for n,b in model.named_buffers()}
    forward=model.forward
    sequences=[list(r['ids']) for r in rows]
    chosen=sorted(set([0,len(rows)-1]))
    audit=dict(passed=True,checks=0,all_finite=True,max_absolute_difference=0.,argmax_mismatches=0,
               reference='FP32 math SDPA uncached, unpadded full prefixes',rtol=1e-4,atol=1e-4,
               checked_rows=chosen,batch=len(rows))
    def checked_forward(*args,**kwargs):
        out=forward(*args,**kwargs)
        assert kwargs['use_cache'] and out.past_key_values is not None
        logits=out.logits[:,-1,:].float()
        assert torch.isfinite(logits).all()
        for i in chosen:
            ids=torch.tensor([sequences[i]],device=logits.device)
            ref=forward(input_ids=ids,attention_mask=torch.ones_like(ids),
                position_ids=torch.arange(ids.shape[1],device=ids.device)[None,:],
                use_cache=False,logits_to_keep=1).logits[0,-1,:].float()
            assert torch.isfinite(ref).all()
            delta=float((logits[i]-ref).abs().max())
            audit['checks']+=1;audit['max_absolute_difference']=max(audit['max_absolute_difference'],delta)
            audit['argmax_mismatches']+=int(logits[i].argmax()!=ref.argmax())
            assert torch.allclose(logits[i],ref,rtol=1e-4,atol=1e-4),audit
        for seq,t in zip(sequences,logits.argmax(-1).tolist()):seq.append(t)
        return out
    try:
        model.float();model.set_attn_implementation('sdpa')
        torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
        model.forward=checked_forward
        with sdpa_kernel(SDPBackend.MATH):generate(model,tok,eos,rows,budget=MAX_ANSWER_TOKENS)
        assert audit['checks']>0
    finally:
        model.forward=forward
        for n,p in model.named_parameters():p.data=p.data.to(dtype=parameter_dtypes[n])
        for n,b in model.named_buffers():b.data=b.data.to(dtype=buffer_dtypes[n])
        model.set_attn_implementation(backend)
        torch.backends.cuda.matmul.allow_tf32=tf32;torch.backends.cudnn.allow_tf32=cudnn
    audit.update(production_dtype=str(dtype),production_attention=backend)
    return audit

from contextlib import contextmanager

@contextmanager
def precise_linear_accumulation():
    import torch
    import torch.nn.functional as F
    original=F.linear
    def linear(inputs,weight,bias=None):
        if inputs.dtype==weight.dtype==torch.float32:
            return original(inputs.double(),weight.double(),None if bias is None else bias.double()).float()
        return original(inputs,weight,bias)
    F.linear=linear
    try:yield
    finally:F.linear=original


def verify(model,tok,eos,rows):
    with precise_linear_accumulation(), bounded_math_attention():
        audit=_verify_state(model,tok,eos,rows)
    audit['linear_accumulation']='float64 products and sums rounded to float32 outputs; audit only'
    audit['state_dtype']='float32'
    audit['attention_workspace']='per-row math SDPA; logical batch and KV cache unchanged'
    return audit


@contextmanager
def bounded_math_attention():
    """Bound audit workspace without splitting model forwards or KV batches.

    Math SDPA materializes quadratic attention scores for the entire batch.
    Its rows are independent: evaluate those kernels one row at a time while
    retaining every head, query, key, mask, position and the full model batch.
    Only deterministic four-dimensional audit calls are supported.
    """
    import torch
    import torch.nn.functional as F
    original = F.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, dropout_p=0.0,
                  is_causal=False, *, scale=None, enable_gqa=False):
        if query.ndim != 4 or query.shape[0] <= 1:
            return original(query, key, value, attn_mask, dropout_p,
                            is_causal, scale=scale, enable_gqa=enable_gqa)
        assert dropout_p == 0.0, 'Audit attention must be deterministic'
        batch = query.shape[0]
        assert key.shape[0] in (1, batch) and value.shape[0] in (1, batch)
        if attn_mask is not None:
            assert attn_mask.ndim <= 4
            if attn_mask.ndim == 4:
                assert attn_mask.shape[0] in (1, batch)
        outputs = []
        for i in range(batch):
            k = key if key.shape[0] == 1 else key[i:i+1]
            v = value if value.shape[0] == 1 else value[i:i+1]
            mask = attn_mask
            if mask is not None and mask.ndim == 4 and mask.shape[0] == batch:
                mask = mask[i:i+1]
            outputs.append(original(query[i:i+1], k, v, mask, dropout_p,
                                    is_causal, scale=scale, enable_gqa=enable_gqa))
        return torch.cat(outputs, dim=0)

    F.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        F.scaled_dot_product_attention = original
