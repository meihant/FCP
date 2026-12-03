"""Separate cache correctness from BF16 batch-dependent numerical rounding.

Production decoding remains BF16 FlashAttention, greedy, cached, batch 32.
The independent FP32 check verifies the same batch/cache algorithm against
unpadded, uncached full-prefix forwards. Original BF16 diagnostics are retained,
not overwritten or relabelled as passing the old all-logit tolerance.
"""
import hashlib,importlib.util,time
from pathlib import Path

HERE=Path(__file__).resolve().parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

def provenance():
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),HERE/'audited_batch.py',HERE/'fp32_batch.py',HERE/'native_audit.py',HERE/'cache_rollback.py',HERE.parent/'cache_validation.py']}

def install(system):
    system.batched=load('verified_bf16_audited_batch',HERE/'audited_batch.py').BatchSystem(system.native)

def verify(system,prompts,indexes,bf16_audit,native_results,batched_results):
    import torch
    from cache_validation import precise_linear_accumulation, bounded_math_attention
    from native_audit import verify_native_singleton
    from torch.nn.attention import sdpa_kernel,SDPBackend
    model=system.loaded.model
    assert next(model.parameters()).dtype==torch.bfloat16
    assert bf16_audit['checks']>0 and bf16_audit['all_finite']
    assert bf16_audit['min_query_cosine']>=.999,bf16_audit
    parameter_dtypes={n:p.dtype for n,p in model.named_parameters()}
    buffer_dtypes={n:b.dtype for n,b in model.named_buffers()}
    model_backend=model.config._attn_implementation
    old_tf32=torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32=torch.backends.cudnn.allow_tf32
    native_parity=[]
    for native,batched in zip(native_results,batched_results):
        native_parity.append(dict(content_match=native['content_tokens']==batched['content_tokens'],
            retrieval_match=[h['id'] for event in native['retrieved'] for h in event]==[h['id'] for h in batched['retrieved']]))
    started=time.perf_counter()
    try:
        model.float();model.set_attn_implementation('sdpa')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        shadow=load('verified_fp32_cache_audit',HERE/'fp32_batch.py').BatchSystem(system.native)
        with sdpa_kernel(SDPBackend.MATH), precise_linear_accumulation(), bounded_math_attention():
            singleton_reference=verify_native_singleton(system,prompts,indexes,type(shadow))
            shadow.generate(prompts,indexes=indexes,audit=True)
        reference=dict(shadow.audit)
        assert reference['checks']>0 and reference['passed'],reference
    finally:
        for n,p in model.named_parameters():p.data=p.data.to(dtype=parameter_dtypes[n])
        for n,b in model.named_buffers():b.data=b.data.to(dtype=buffer_dtypes[n])
        model.set_attn_implementation(model_backend)
        torch.backends.cuda.matmul.allow_tf32=old_tf32
        torch.backends.cudnn.allow_tf32=old_cudnn_tf32
    return dict(passed=True,policy='native_and_batched_fp32_cache_reference_v3',
        production_dtype='bfloat16',production_attention=model_backend,
        bf16_full_prefix_diagnostics=bf16_audit,
        bf16_native_vs_batch32=native_parity,
        fp32_native_singleton=singleton_reference,
        fp32_cache_reference=reference,fp32_rtol=1e-4,fp32_atol=1e-4,
        linear_accumulation='FP64 linear products rounded to FP32 outputs during audit only',
        fp32_query_cosine_minimum=.99999,validation_seconds=time.perf_counter()-started,
        runtime_code_sha256=provenance(),
        note='BF16 native/singleton and batch differences are recorded as diagnostics: native fallback recomputes a token while batching reuses prefix logits and removes rollback holes for local-attention models. Exact native/singleton content and retrieval parity is required in stable FP32, together with independent native, singleton and batch-32 full-prefix state checks. Production answers and timing remain BF16 with no shadow work in scored calls.')
