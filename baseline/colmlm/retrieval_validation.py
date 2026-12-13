from __future__ import annotations
from pathlib import Path
COLMLM_ROOT = Path(__file__).resolve().parent
from eval.share import bounded_math_attention
from eval.share import precise_linear_accumulation
import copy
import functools
from contextlib import contextmanager
import torch

@contextmanager
def precise_attention_accumulation():
    """Accumulate reference attention in FP64 while preserving FP32 outputs.

    Inputs: FP32 audit attention calls, including masks and GQA settings.
    Outputs: original-dtype attention results; restore the implementation on exit.
    This context is used only by the shadow audit, never by production decoding.
    """
    functional = torch.nn.functional
    original = functional.scaled_dot_product_attention

    def attention(query, key, value, attn_mask=None, dropout_p=0.0,
                  is_causal=False, *, scale=None, enable_gqa=False):
        """Inputs: SDPA tensors/options. Outputs: accurately accumulated attention."""
        if query.dtype == key.dtype == value.dtype == torch.float32:
            assert dropout_p == 0.0, 'Reference attention must be deterministic'
            mask = attn_mask
            if mask is not None and mask.is_floating_point():
                mask = mask.double()
            return original(query.double(), key.double(), value.double(), mask,
                            dropout_p, is_causal, scale=scale,
                            enable_gqa=enable_gqa).to(query.dtype)
        return original(query, key, value, attn_mask, dropout_p, is_causal,
                        scale=scale, enable_gqa=enable_gqa)

    functional.scaled_dot_product_attention = attention
    try:
        yield
    finally:
        functional.scaled_dot_product_attention = original

@contextmanager
def checked_native(system):
    """Compare each native cached forward with its uncached logical prefix.

Inputs: system
Outputs: Yield the processed records in source order."""
    model = system.loaded.model
    gen = system.native.gen
    forward = model.forward
    call_generate = gen._call_generate
    perform_retrieval = gen._perform_retrieval
    history = []
    expected = None
    audit = dict(passed=True, checks=0, max_logit_error=0.0, min_query_cosine=1.0, all_finite=True, rtol=0.0001, atol=0.0001)

    @functools.wraps(call_generate)
    def segment(ids, *args, **kwargs):
        """Segment.

Inputs: ids, *args, **kwargs
Outputs: Return the computed result; invalid inputs raise an exception."""
        nonlocal expected
        expected = ids[0].tolist()
        return call_generate(ids, *args, **kwargs)

    @functools.wraps(perform_retrieval)
    def retrieve(ids):
        """Retrieve.

Inputs: ids
Outputs: Return the computed result; invalid inputs raise an exception."""
        nonlocal expected
        expected = list(ids)
        return perform_retrieval(ids)

    @functools.wraps(forward)
    def checked(*args, **kwargs):
        """Checked.

Inputs: *args, **kwargs
Outputs: Return the computed result; invalid inputs raise an exception."""
        nonlocal history, expected
        ids = kwargs.get('input_ids', args[0] if args else None)
        cache = kwargs.get('past_key_values')
        cached = cache.get_seq_length() if cache is not None else 0
        incoming = ids[0].tolist()
        if expected is not None:
            assert cached + len(incoming) == len(expected), ('native cache boundary', cached, len(incoming), len(expected))
            assert incoming == expected[cached:], 'Native forward does not match the retained prefix'
            history = list(expected)
            expected = None
        else:
            assert cached <= len(history), ('native cache beyond logical prefix', cached, len(history))
            history = history[:cached] + incoming
        result = forward(*args, **kwargs)
        refids = torch.tensor([history], device=ids.device)
        hidden = bool(kwargs.get('output_hidden_states'))
        reference = forward(input_ids=refids, attention_mask=torch.ones_like(refids), position_ids=torch.arange(len(history), device=ids.device)[None, :], use_cache=False, logits_to_keep=1, output_hidden_states=hidden)
        actual = result.logits[0, -1].float()
        wanted = reference.logits[0, -1].float()
        finite = bool(torch.isfinite(actual).all() and torch.isfinite(wanted).all())
        error = float((actual - wanted).abs().max())
        audit['checks'] += 1
        audit['max_logit_error'] = max(audit['max_logit_error'], error)
        audit['all_finite'] &= finite
        close = finite and bool(torch.allclose(actual, wanted, rtol=0.0001, atol=0.0001))
        audit['passed'] &= close
        if hidden:
            cosine = float(torch.nn.functional.cosine_similarity(result.hidden_states[-1][0, -1].float(), reference.hidden_states[-1][0, -1].float(), dim=0))
            audit['min_query_cosine'] = min(audit['min_query_cosine'], cosine)
            audit['passed'] &= cosine >= 0.99999
        assert audit['passed'], dict(audit, prefix_length=len(history))
        return result
    model.forward = checked
    gen._call_generate = segment
    gen._perform_retrieval = retrieve
    try:
        yield audit
    finally:
        model.forward = forward
        gen._call_generate = call_generate
        gen._perform_retrieval = perform_retrieval

def verify_native_singleton(system, prompts, indexes, singleton_class):
    """FP32 native and singleton generation must agree; both states are checked.

Inputs: system, prompts, indexes, singleton_class
Outputs: Return the computed result; invalid inputs raise an exception."""
    rows = []
    with checked_native(system) as native_state:
        for prompt, index in zip(prompts, indexes):
            system.native.index = index
            system.native.gen.index = index
            native = copy.deepcopy(system.native.generate(prompt))
            original_forward = system.loaded.model.forward
            system.loaded.model.forward = original_forward.__wrapped__
            try:
                singleton = singleton_class(system.native)
                result = singleton.generate([prompt], indexes=[index], audit=True)[0]
            finally:
                system.loaded.model.forward = original_forward
            parity = dict(content_match=native['content_tokens'] == result['content_tokens'], retrieval_match=[h['id'] for event in native['retrieved'] for h in event] == [h['id'] for h in result['retrieved']], failed_retrievals_match=native['failed_retrievals'] == result['failed_retrievals'], budget_rejected_match=native['budget_rejected'] == result['budget_rejected'], singleton_state=dict(singleton.audit))
            rows.append(parity)
            assert all((parity[k] for k in ['content_match', 'retrieval_match', 'failed_retrievals_match', 'budget_rejected_match'])), parity
            assert singleton.audit['checks'] > 0 and singleton.audit['passed'], singleton.audit
    assert native_state['checks'] > 0 and native_state['passed'], native_state
    return dict(passed=True, rows=rows, native_state=native_state)
from baseline.colmlm.retrieval import BatchedRetrievalGenerator
import hashlib
import importlib.util
import time

def get_retrieval_code_identity():
    """Get retrieval code identity.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Return the computed result; invalid inputs raise an exception."""
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__), COLMLM_ROOT / 'retrieval.py', COLMLM_ROOT.parents[1] / 'eval/share.py']}

def install_retrieval_decoder(system):
    """Install retrieval decoder.

Inputs: system
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    system.batched = BatchedRetrievalGenerator(system.native)

def verify_retrieval_generation(system, prompts, indexes, bf16_audit, native_results, batched_results):
    """Verify retrieval generation.

Inputs: system, prompts, indexes, bf16_audit, native_results, batched_results
Outputs: Return the computed result; invalid inputs raise an exception."""
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    model = system.loaded.model
    assert next(model.parameters()).dtype == torch.bfloat16
    assert bf16_audit['checks'] > 0 and bf16_audit['all_finite']
    assert bf16_audit['min_query_cosine'] >= 0.999, bf16_audit
    parameter_dtypes = {n: p.dtype for n, p in model.named_parameters()}
    buffer_dtypes = {n: b.dtype for n, b in model.named_buffers()}
    model_backend = model.config._attn_implementation
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    native_parity = []
    for native, batched in zip(native_results, batched_results):
        native_parity.append(dict(content_match=native['content_tokens'] == batched['content_tokens'], retrieval_match=[h['id'] for event in native['retrieved'] for h in event] == [h['id'] for h in batched['retrieved']]))
    started = time.perf_counter()
    try:
        model.float()
        model.set_attn_implementation('sdpa')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        shadow = BatchedRetrievalGenerator(system.native)
        with sdpa_kernel(SDPBackend.MATH), precise_linear_accumulation(), bounded_math_attention(), precise_attention_accumulation():
            singleton_reference = verify_native_singleton(system, prompts, indexes, type(shadow))
            shadow.generate(prompts, indexes=indexes, audit=True)
        reference = dict(shadow.audit)
        assert reference['checks'] > 0 and reference['passed'], reference
    finally:
        for n, p in model.named_parameters():
            p.data = p.data.to(dtype=parameter_dtypes[n])
        for n, b in model.named_buffers():
            b.data = b.data.to(dtype=buffer_dtypes[n])
        model.set_attn_implementation(model_backend)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
    return dict(passed=True, policy='native_and_batched_fp32_cache_reference_v4', production_dtype='bfloat16', production_attention=model_backend, bf16_full_prefix_diagnostics=bf16_audit, bf16_native_vs_batch32=native_parity, fp32_native_singleton=singleton_reference, fp32_cache_reference=reference, fp32_rtol=0.0001, fp32_atol=0.0001, linear_accumulation='FP64 linear products rounded to FP32 outputs during audit only', attention_accumulation='FP64 attention rounded to FP32 outputs during audit only', fp32_query_cosine_minimum=0.99999, validation_seconds=time.perf_counter() - started, runtime_code_sha256=get_retrieval_code_identity(), note='BF16 native/singleton and batch differences are recorded as diagnostics: native fallback recomputes a token while batching reuses prefix logits and removes rollback holes for local-attention models. Exact native/singleton content and retrieval parity is required in stable FP32, together with independent native, singleton and batch-32 full-prefix state checks. Production answers and timing remain BF16 with no shadow work in scored calls.')
