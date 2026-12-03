"""Independent native HF cache audit, including retrieval rollback boundaries."""
import copy
import functools
from contextlib import contextmanager
import torch


@contextmanager
def checked_native(system):
    """Compare each native cached forward with its uncached logical prefix."""
    model = system.loaded.model
    gen = system.native.gen
    forward = model.forward
    call_generate = gen._call_generate
    perform_retrieval = gen._perform_retrieval
    history = []
    expected = None
    audit = dict(passed=True, checks=0, max_logit_error=0., min_query_cosine=1.,
                 all_finite=True, rtol=1e-4, atol=1e-4)

    @functools.wraps(call_generate)
    def segment(ids, *args, **kwargs):
        nonlocal expected
        expected = ids[0].tolist()
        return call_generate(ids, *args, **kwargs)

    @functools.wraps(perform_retrieval)
    def retrieve(ids):
        nonlocal expected
        expected = list(ids)
        return perform_retrieval(ids)

    @functools.wraps(forward)
    def checked(*args, **kwargs):
        nonlocal history, expected
        ids = kwargs.get('input_ids', args[0] if args else None)
        cache = kwargs.get('past_key_values')
        cached = cache.get_seq_length() if cache is not None else 0
        incoming = ids[0].tolist()
        if expected is not None:
            # Detect full-prefix duplication, stale cache and incorrect slicing.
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
        reference = forward(input_ids=refids, attention_mask=torch.ones_like(refids),
                            position_ids=torch.arange(len(history), device=ids.device)[None, :],
                            use_cache=False, logits_to_keep=1, output_hidden_states=hidden)
        actual = result.logits[0, -1].float()
        wanted = reference.logits[0, -1].float()
        finite = bool(torch.isfinite(actual).all() and torch.isfinite(wanted).all())
        error = float((actual - wanted).abs().max())
        audit['checks'] += 1
        audit['max_logit_error'] = max(audit['max_logit_error'], error)
        audit['all_finite'] &= finite
        close = finite and bool(torch.allclose(actual, wanted, rtol=1e-4, atol=1e-4))
        audit['passed'] &= close
        if hidden:
            cosine = float(torch.nn.functional.cosine_similarity(
                result.hidden_states[-1][0, -1].float(), reference.hidden_states[-1][0, -1].float(), dim=0))
            audit['min_query_cosine'] = min(audit['min_query_cosine'], cosine)
            audit['passed'] &= cosine >= .99999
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
    """FP32 native and singleton generation must agree; both states are checked."""
    rows = []
    with checked_native(system) as native_state:
        for prompt, index in zip(prompts, indexes):
            system.native.index = index
            system.native.gen.index = index
            native = copy.deepcopy(system.native.generate(prompt))
            # Only the native trajectory is covered by checked_native.
            # The singleton implementation independently audits its own prefixes.
            original_forward = system.loaded.model.forward
            system.loaded.model.forward = original_forward.__wrapped__
            try:
                singleton = singleton_class(system.native)
                result = singleton.generate([prompt], indexes=[index], audit=True)[0]
            finally:
                system.loaded.model.forward = original_forward
            parity = dict(content_match=native['content_tokens'] == result['content_tokens'],
                          retrieval_match=[h['id'] for event in native['retrieved'] for h in event] == [h['id'] for h in result['retrieved']],
                          failed_retrievals_match=native['failed_retrievals'] == result['failed_retrievals'],
                          budget_rejected_match=native['budget_rejected'] == result['budget_rejected'],
                          singleton_state=dict(singleton.audit))
            rows.append(parity)
            assert all(parity[k] for k in ['content_match', 'retrieval_match', 'failed_retrievals_match', 'budget_rejected_match']), parity
            assert singleton.audit['checks'] > 0 and singleton.audit['passed'], singleton.audit
    assert native_state['checks'] > 0 and native_state['passed'], native_state
    return dict(passed=True, rows=rows, native_state=native_state)
