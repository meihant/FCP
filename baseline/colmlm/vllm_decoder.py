"""Batched Co-LMLM decoding with one evidence index per question."""
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Request:
    prefix: list
    index: object
    raw: list = field(default_factory=list)
    visible: list = field(default_factory=list)
    retry: bool = False
    segments: int = 0
    rejected: int = 0


def query_vectors(model, sequences, pad_id):
    """Encode the actual <FACT>-terminated token IDs without sampling or re-tokenizing."""
    import torch

    # Bound the temporary activations even when a batch contains long biographies.
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(sequences), 8):
            rows = sequences[start:start + 8]
            width = max(map(len, rows))
            ids = torch.tensor([[pad_id] * (width - len(row)) + row for row in rows],
                               device=model.device)
            lengths = torch.tensor([len(row) for row in rows], device=model.device)
            mask = torch.arange(width, device=model.device) >= width - lengths[:, None]
            positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
            output = model.base_model(input_ids=ids, attention_mask=mask.long(),
                                      position_ids=positions, use_cache=False, return_dict=True)
            vectors.extend(output.last_hidden_state[:, -1].float().cpu().numpy())
    return vectors


def segment_params(engine, request, start, end, remaining):
    """Stop at the next lookup. After a miss, mask only the next trigger."""
    from vllm import SamplingParams

    opts = engine.decoding
    # vLLM counts frequencies within a segment. Carry previous visible counts forward.
    bias = {t: -opts.frequency_penalty * n for t, n in Counter(request.visible).items()
            if opts.frequency_penalty}
    bias[end] = -100.0
    if request.retry:
        bias[start] = -100.0
    return SamplingParams(
        temperature=opts.temperature, top_p=opts.top_p, top_k=opts.top_k or -1,
        repetition_penalty=opts.repetition_penalty, frequency_penalty=opts.frequency_penalty,
        max_tokens=1 if request.retry else remaining, detokenize=False,
        stop_token_ids=sorted(set(engine.eos_ids) | {start}), logit_bias=bias)


def generate_batch(engine, checkpoint, prompts, indexes, budget):
    """Decode active rows together, routing each lookup only to its own index."""
    tok = checkpoint.tokenizer
    start, end = checkpoint.token_ids.fact_start, checkpoint.token_ids.fact_end
    if start == end or {start, end}.intersection(engine.eos_ids):
        raise ValueError('Invalid Co-LMLM control token IDs')
    requests = []
    for prompt, index in zip(prompts, indexes, strict=True):
        prefix = tok.encode(prompt, add_special_tokens=True)
        if not 0 < len(prefix) <= engine.window - budget:
            raise ValueError('Co-LMLM prompt exceeds the evaluation window')
        index.calls.clear()
        requests.append(Request(prefix, index))
    active = requests.copy()
    while active:
        inputs = [dict(prompt_token_ids=r.prefix + r.raw) for r in active]
        params = [segment_params(engine, r, start, end, budget - len(r.visible)) for r in active]
        outputs = engine.model.generate(inputs, sampling_params=params, use_tqdm=False)
        lookups, pending = [], []
        for r, prompt, param, output in zip(active, inputs, params, outputs, strict=True):
            ids = engine._decode_output(output, {'ids': prompt['prompt_token_ids']},
                                        param.max_tokens)['generated_token_ids']
            if start in ids[:-1] or end in ids or (r.retry and ids[-1] == start):
                raise ValueError('Unexpected Co-LMLM control token')
            r.segments += 1
            r.retry = False
            r.raw.extend(ids)
            stopped = ids[-1] in engine.eos_ids
            r.visible.extend(ids[:-1] if stopped or ids[-1] == start else ids)
            if ids[-1] == start:
                lookups.append(r)
            if not stopped and len(r.visible) < budget:
                pending.append(r)

        # The checkpoint supplies hidden states for lookup only. All tokens come from vLLM.
        if lookups:
            vectors = query_vectors(checkpoint.model, [r.prefix + r.raw for r in lookups],
                                    tok.pad_token_id)
            for r, vector in zip(lookups, vectors, strict=True):
                hits = r.index.search(vector, top_k=1, similarity_threshold=0.7)
                if hits:
                    hit = hits[0]
                    if hit.metadata['question_index_id'] != r.index.identity:
                        raise ValueError('Cross-question retrieval')
                    injection = tok.encode(hit.text_value, add_special_tokens=False) + [end]
                    available = engine.window - len(r.prefix) - len(r.raw) - (budget - len(r.visible))
                    if len(injection) <= available:
                        r.raw.extend(injection)
                        continue
                    r.rejected += 1
                    r.index.calls[-1] = []
                # Roll back the marker, force one normal token, then allow lookup again.
                r.raw.pop()
                r.retry = True
        active = pending

    answers = []
    for r in requests:
        hits = [event for event in r.index.calls if event]
        answers.append(dict(
            answer=tok.decode(r.visible, skip_special_tokens=True, clean_up_tokenization_spaces=False),
            content_tokens=r.visible, raw_generated_tokens=r.raw, retrieved=hits,
            retrieval_success=list(map(bool, r.index.calls)), num_retrievals=len(hits),
            failed_retrievals=len(r.index.calls) - len(hits), budget_rejected=r.rejected,
            segments=r.segments))
    return answers
