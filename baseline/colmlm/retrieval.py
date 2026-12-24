from __future__ import annotations
from eval.share import MAX_ANSWER_TOKENS
import hashlib

def hash_prompt_text(text):
    """Hash prompt text.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    return hashlib.sha256(text.encode()).hexdigest()
GOLDEN_PROMPT_POLICY = 'context_completion_context_index_v1'

def build_golden_prompts(contexts, completions):
    """Supply the same golden context to generation and the independent local index.

Inputs: contexts, completions
Outputs: Return the computed result; invalid inputs raise an exception."""
    contexts = list(contexts)
    completions = list(completions)
    assert contexts and len(contexts) == len(completions)
    assert all((isinstance(c, str) for c in contexts))
    assert all((isinstance(q, str) and q.strip() for q in completions))
    return [c + '\n\n' + q for c, q in zip(contexts, completions)]

def build_retrieval_only_prompts(completions):
    """Build generation prefixes without evidence; evidence remains in the index.

    Inputs: nonempty completion strings. Outputs: validated ordered prefixes.
    """
    prompts = list(completions)
    assert prompts and all(isinstance(text, str) and text.strip() for text in prompts)
    return prompts

import torch

def uses_sliding_attention(model):
    """Uses sliding attention.

Inputs: model
Outputs: Return the computed result; invalid inputs raise an exception."""
    config = getattr(model, 'config', None)
    if config is None:
        return False
    if hasattr(config, 'get_text_config'):
        config = config.get_text_config()
    return bool(getattr(config, 'sliding_window', None))

def initial_cache_kwargs(model):
    """Initial cache kwargs.

Inputs: model
Outputs: Return the computed result; invalid inputs raise an exception."""
    if not uses_sliding_attention(model):
        return {}
    from transformers.cache_utils import DynamicCache
    return {'past_key_values': DynamicCache()}

def compact_cache(cache, mask):
    """Remove internal masked positions without changing logical token order.

Inputs: cache, mask
Outputs: Return the computed result; invalid inputs raise an exception.

Remove internal masked positions without changing logical token order.

All layers must use non-evicting DynamicLayer storage. Each row can have a
different valid length and different rollback position; keys already carry
their logical rotary positions, so moving their storage needs no rotation."""
    assert mask.ndim == 2
    valid = mask.bool()
    width = int(valid.sum(-1).max())
    assert width > 0
    locations = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    locations = locations.masked_fill(~valid, -1).sort(dim=-1).values[:, -width:]
    new_mask = (locations >= 0).to(mask.dtype)
    indices = locations.clamp_min(0)
    for layer in cache.layers:
        assert not layer.is_sliding, 'Rollback requires non-evicting KV storage'
        assert layer.keys.shape[-2] == mask.shape[1], 'Cache/mask width mismatch'
        for name in ['keys', 'values']:
            tensor = getattr(layer, name)
            gather = indices[:, None, :, None].expand(-1, tensor.shape[1], -1, tensor.shape[-1])
            packed = tensor.gather(-2, gather)
            packed = packed.masked_fill(~new_mask[:, None, :, None].bool(), 0)
            setattr(layer, name, packed)
    assert cache.get_seq_length() == width
    return new_mask
import time
from lmlm.eval.hf_generate import _CappedRetrieverGenerator

class ResumingRetrieverGenerator(_CappedRetrieverGenerator):
    """After a miss, advance one token before allowing another retrieval."""

    def _call_generate(self, input_ids, max_new_tokens, forbidden_ids, trigger_ids, past_key_values):
        """Leave one uncached input token and scope the rollback mask to a single step."""
        if past_key_values is not None:
            length = input_ids.shape[1]
            cached = past_key_values.get_seq_length()
            if cached > length:
                raise ValueError('Cache exceeds retained prefix')
            if cached == length:
                past_key_values.crop(length - 1)
        # Upstream clears the temporary mask only when a segment returns.
        # Permanent restrictions are reapplied at the start of each segment.
        if not set(trigger_ids).isdisjoint(forbidden_ids):
            max_new_tokens = min(max_new_tokens, 1)
        return super()._call_generate(input_ids, max_new_tokens, forbidden_ids, trigger_ids, past_key_values)


class BoundedGenerator(ResumingRetrieverGenerator):

    def _perform_retrieval(self, ids):
        """Perform retrieval.

Inputs: ids
Outputs: Return the computed result; invalid inputs raise an exception."""
        hits = super()._perform_retrieval(ids)
        if hits and len(ids) + len(self._build_injection_tokens(hits[0])) > 4095:
            self.budget_rejected += 1
            return []
        return hits

def get_visible_answer_tokens(ids, tokenizer, ann):
    """Get visible answer tokens.

Inputs: ids, tokenizer, ann
Outputs: Return the computed result; invalid inputs raise an exception."""
    out = []
    inside = False
    for token in ids:
        if token == ann.fact_start:
            inside = True
            continue
        if token == ann.fact_end:
            inside = False
            continue
        if inside:
            continue
        if token == tokenizer.eos_token_id:
            break
        out.append(token)
    return out

class NativeRetrievalSystem:

    def generate(self, prompt):
        """Generate.

Inputs: prompt
Outputs: Return the computed result; invalid inputs raise an exception."""
        torch.cuda.synchronize()
        start = time.perf_counter()
        self.index.calls = []
        self.gen.budget_rejected = 0
        prompt_ids = self.tok.encode(prompt, add_special_tokens=True)
        assert len(prompt_ids) <= 4096 - MAX_ANSWER_TOKENS
        self.gen.generation_config.max_new_tokens = 4096 - len(prompt_ids)
        result = self.gen.generate(prompt)
        tokens = result.token_ids[len(prompt_ids):]
        content = get_visible_answer_tokens(tokens, self.tok, self.gen.ann_ids)
        assert len(content) <= MAX_ANSWER_TOKENS and len(result.token_ids) <= 4096
        answer = self.tok.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return dict(answer=answer, content_tokens=content, raw_generated_tokens=tokens, num_retrievals=result.num_retrievals, failed_retrievals=result.failed_retrievals, retrieved=self.index.calls, budget_rejected=self.gen.budget_rejected, seconds=elapsed, generation_seconds=result.t_generate_s, query_encoding_seconds=result.t_encode_s, index_search_seconds=result.t_search_s, model_decoded_tokens=result.gen_decoded_tokens)
from collections import deque

class BatchedRetrievalGenerator:

    def __init__(self, native):
        """Init.

Inputs: native
Outputs: No return value; apply the documented operation to the supplied state or output files."""
        self.native = native
        self.model = native.gen.model
        self.tok = native.tok
        self.ann = native.gen.ann_ids
        precision = torch.float32 if next(self.model.parameters()).dtype == torch.float32 else torch.bfloat16
        self.audit_rtol = 0.0001 if precision == torch.float32 else 0.02
        self.audit_atol = 0.0001 if precision == torch.float32 else 0.25
        self.audit_cosine = 0.99999 if precision == torch.float32 else 0.999

    @torch.inference_mode()
    def generate(self, prompts, audit=False, indexes=None):
        """Generate.

Inputs: prompts, audit, indexes
Outputs: Return the computed result; invalid inputs raise an exception."""
        if indexes is not None:
            assert len(indexes) == len(prompts)
        tok = self.tok
        ann = self.ann
        device = next(self.model.parameters()).device
        self.native.index.calls = []
        self.audit = dict(checks=0, passed=True, max_logit_error=0.0, min_query_cosine=1.0, failed_checks=[], argmax_mismatches=0, all_finite=True)
        encoded = [tok.encode(p, add_special_tokens=True) for p in prompts]
        assert all((0 < len(p) <= 4096 - MAX_ANSWER_TOKENS for p in encoded))
        size = len(encoded)
        width = max(map(len, encoded))
        pad = tok.pad_token_id
        if pad is None:
            pad = tok.eos_token_id
        ids = torch.tensor([[pad] * (width - len(p)) + p for p in encoded], device=device)
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in encoded], device=device)
        position = (mask.cumsum(-1) - 1).clamp_min(0)
        compact_rollback = uses_sliding_attention(self.model)
        self.audit['cache_compactions'] = 0
        output = self.model(input_ids=ids, attention_mask=mask, position_ids=position, use_cache=True, logits_to_keep=1, **initial_cache_kwargs(self.model))
        cache = output.past_key_values
        assert cache is not None
        fed = [list(p) for p in encoded]

        def verify(output, selected, query_rows=()):
            """Verify.

Inputs: output, selected, query_rows
Outputs: No return value; apply the documented operation to the supplied state or output files."""
            if not audit:
                return
            for i in selected:
                refids = torch.tensor([fed[i]], device=device)
                ref = self.model(input_ids=refids, attention_mask=torch.ones_like(refids), position_ids=torch.arange(len(fed[i]), device=device)[None, :], use_cache=False, logits_to_keep=1, output_hidden_states=i in query_rows)
                actual = output.logits[i, -1].float()
                expected = ref.logits[0, -1].float()
                self.audit['all_finite'] &= bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
                error = float((actual - expected).abs().max())
                self.audit['max_logit_error'] = max(self.audit['max_logit_error'], error)
                close = bool(torch.allclose(actual, expected, rtol=self.audit_rtol, atol=self.audit_atol))
                self.audit['passed'] &= close
                self.audit['argmax_mismatches'] += int(actual.argmax() != expected.argmax())
                if not close:
                    delta = (actual - expected).abs()
                    bad = delta > self.audit_atol + self.audit_rtol * expected.abs()
                    self.audit['failed_checks'].append(dict(row=i, prefix_length=len(fed[i]), bad_logits=int(bad.sum()), max_error=error, actual_top=int(actual.argmax()), expected_top=int(expected.argmax()), worst_actual=float(actual[delta.argmax()]), worst_expected=float(expected[delta.argmax()])))
                if i in query_rows:
                    cos = float(torch.nn.functional.cosine_similarity(output.hidden_states[-1][i, -1].float(), ref.hidden_states[-1][0, -1].float(), dim=0))
                    self.audit['min_query_cosine'] = min(self.audit['min_query_cosine'], cos)
                    self.audit['passed'] &= cos >= self.audit_cosine
                self.audit['checks'] += 1
        verify(output, range(size))
        raw = [[] for _ in prompts]
        queues = [deque() for _ in prompts]
        hits = [[] for _ in prompts]
        failures = [0] * size
        rejected = [0] * size
        active = [True] * size
        kind = ['decode'] * size
        next_ids = [pad] * size
        before_trigger = [None] * size
        budgets = [4096 - len(p) for p in encoded]
        retrieval_config = self.native.gen.retrieval_config

        def choose(i, logits, forbid_trigger=False):
            """Choose.

Inputs: i, logits, forbid_trigger
Outputs: No return value; apply the documented operation to the supplied state or output files."""
            if len(raw[i]) >= budgets[i] or len(get_visible_answer_tokens(raw[i], tok, ann)) >= MAX_ANSWER_TOKENS:
                active[i] = False
                return
            scores = logits.float().clone()
            if ann.question_end is not None:
                scores[ann.question_end] = -torch.inf
            limit = retrieval_config.max_retrievals
            if forbid_trigger or (limit is not None and len(hits[i]) >= limit):
                scores[ann.fact_start] = -torch.inf
            assert torch.isfinite(scores).any()
            token = int(scores.argmax())
            before_trigger[i] = logits.detach().clone() if token == ann.fact_start else None
            raw[i].append(token)
            next_ids[i] = token
            kind[i] = 'trigger' if token == ann.fact_start else 'decode'
            if token == tok.eos_token_id:
                active[i] = False
        for i in range(size):
            choose(i, output.logits[i, -1])
        steps = 0
        while any(active):
            steps += 1
            assert steps <= 8192, 'Unexpected retrieval loop'
            was_active = list(active)
            step_kind = list(kind)
            position = mask.sum(-1, keepdim=True)
            mask = torch.cat([mask, torch.tensor(was_active, device=device, dtype=mask.dtype)[:, None]], dim=1)
            ids = torch.tensor([next_ids[i] if was_active[i] else pad for i in range(size)], device=device)[:, None]
            for i in range(size):
                if was_active[i]:
                    fed[i].append(next_ids[i])
            need_hidden = any((was_active[i] and step_kind[i] == 'trigger' for i in range(size)))
            output = self.model(input_ids=ids, attention_mask=mask, position_ids=position, past_key_values=cache, use_cache=True, logits_to_keep=1, output_hidden_states=need_hidden)
            cache = output.past_key_values
            verify(output, [i for i in range(size) if was_active[i]], [i for i in range(size) if was_active[i] and step_kind[i] == 'trigger'])
            rolled_back = False
            for i in range(size):
                if not was_active[i]:
                    continue
                if step_kind[i] == 'trigger':
                    vector = output.hidden_states[-1][i, -1].float().cpu().numpy()
                    index = indexes[i] if indexes is not None else self.native.index
                    results = index.search(vector, top_k=retrieval_config.retrieval_top_k, similarity_threshold=retrieval_config.similarity_threshold)
                    injection = self.native.gen._build_injection_tokens(results[0]) if results else []
                    if results and len(encoded[i]) + len(raw[i]) + len(injection) > 4095:
                        rejected[i] += 1
                        results = []
                    if results:
                        hit = results[0]
                        hits[i].append(dict(id=hit.id, score=hit.score, value=hit.text_value, metadata=hit.metadata))
                        raw[i].extend(injection)
                        queues[i].extend(injection)
                        next_ids[i] = queues[i].popleft()
                        kind[i] = 'inject'
                    else:
                        failures[i] += 1
                        raw[i].pop()
                        fed[i].pop()
                        mask[i, -1] = 0
                        rolled_back = True
                        choose(i, before_trigger[i], forbid_trigger=True)
                elif step_kind[i] == 'inject' and queues[i]:
                    next_ids[i] = queues[i].popleft()
                    kind[i] = 'inject'
                else:
                    choose(i, output.logits[i, -1])
            if compact_rollback and rolled_back:
                mask = compact_cache(cache, mask)
                self.audit['cache_compactions'] += 1
        result = []
        for i in range(size):
            content = get_visible_answer_tokens(raw[i], tok, ann)
            assert len(content) <= MAX_ANSWER_TOKENS and len(encoded[i]) + len(raw[i]) <= 4096
            result.append(dict(answer=tok.decode(content, skip_special_tokens=True, clean_up_tokenization_spaces=False), content_tokens=content, raw_generated_tokens=raw[i], num_retrievals=len(hits[i]), failed_retrievals=failures[i], budget_rejected=rejected[i], retrieved=hits[i]))
        self.native.index.calls = []
        return result
from collections import defaultdict
import numpy as np
from torch.utils.data import DataLoader
from transformers import GenerationConfig
from annotation.annotate.mlm_annotator import MLMAnnotator
from annotation.annotate.llm_interface import Prompt
from lmlm.colmlm.checkpoint import load_retriever_checkpoint
from lmlm.generate import RetrievalConfig
from lmlm.index.embed import extract_retriever_embeddings
from lmlm.index.core import DenseIndex
from lmlm.index.core import IndexConfig
from lmlm.index.core import IndexEntry
import os

class OnlineAnnotator(MLMAnnotator):

    def _create_inference_dataloader(self, texts, pin_memory):
        """Create inference dataloader.

Inputs: texts, pin_memory
Outputs: Return the computed result; invalid inputs raise an exception."""
        loader, n = super()._create_inference_dataloader(texts, pin_memory)
        return (DataLoader(loader.dataset, batch_size=loader.batch_size, collate_fn=loader.collate_fn, num_workers=0, pin_memory=pin_memory), n)

def annotate_contexts(annotator, contexts, identities):
    """Apply upstream fact-span annotation to evidence only, preserving the requested order."""
    if any(annotator.count_tokens(c) > 4096 for c in contexts):
        raise ValueError('Co-LMLM evidence exceeds the annotator window')
    prompts = [Prompt(prompt=c, id=i) for c, i in zip(contexts, identities, strict=True)]
    responses = annotator.annotate_batch(prompts)
    return [responses[i].text for i in identities]


class QuestionIndex:

    def __init__(self, entries, identity, dim):
        """Init.

Inputs: entries, identity, dim
Outputs: No return value; apply the documented operation to the supplied state or output files."""
        self.identity = identity
        self.calls = []
        self.n = len(entries)
        assert all((e.metadata['sample_id'] == identity for e in entries))
        self.index = DenseIndex(IndexConfig(dim=dim, use_gpu=False, normalize=True))
        if entries:
            self.index.build([IndexEntry(id=e.id, vector=e.vector, text_value=e.fact_span, metadata=dict(e.metadata, question_index_id=identity)) for e in entries])

    def search(self, vector, top_k=1, similarity_threshold=None):
        """Search.

Inputs: vector, top_k, similarity_threshold
Outputs: Return the computed result; invalid inputs raise an exception."""
        hits = self.index.search(np.asarray(vector, dtype=np.float32), top_k, similarity_threshold)[0] if self.n else []
        assert all((h.metadata['question_index_id'] == self.identity for h in hits))
        self.calls.append([dict(id=h.id, value=h.text_value, score=h.score, metadata=h.metadata) for h in hits])
        return hits

class OnlineSystem:

    def __init__(self, checkpoint):
        """Init.

Inputs: checkpoint
Outputs: No return value; apply the documented operation to the supplied state or output files."""
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.loaded = load_retriever_checkpoint(str(checkpoint), torch_dtype=torch.bfloat16, device='cuda', attn_implementation='flash_attention_2')
        self.loaded.model.config.use_cache = True
        self.annotator = OnlineAnnotator(os.environ['COLMLM_ANNOTATOR_MODEL'], max_seq_length=4096, batch_size=32, device='cuda')
        self.native = NativeRetrievalSystem.__new__(NativeRetrievalSystem)
        self.native.tok = self.loaded.tokenizer
        self.native.index = QuestionIndex([], 'empty', self.loaded.model.config.hidden_size)
        self.native.gen = BoundedGenerator(model=self.loaded.model, tokenizer=self.loaded.tokenizer, index=self.native.index, generation_config=GenerationConfig(do_sample=False, max_new_tokens=4096, pad_token_id=self.loaded.tokenizer.pad_token_id, eos_token_id=self.loaded.tokenizer.eos_token_id, use_cache=True), retrieval_config=RetrievalConfig(retrieval_top_k=1, similarity_threshold=0.7, max_retrievals=None), max_content_tokens=MAX_ANSWER_TOKENS)
        self.batched = BatchedRetrievalGenerator(self.native)

    def prepare_indexes(self, contexts, identities, annotated=None):
        """Reuse optional fact spans but always embed them with the active retriever."""
        if len(contexts) != len(identities) or len(set(identities)) != len(identities):
            raise ValueError('Co-LMLM requires one distinct identity per context')
        annotation_s = 0.0
        if annotated is None:
            start = time.perf_counter()
            annotated = annotate_contexts(self.annotator, contexts, identities)
            torch.cuda.synchronize()
            annotation_s = time.perf_counter() - start
        if len(annotated) != len(identities):
            raise ValueError('Missing Co-LMLM fact annotations')
        start = time.perf_counter()
        self.loaded.model.config.use_cache = False
        try:
            entries = extract_retriever_embeddings(identities, annotated, self.loaded, 4096, 8, 0)
        finally:
            self.loaded.model.config.use_cache = True
        torch.cuda.synchronize()
        encoding_s = time.perf_counter() - start
        start = time.perf_counter()
        groups = defaultdict(list)
        for entry in entries:
            assert entry.metadata['sample_id'] in identities
            groups[entry.metadata['sample_id']].append(entry)
        indexes = [QuestionIndex(groups[i], i, self.loaded.model.config.hidden_size) for i in identities]
        build_s = time.perf_counter() - start
        audit = [dict(index_id=i, context_sha256=hash_prompt_text(c), annotated_text=a, facts=len(groups[i])) for i, c, a in zip(identities, contexts, annotated)]
        return (indexes, audit, dict(annotation_seconds=annotation_s, encoding_seconds=encoding_s, index_build_seconds=build_s))

    def run(self, contexts, completions, identities, retrieval_only=False):
        """Run.

Inputs: contexts, completions, identities
Outputs: Return the computed result; invalid inputs raise an exception."""
        assert len(contexts) == len(completions) == len(identities)
        torch.cuda.synchronize()
        start = time.perf_counter()
        indexes, audit, times = self.prepare_indexes(contexts, identities)
        prompts = build_retrieval_only_prompts(completions) if retrieval_only else build_golden_prompts(contexts, completions)
        t = time.perf_counter()
        answers = self.batched.generate(prompts, indexes=indexes)
        torch.cuda.synchronize()
        times['retrieval_injection_generation_seconds'] = time.perf_counter() - t
        times['seconds'] = time.perf_counter() - start
        for index, a in zip(indexes, answers):
            assert all((h['metadata']['question_index_id'] == index.identity for h in a['retrieved']))
        for item, prompt in zip(audit, prompts):
            item.update(prompt_policy=('retrieval_only_query_v1' if retrieval_only else GOLDEN_PROMPT_POLICY),
                        generation_prompt_sha256=hash_prompt_text(prompt),
                        context_usage=('index_only' if retrieval_only else 'generation_and_index'))
        return (answers, audit, times)
