"""Native RAGAS 0.3.9 fact precision and context recall with auditable callbacks."""
import importlib.metadata
import inspect
import math
import os
import time
from triples_extraction_pipeline.corpus_io import sha256
from archive.triple_quality_eval.llm_judge_eval.recall_replay import native_score
from archive.triple_quality_eval.llm_judge_eval.verdict_audit import audit_precision


def metric_inputs(row):
    """Map original text and extracted facts into the two distinct metric directions."""
    return dict(
        factual_precision=dict(response=row['response'], reference=row['text']),
        context_recall=dict(user_input=row['user_input'], reference=row['text'],
                            retrieved_contexts=[row['response']]))


def build_metrics(profile, base_url):
    """Build the two native metrics against an explicitly configured judge endpoint."""
    os.environ['RAGAS_DO_NOT_TRACK'] = 'true'
    os.environ['LANGCHAIN_TRACING_V2'] = 'false'
    os.environ['LANGSMITH_TRACING'] = 'false'
    if importlib.metadata.version('ragas') != '0.3.9':
        raise RuntimeError('This protocol requires ragas==0.3.9')
    import httpx
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import FactualCorrectness, LLMContextRecall
    from ragas.run_config import RunConfig
    client = ChatOpenAI(model=profile['model'], base_url=base_url,
        api_key=os.environ.get(profile['key_env'], 'local-only'),
        http_client=httpx.Client(trust_env=False), http_async_client=httpx.AsyncClient(trust_env=False),
        temperature=0, max_tokens=8192, extra_body={'chat_template_kwargs': {'enable_thinking': False}},
        timeout=1800, max_retries=2)
    llm = LangchainLLMWrapper(client, run_config=RunConfig(timeout=1800, max_retries=2, max_wait=5))
    metrics = dict(factual_precision=FactualCorrectness(llm=llm, mode='precision', atomicity='high', coverage='high'),
                   context_recall=LLMContextRecall(llm=llm))
    hashes = {type(metric).__name__: sha256(inspect.getfile(type(metric))) for metric in metrics.values()}
    return metrics, hashes


def make_trace():
    """Create the original callback trace format without importing RAGAS in offline helpers."""
    from langchain_core.callbacks import BaseCallbackHandler

    class Trace(BaseCallbackHandler):
        """Keep all native prompts, generations and usage, including parser-repair calls."""
        def __init__(self):
            """Initialize independent per-passage callback storage."""
            self.calls = {}

        def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
            """Capture every message sent to the judge."""
            self.calls[str(run_id)] = dict(messages=[[dict(role=m.type, content=m.content) for m in group] for group in messages])

        def on_llm_end(self, response, *, run_id, **kwargs):
            """Capture complete generations and token-usage metadata."""
            self.calls.setdefault(str(run_id), {}).update(
                generations=[[dict(text=g.text, generation_info=g.generation_info) for g in group] for group in response.generations],
                llm_output=response.llm_output)

        def on_llm_error(self, error, *, run_id, **kwargs):
            """Record failure type without persisting credentials from exception messages."""
            self.calls.setdefault(str(run_id), {})['error_type'] = type(error).__name__

    return Trace()


def usage_from_calls(calls):
    """Sum reported judge usage across successful calls, retaining retry overhead."""
    total = dict(prompt_tokens=0, completion_tokens=0, cached_tokens=0, successful_calls=0)
    for call in calls:
        usage = (call.get('llm_output') or {}).get('token_usage') or {}
        if usage:
            total['successful_calls'] += 1
            total['prompt_tokens'] += usage.get('prompt_tokens', 0)
            total['completion_tokens'] += usage.get('completion_tokens', 0)
            total['cached_tokens'] += usage.get('prompt_cache_hit_tokens', (usage.get('prompt_tokens_details') or {}).get('cached_tokens', 0))
    return total


async def score_row(row, signature, metrics, attempt=0):
    """Score two metrics and require exact verdict reproduction before marking a row complete."""
    from ragas import SingleTurnSample
    trace = make_trace()
    result = dict(id=row['id'], signature=signature, attempt=attempt, status='failed', scores={}, errors={}, audits={})
    started = time.monotonic()
    for name, values in metric_inputs(row).items():
        before = set(trace.calls)
        try:
            value = float(await metrics[name].single_turn_ascore(SingleTurnSample(**values), callbacks=[trace], timeout=7200))
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Nonfinite or out-of-range metric score')
            result['scores'][name] = value
        except Exception as error:
            result['errors'][name] = dict(type=type(error).__name__)
        for key in set(trace.calls) - before:
            trace.calls[key]['metric'] = name
    result['calls'] = list(trace.calls.values())
    for name in metrics:
        try:
            if name == 'factual_precision':
                if name in result['errors']:
                    continue
                _, audit = audit_precision(row, result['calls'], result['scores'][name])
            else:
                # Replay the final valid native classifications with the December 2
                # boundary repair. This never makes a model request.
                calls = [call for call in result['calls'] if call.get('metric') == name]
                value, audit = await native_score(dict(calls=calls))
                previous = result['scores'].get(name)
                if previous is not None and abs(previous-value) >= 1e-12:
                    audit['previous_native_score'] = previous
                if name in result['errors']:
                    audit['recovered_error'] = result['errors'].pop(name)
                result['scores'][name] = value
            result['audits'][name] = audit
        except Exception as error:
            result['errors'][name] = dict(type=type(error).__name__, stage='verdict_audit')
    result['usage'] = usage_from_calls(result['calls'])
    result['elapsed_seconds'] = time.monotonic() - started
    if not result['errors'] and set(result['scores']) == set(metrics) and set(result['audits']) == set(metrics):
        result['status'] = 'complete'
    return result
