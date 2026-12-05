"""Check rolling engine admission, chunk dependencies and cancellation without CUDA."""
import asyncio
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

from eval.generation import FCPPipeline
from eval.query_guided_triple_extraction_pipeline import QueryGuidedTripleExtractor
from test_fcp_vllm import Tokenizer, record


class RollingEngine:
    """Finish short requests before the first slow request and record admissions."""

    def __init__(self):
        """Initialize the fake engine's live request table and event log."""
        self.active = {}
        self.events = []
        self.peak = 0
        self.aborted = []

    def add_request(self, rid, prompt, params):
        """Store one request, mimicking vLLM's separate internal request ID."""
        key = rid.rsplit('-', 1)[-1]
        self.active[rid] = key
        self.events.append(('add', key))
        self.peak = max(self.peak, len(self.active))
        return rid + '-internal'

    def step(self):
        """Prefer newer requests so completion order differs from evidence order."""
        rid = next(reversed(self.active))
        key = self.active.pop(rid)
        self.events.append(('finish', key))
        return [types.SimpleNamespace(request_id=rid, finished=True, outputs=[
            types.SimpleNamespace(text=f'[Start]{key}[Mid-SR]is[Mid-RO]fact[End]',
                                  finish_reason='stop')])]

    def abort_request(self, ids):
        """Record cancellation and remove precisely the remaining live requests."""
        self.aborted.extend(ids)
        for rid in ids:
            self.active.pop(rid, None)


def extractor(engine):
    """Construct a resident extractor fixture without tokenizer or model loading."""
    obj = object.__new__(QueryGuidedTripleExtractor)
    obj.engine = types.SimpleNamespace(llm_engine=engine)
    obj.batch_size = 2
    obj.chunker = Mock()
    obj.tokenizer = Mock()
    obj.tokenizer.apply_chat_template.return_value = 'prompt'
    obj.tokenizer.encode.return_value = [1, 2]
    obj.tokenizer.side_effect = lambda texts, **kw: {"input_ids": [[1, 2] for _ in texts]}
    return obj


def modules():
    """Provide only the vLLM sampling API consumed by the rolling worker."""
    return {'vllm': types.SimpleNamespace(SamplingParams=lambda **kw: kw),
            'vllm.sampling_params': types.SimpleNamespace(
                RequestOutputKind=types.SimpleNamespace(FINAL_ONLY='final'))}


class RollingExtraction(unittest.TestCase):
    """Verify engine admission and record-level completion independently."""

    def test_refill_chunk_order_and_shared_request(self):
        """Refill before the slow request ends, dedup requests, preserve chunk order."""
        engine = RollingEngine()
        obj = extractor(engine)
        rows = [dict(source_id='multi'), dict(source_id='short'), dict(source_id='shared')]
        mapping = {'multi': ['a', 'b'], 'short': ['c'], 'shared': ['b']}
        trace = []
        with patch.dict('sys.modules', modules()), patch(
                'eval.query_guided_triple_extraction_pipeline.build_query_extraction_requests',
                return_value=({'a': 'A', 'b': 'B', 'c': 'C'}, mapping)):
            out = list(obj.extract_stream(rows, stop_event=threading.Event(), trace=trace))
        self.assertEqual([r['source_id'] for r in out], ['shared', 'short', 'multi'])
        self.assertLess(engine.events.index(('add', 'c')), engine.events.index(('finish', 'a')))
        self.assertEqual(engine.peak, 2)
        self.assertEqual(sum(e == ('add', 'b') for e in engine.events), 1)
        self.assertEqual(out[-1]['_pipeline_extraction']['chunk_ids'], ['a', 'b'])
        self.assertTrue(out[-1]['triples'].startswith('[Start]a'))
        self.assertEqual(len([e for e in trace if e['stage'] == 'extraction']), 3)
        self.assertFalse(engine.active)
        self.assertFalse(engine.aborted)

    def test_close_aborts_pending_and_allows_reuse(self):
        """Closing the stream clears live requests and leaves the engine reusable."""
        engine = RollingEngine()
        obj = extractor(engine)
        rows = [dict(source_id='a'), dict(source_id='b')]
        with patch.dict('sys.modules', modules()), patch(
                'eval.query_guided_triple_extraction_pipeline.build_query_extraction_requests',
                return_value=({'a': 'A', 'b': 'B'}, {'a': ['a'], 'b': ['b']})):
            stream = obj.extract_stream(rows, stop_event=threading.Event(), trace=[])
            next(stream)
            stream.close()
            self.assertEqual(len(engine.aborted), 1)
            self.assertFalse(engine.active)
            self.assertEqual(len(list(obj.extract_stream(rows, stop_event=threading.Event(), trace=[]))), 2)

    def test_engine_error_aborts_all_pending(self):
        """An engine failure does not leave requests behind or fabricate fallback facts."""
        engine = RollingEngine()
        obj = extractor(engine)
        with patch.dict('sys.modules', modules()), patch(
                'eval.query_guided_triple_extraction_pipeline.build_query_extraction_requests',
                return_value=({'a': 'A'}, {'a': ['a']})), patch.object(
                engine, 'step', side_effect=ValueError('engine failed')):
            with self.assertRaisesRegex(ValueError, 'engine failed'):
                list(obj.extract_stream([dict(source_id='a')], stop_event=threading.Event(), trace=[]))
        self.assertEqual(len(engine.aborted), 1)
        self.assertFalse(engine.active)


class StreamFixture:
    """Yield rows in reverse order while exposing cancellation and queue pressure."""

    def __init__(self):
        """Retain yielded IDs and cleanup status for assertions."""
        self.ids = []
        self.closed = threading.Event()

    def extract_stream(self, rows, *, stop_event, trace):
        """Yield until cancellation and mark cleanup even when the queue is full."""
        try:
            for row in reversed(rows):
                if stop_event.is_set():
                    break
                self.ids.append(row['source_id'])
                yield dict(row, triples='fact')
        finally:
            self.closed.set()


class StreamPipeline(unittest.IsolatedAsyncioTestCase):
    """Check the bounded thread-to-async handoff and public reuse semantics."""

    async def test_stream_reorders_answers_and_skips_cached_empty(self):
        """Only missing records enter extraction; final answers retain input order."""
        ext = StreamFixture()
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=ext, batch_size=2)
        rows = [record(str(i)) for i in range(12)]
        for row in rows[1:]:
            row.pop('triples')
        rows[0]['triples'] = ''
        def decode(group, budget):
            """Return source IDs so any record/answer misalignment is visible."""
            self.assertLessEqual(len(group), 2)
            return [dict(generated_text=r['source_id'], generated_token_ids=[65], stop='eos') for r in group]
        with patch.object(pipe, '_generate_rows', side_effect=decode):
            self.assertEqual(await pipe.agenerate_batch(rows), [str(i) for i in range(12)])
        self.assertNotIn('0', ext.ids)
        self.assertTrue(ext.closed.is_set())
        self.assertFalse(pipe._active)

    async def test_cancel_with_full_queue_joins_worker(self):
        """Cancellation of a slow answer cannot deadlock a producer on a full queue."""
        ext = StreamFixture()
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=ext, batch_size=1)
        rows = [record(str(i)) for i in range(100)]
        for row in rows:
            row.pop('triples')
        started = threading.Event()
        def decode(group, budget):
            """Keep the consumer occupied while the bounded queue fills."""
            started.set()
            time.sleep(0.15)
            return [dict(generated_text='ok', generated_token_ids=[65], stop='eos')]
        with patch.object(pipe, '_generate_rows', side_effect=decode):
            task = asyncio.create_task(pipe.agenerate_batch(rows))
            while not started.is_set():
                await asyncio.sleep(0.001)
            await asyncio.sleep(0.02)
            self.assertLessEqual(len(ext.ids), 4)  # one answering, two queued, one blocked
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 2)
        self.assertTrue(ext.closed.is_set())
        self.assertFalse(pipe._active)


if __name__ == '__main__':
    unittest.main()
