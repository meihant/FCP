"""Check vLLM token boundaries, async routing and cancellation without a GPU."""
import asyncio
import sys
import types
import unittest
from unittest.mock import patch

from eval.generation import FCPPipeline


class Tokenizer:
    """Use reversible character IDs to expose accidental prompt retokenization."""

    def encode(self, text, **kwargs):
        """Encode text as character IDs; special-token handling is irrelevant here."""
        return list(text.encode())

    def decode(self, ids, **kwargs):
        """Decode generated fixture IDs, omitting the fake EOS zero."""
        return bytes(i for i in ids if i).decode()


def record(name='one', **changes):
    """Build a minimal extraction record, with optional changed fields."""
    return dict(dict(source_id=name, context='Evidence', completion=name,
                     triples='[Start]A[Mid-SR]born in[Mid-RO]B[End]'), **changes)


def output(prompt, tokens=None, **changes):
    """Build one final vLLM-shaped response with exact input token provenance."""
    return types.SimpleNamespace(**dict(dict(finished=True, prompt_token_ids=prompt,
        outputs=[types.SimpleNamespace(token_ids=tokens or [65, 0], finish_reason='stop')]), **changes))


class SyncEngine:
    """Record engine submissions while returning a deterministic completed answer."""

    def generate(self, prompts, params, **kwargs):
        """Return fake responses in prompt order and retain request settings."""
        self.prompts, self.params = prompts, params
        return [output(p['prompt_token_ids']) for p in prompts]


class SyncPipeline(unittest.TestCase):
    """Validate input/output invariants shared with actual vLLM decoding."""

    def test_tokens_budget_fallback_and_details(self):
        """Require token-space inputs, all EOS IDs, greedy settings and raw fallback flags."""
        engine = SyncEngine()
        pipe = FCPPipeline(engine, Tokenizer(), {0, 255})
        fake = types.SimpleNamespace(SamplingParams=lambda **kw: types.SimpleNamespace(**kw),
                                     RequestOutputKind=types.SimpleNamespace(FINAL_ONLY='final'))
        with patch.dict(sys.modules, {'vllm': fake, 'vllm.sampling_params': fake}):
            result = pipe.generate_batch([record(), record('two', triples='')], return_details=True)
            self.assertEqual([r['generated_text'] for r in result], ['A', 'A'])
            self.assertFalse(result[0]['fallback_to_raw'])
            self.assertTrue(result[1]['fallback_to_raw'])
            self.assertEqual(engine.params.stop_token_ids, [0, 255])
            self.assertEqual(engine.params.max_tokens, 32)
            self.assertEqual(engine.params.temperature, 0)
            self.assertEqual(engine.params.output_kind, 'final')
            self.assertNotIn('prompt', engine.prompts[0])
            overflow = pipe(record(triples='x' * 5000), return_details=True)
            self.assertTrue(overflow['input_overflow_fallback'])
            for budget in (True, 0, -1, 4096, 1.5):
                with self.assertRaises(ValueError):
                    pipe(record(), max_new_tokens=budget)
            with self.assertRaises(AssertionError):
                pipe(record(context='x' * 5000, triples=''))

    def test_reject_corrupted_engine_results(self):
        """Reject unfinished, reordered, over-budget and post-EOS engine outputs."""
        pipe = FCPPipeline(None, Tokenizer(), {0})
        for bad in (output([2]), output([1], finished=False),
                    output([1], [65] * 33), output([1], [0, 65])):
            with self.assertRaises(RuntimeError):
                pipe._decode_output(bad, {'ids': [1]}, 32)


class AsyncEngine:
    """Simulate out-of-order responses and cancellable requests."""

    def __init__(self):
        """Initialize live request accounting and an explicit cancellation log."""
        self.ids = []
        self.aborted = []
        self.live = 0
        self.peak = 0

    async def generate(self, prompt, params, request_id):
        """Complete later requests first to test response routing and ordering."""
        self.ids.append(request_id)
        self.live += 1
        self.peak = max(self.live, self.peak)
        try:
            text = bytes(prompt['prompt_token_ids']).decode()
            if text.endswith('wait'):
                await asyncio.Event().wait()
            await asyncio.sleep(0.005 if text.endswith('B') else 0.015)
            yield output(prompt['prompt_token_ids'], [ord(text[-1]), 0])
        finally:
            self.live -= 1

    async def abort(self, request_id):
        """Record an explicit per-request abort; other requests remain alive."""
        self.aborted.append(request_id)


class AsyncPipeline(unittest.IsolatedAsyncioTestCase):
    """Verify real coroutine behavior rather than a blocking decode wrapped in a task."""

    async def test_order_concurrency_and_unique_request_ids(self):
        """Preserve input order despite different completion times and bound concurrency."""
        engine = AsyncEngine()
        pipe = FCPPipeline(engine, Tokenizer(), {0}, async_mode=True)
        with patch.object(pipe, '_sampling_params', return_value=None):
            actual = await pipe.agenerate_batch([record('A'), record('B'), record('C')], max_concurrency=2)
        self.assertEqual(actual, ['A', 'B', 'C'])
        self.assertEqual(engine.peak, 2)
        self.assertEqual(len(set(engine.ids)), 3)
        self.assertFalse(pipe._active)

    async def test_cancel_one_request_keeps_peer_and_engine_usable(self):
        """Cancel an active request, finish its peer and successfully submit another."""
        engine = AsyncEngine()
        pipe = FCPPipeline(engine, Tokenizer(), {0}, async_mode=True)
        with patch.object(pipe, '_sampling_params', return_value=None):
            cancelled = asyncio.create_task(pipe.agenerate(record('wait')))
            peer = asyncio.create_task(pipe.agenerate(record('B')))
            await asyncio.sleep(0)
            with self.assertRaises(RuntimeError):
                pipe.close()
            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled
            self.assertEqual(await peer, 'B')
            self.assertEqual(await pipe.agenerate(record('C')), 'C')
        self.assertEqual(engine.aborted, engine.ids[:1])
        self.assertFalse(pipe._active)

    async def test_batch_failure_cleans_up_pending_requests(self):
        """Reject invalid input and cancel the already-submitted peer without leaking work."""
        engine = AsyncEngine()
        pipe = FCPPipeline(engine, Tokenizer(), {0}, async_mode=True)
        with patch.object(pipe, '_sampling_params', return_value=None):
            with self.assertRaises(AssertionError):
                await pipe.agenerate_batch([record('wait'), record(context='x' * 5000, triples='')])
        self.assertEqual(engine.live, 0)
        self.assertFalse(pipe._active)


if __name__ == '__main__':
    unittest.main()
