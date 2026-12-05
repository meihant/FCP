"""Verify bounded prompt prefetch and grouped cross-stage handoffs."""
import asyncio
import threading
import types
import unittest
from unittest.mock import patch

from eval.generation import FCPPipeline
from eval.query_guided_triple_extraction_pipeline import iter_tokenized_extraction_requests, render_extraction_prompt
import test_fcp_continuous as fixtures
from test_fcp_vllm import Tokenizer, record


class PromptTokenizer:
    """Represent exact text with bytes and record batch preparation calls."""

    def __init__(self):
        """Initialize the observed batch sizes."""
        self.batches = []

    def apply_chat_template(self, messages, **kwargs):
        """Keep the literal question/passages visible in this tokenizer fixture."""
        return messages[-1]['content'][-80:]

    def encode(self, text, **kwargs):
        """Encode without adding padding, truncation or special tokens."""
        return list(text.encode())

    def __call__(self, texts, **kwargs):
        """Assert the production batching flags and return singleton-equivalent IDs."""
        assert kwargs == dict(add_special_tokens=False, padding=False, truncation=False,
                              return_attention_mask=False, return_token_type_ids=False)
        self.batches.append(len(texts))
        return {'input_ids': [self.encode(text) for text in texts]}


class PromptPrefetch(unittest.TestCase):
    """Require exact inputs, bounded lookahead and cleanup of the CPU worker."""

    def test_ids_order_and_batches_match_singleton_encoding(self):
        """Batching preserves every token ID, including punctuation and Unicode."""
        tok = PromptTokenizer()
        requests = {str(i): f'QUESTION: Where? PASSAGE: Warsaw, \u201cParis\u201d {i}.' for i in range(70)}
        outputs = list(iter_tokenized_extraction_requests(requests, tok))
        expected = [(key, tok.encode(render_extraction_prompt(tok, value))) for key, value in requests.items()]
        self.assertEqual(outputs, expected)
        self.assertEqual(tok.batches, [32, 32, 6])
        self.assertFalse(any(t.name.startswith('fcp-tokenize') for t in threading.enumerate()))

    def test_early_close_has_at_most_one_batch_lookahead(self):
        """Closing a partially consumed stream joins only the bounded prefetched work."""
        tok = PromptTokenizer()
        stream = iter_tokenized_extraction_requests({str(i): 'payload' for i in range(1000)}, tok)
        next(stream)
        stream.close()
        self.assertLessEqual(sum(tok.batches), 64)
        self.assertFalse(any(t.name.startswith('fcp-tokenize') for t in threading.enumerate()))

    def test_tokenizer_failure_joins_worker(self):
        """Malformed tokenization fails without leaking a preparation thread."""
        tok = PromptTokenizer()
        with patch.object(PromptTokenizer, '__call__', return_value={'input_ids': [[1]*8192]}):
            with self.assertRaisesRegex(ValueError, 'context budget'):
                list(iter_tokenized_extraction_requests({'a': 'payload'}, tok))
        self.assertFalse(any(t.name.startswith('fcp-tokenize') for t in threading.enumerate()))

    def test_same_step_completions_share_one_group(self):
        """The native extractor can hand off all completions from one engine step."""
        engine = fixtures.RollingEngine()
        obj = fixtures.extractor(engine)
        def finish_all():
            """Simulate two requests finishing in one scheduler iteration."""
            out = []
            while engine.active:
                out.extend(fixtures.RollingEngine.step(engine))
            return out
        with patch.dict('sys.modules', fixtures.modules()), patch(
                'eval.query_guided_triple_extraction_pipeline.build_query_extraction_requests',
                return_value=({'a':'A', 'b':'B'}, {'A':['a'], 'B':['b']})), patch.object(engine, 'step', finish_all):
            groups = list(obj.extract_ready_groups([dict(source_id='A'), dict(source_id='B')],
                          stop_event=threading.Event(), trace=[]))
        self.assertEqual(len(groups), 1)
        self.assertEqual({r['source_id'] for r in groups[0]}, {'A', 'B'})


class GroupedPipeline(unittest.IsolatedAsyncioTestCase):
    """Keep grouped handoffs bounded by the configured answer size."""

    async def test_large_ready_group_splits_and_preserves_input_order(self):
        """A shared chunk can release many rows without oversized answer calls."""
        def ready(rows, **kwargs):
            """Release all records together, in reverse completion order."""
            yield [dict(row, triples='fact') for row in reversed(rows)]
        ext = types.SimpleNamespace(extract_ready_groups=ready, extract_stream=lambda *a, **k: None)
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=ext, batch_size=128)
        rows = [record(str(i)) for i in range(257)]
        for row in rows:
            row.pop('triples')
        sizes = []
        def decode(group, budget):
            """Return row IDs to expose any cross-record answer misalignment."""
            sizes.append(len(group))
            return [dict(generated_text=r['source_id'], generated_token_ids=[65], stop='eos') for r in group]
        with patch.object(pipe, '_generate_rows', decode):
            results = await pipe.agenerate_batch(rows)
        self.assertEqual(results, [str(i) for i in range(257)])
        self.assertEqual(sizes, [128,128,1])
        self.assertFalse(pipe._active)


if __name__ == '__main__':
    unittest.main()
