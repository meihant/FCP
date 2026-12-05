"""Verify bounded answer coalescing without timing-dependent sleeps."""
import asyncio
import types
import unittest
from unittest.mock import AsyncMock, Mock, patch

from eval.generation import FCPPipeline, _collect_answer_batch
from test_fcp_vllm import Tokenizer


class AnswerBatching(unittest.IsolatedAsyncioTestCase):
    """Protect full-batch, tail and fixed-deadline flushing."""

    async def test_full_batch_flushes_without_waiting(self):
        """Ready rows fill the batch immediately and leave later rows queued."""
        queue = asyncio.Queue()
        for row in ('b', 'c', 'd'):
            queue.put_nowait([row])
        with patch('eval.generation.asyncio.wait_for', side_effect=AssertionError('must not wait')):
            group, finished = await _collect_answer_batch(queue, ['a'], 3, 10)
        self.assertEqual(group, ['a', 'b', 'c'])
        self.assertFalse(finished)
        self.assertEqual(queue.get_nowait(), ['d'])

    async def test_tail_flushes_on_end_of_input(self):
        """End-of-input flushes a partial batch without waiting for its deadline."""
        queue = asyncio.Queue()
        queue.put_nowait(['b'])
        queue.put_nowait(None)
        with patch('eval.generation.asyncio.wait_for', side_effect=AssertionError('must not wait')):
            self.assertEqual(await _collect_answer_batch(queue, ['a'], 128, 10), (['a', 'b'], True))

    async def test_arrivals_do_not_reset_deadline(self):
        """Later arrivals consume the original 10 ms window instead of extending it."""
        queue = Mock()
        queue.get_nowait.side_effect = asyncio.QueueEmpty
        queue.get = AsyncMock(side_effect=[['b'], ['c']])
        timeouts = []
        async def deliver(awaitable, timeout):
            """Record requested wait budgets and deliver two simulated arrivals."""
            timeouts.append(timeout)
            return await awaitable
        clock = types.SimpleNamespace(perf_counter=Mock(side_effect=[0, 0.001, 0.006, 0.011]))
        with patch('eval.generation.time', clock), patch('eval.generation.asyncio.wait_for', deliver):
            group, finished = await _collect_answer_batch(queue, ['a'], 128, 10)
        self.assertEqual(group, ['a', 'b', 'c'])
        self.assertFalse(finished)
        self.assertEqual(len(timeouts), 2)
        self.assertAlmostEqual(timeouts[0], .009)
        self.assertAlmostEqual(timeouts[1], .004)

    async def test_timeout_flushes_partial_batch(self):
        """A stalled producer must not prevent answering the available record."""
        queue = asyncio.Queue()
        group, finished = await _collect_answer_batch(queue, ['a'], 128, 1)
        self.assertEqual(group, ['a'])
        self.assertFalse(finished)
        self.assertEqual(len(queue._getters), 0)

    async def test_zero_wait_preserves_immediate_mode(self):
        """Zero waits only for the initial record and drains already-ready peers."""
        queue = asyncio.Queue()
        queue.put_nowait(['b'])
        with patch('eval.generation.asyncio.wait_for', side_effect=AssertionError('must not wait')):
            self.assertEqual(await _collect_answer_batch(queue, ['a'], 128, 0), (['a', 'b'], False))

    def test_invalid_delay_rejected_before_loading(self):
        """Negative, nonfinite and nonnumeric delays fail before loading models."""
        for value in (-1, float('inf'), float('nan'), True, '10'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'answer_batch_wait_ms'):
                FCPPipeline.from_pretrained('/unused', answer_batch_wait_ms=value)
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf')
        self.assertEqual(pipe.answer_batch_wait_ms, 20)


if __name__ == '__main__':
    unittest.main()
