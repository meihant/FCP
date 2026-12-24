"""CPU tests for ordered batched text decoding in the local OpenFActScore adapter."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.factscore.batch_scoring import collect_prompts, fill_cache


class BatchTests(unittest.TestCase):
    def test_prompt_cache(self):
        """Collect repeated prompt keys once while keeping the original cache intact."""
        cache = {'old_0': ('cached', None)}
        stage = SimpleNamespace(lm=SimpleNamespace(cache_dict=cache))
        queue = collect_prompts(stage).lm.cache_dict
        self.assertIn('old_0', queue)
        for key in ('a_0', 'b_0', 'a_0'):
            self.assertNotIn(key, queue)
        self.assertEqual(list(queue.pending.values()), ['a', 'b'])
        self.assertIs(stage.lm.cache_dict, cache)
        self.assertEqual(fill_cache(stage.lm, SimpleNamespace(pending={}), 2), 0)

    def test_batch_boundaries(self):
        """Check left padding, output slicing, per-stage budgets and partial final batches."""
        try:
            import torch
            import tqdm
        except ImportError:
            self.skipTest('requires torch and tqdm')

        class Tokenizer:
            def __call__(self, prompts, **kwargs):
                """Left pad synthetic variable-length prompt IDs and return a mask."""
                width = max(map(len, prompts))
                ids = torch.tensor([[0] * (width - len(s)) + [len(s)] * len(s) for s in prompts])
                return dict(input_ids=ids, attention_mask=ids.ne(0).long())

            def batch_decode(self, ids, **kwargs):
                """Return all decoded IDs so any leaked prompt tokens fail the check."""
                return [str(row) for row in ids.tolist()]

        for mode, limit in [('afg', 128), ('afv', 3)]:
            with self.subTest(mode=mode):
                calls = []

                def generate(ids, attention_mask, max_new_tokens, **kwargs):
                    """Append one output ID per row and record the actual model batch."""
                    self.assertTrue(torch.equal(ids.ne(0).long(), attention_mask))
                    self.assertTrue(kwargs['do_sample'])
                    calls.append((len(ids), max_new_tokens))
                    return torch.cat([ids, ids[:, -1:]], dim=1)

                lm = SimpleNamespace(model=SimpleNamespace(device='cpu', generate=generate),
                                     logits=False, mode=mode, tokenizer=Tokenizer(), use_chat=False,
                                     add_n=0, cache_dict={}, save_cache=lambda: None)
                queue = SimpleNamespace(pending={'a_0': 'a', 'abc_0': 'abc', 'ab_0': 'ab'})
                with patch.object(tqdm, 'tqdm', lambda batches, **kw: batches):
                    self.assertEqual(fill_cache(lm, queue, 2), 2)
                self.assertEqual(lm.tokenizer.padding_side, 'left')
                self.assertEqual(calls, [(2, limit), (1, limit)])
                self.assertEqual([out[0] for out in lm.cache_dict.values()], ['[1]', '[3]', '[2]'])
