"""CPU checks for per-question vLLM retrieval and visible token budgets."""
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from baseline.colmlm import vllm_decoder as decoder
from eval.share import GenerationPipeline, DecodingOptions


class Index:
    def __init__(self, identity, values):
        self.identity = identity
        self.values = iter(values)
        self.calls = []

    def search(self, vector, top_k, similarity_threshold):
        assert (vector, top_k, similarity_threshold) == (self.identity, 1, 0.7)
        value = next(self.values)
        hits = [NS(text_value=value, metadata=dict(question_index_id=self.identity))] if value else []
        self.calls.append([dict(value=value)] if value else [])
        return hits


class CoVllm(unittest.TestCase):
    def run_batch(self, batches, indexes, window=24, budget=3):
        def generate(inputs, sampling_params, use_tqdm):
            self.trace.append((inputs, sampling_params))
            return [NS(finished=True, prompt_token_ids=p['prompt_token_ids'],
                       outputs=[NS(token_ids=ids, finish_reason='stop' if ids and ids[-1] in (0, 1) else 'length')])
                    for p, ids in zip(inputs, next(steps), strict=True)]

        steps = iter(batches)
        self.trace = []
        tok = NS(encode=lambda text, **kw: list(text), decode=lambda ids, **kw: str(ids), pad_token_id=0)
        ck = NS(tokenizer=tok, token_ids=NS(fact_start=1, fact_end=2), model=None)
        engine = GenerationPipeline(NS(generate=generate), tok, {0}, backend='vllm', window=window,
                                    decoding=DecodingOptions(temperature=0.7, top_p=0.9))
        with patch.dict(sys.modules, {'vllm': NS(SamplingParams=NS)}), patch.object(
                decoder, 'query_vectors', side_effect=lambda model, seqs, pad: [s[0] for s in seqs]):
            return decoder.generate_batch(engine, ck, [[x.identity] for x in indexes], indexes, budget)

    def test_mixed_prompts_and_resumption(self):
        a, b = Index(8, [None, [51, 52]]), Index(9, [[53]])
        first, second = self.run_batch([[[1], [11, 1]], [[12], [0]], [[1]], [[13, 14]]], [a, b])
        self.assertEqual(first['retrieval_success'], [False, True])
        self.assertEqual(first['content_tokens'], [12, 13, 14])
        self.assertEqual(second['content_tokens'], [11])
        self.assertEqual(self.trace[1][0][1]['prompt_token_ids'], [9, 11, 1, 53, 2])
        self.assertEqual(self.trace[3][0][0]['prompt_token_ids'], [8, 12, 1, 51, 52, 2])
        retry = self.trace[1][1][0]
        self.assertEqual((retry.max_tokens, retry.logit_bias[1]), (1, -100))
        self.assertNotIn(1, self.trace[2][1][0].logit_bias)
        self.assertEqual((retry.temperature, retry.top_p), (0.7, 0.9))

    def test_window_reserves_visible_answer(self):
        answer, = self.run_batch([[[1]], [[5]], [[6, 7]]], [Index(8, [[52]])], window=4)
        self.assertEqual(answer['budget_rejected'], 1)
        self.assertEqual(answer['raw_generated_tokens'], [5, 6, 7])

    def test_invalid_outputs(self):
        for invalid in ([1, 3], [2], [0, 5], [3, 4, 5, 6], []):
            with self.subTest(ids=invalid), self.assertRaises((ValueError, RuntimeError)):
                self.run_batch([[invalid]], [Index(8, [])])

    def test_query_vectors_are_left_padded(self):
        import torch
        def forward(input_ids, attention_mask, position_ids, **kwargs):
            self.assertEqual(input_ids.tolist(), [[0, 1], [5, 1]])
            self.assertEqual(attention_mask.tolist(), [[0, 1], [1, 1]])
            self.assertEqual(position_ids.tolist(), [[0, 0], [0, 1]])
            return NS(last_hidden_state=position_ids.unsqueeze(-1))
        model = NS(device='cpu', base_model=forward)
        result = decoder.query_vectors(model, [[1], [5, 1]], 0)
        self.assertEqual([v.item() for v in result], [0, 1])
