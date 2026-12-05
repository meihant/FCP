"""Check that the standalone LLM scoring utility dispatches to its actual server client."""
import importlib.util
import unittest
from unittest.mock import patch

AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ('numpy', 'rapidfuzz'))


@unittest.skipUnless(AVAILABLE, 'Install triple-quality requirements for the judge dispatch test')
class JudgeDispatchTests(unittest.TestCase):
    """Exercise the previously broken CLI dispatch without a server or model download."""

    def test_llm_dispatch_uses_configured_vllm_client(self):
        """A parsed LLM configuration must reach the client and return the score matrix."""
        from archive.triple_quality_eval.human_eval import triple_similarity_local as module
        args = module.build_arg_parser().parse_args([
            '--method', 'llm', '--llm_model', 'example/tokenizer',
            '--served-model', 'example-judge', '--judge-url', 'http://127.0.0.1:8008/v1/completions'])
        with patch.object(module, 'VLLMJudgeClient') as client:
            client.return_value.score_batch.return_value = [1.0]
            matrix = module.compute_similarity_matrix([('A', 'is', 'B')], [('A', 'is', 'B')], args)
        self.assertEqual(matrix.tolist(), [[1.0]])
        self.assertEqual(client.call_args.kwargs['model'], 'example-judge')
        self.assertEqual(client.call_args.kwargs['model_path'], 'example/tokenizer')
        self.assertTrue(client.call_args.kwargs['strict_outputs'])


if __name__ == '__main__':
    unittest.main()
