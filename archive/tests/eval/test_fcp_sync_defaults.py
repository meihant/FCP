"""Guard the GPU-validated FCP scheduler and the public benchmark entrypoint."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

from eval.generation import FCPPipeline
import inference


class SyncDefaults(unittest.TestCase):
    """Exercise the real engine constructor without allocating a GPU."""

    def test_sync_scheduler_retains_graphs_and_policy(self):
        """Capture constructor options while keeping BF16, budget and seed fixed."""
        tokenizer = types.SimpleNamespace(eos_token_id=2)
        fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer),
            AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a, **k: types.SimpleNamespace(eos_token_id=2)))
        constructor = Mock(return_value=object())
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
                'transformers': fake_transformers, 'vllm': types.SimpleNamespace(LLM=constructor)}):
            pipeline = FCPPipeline.from_pretrained(Path(directory), records=[dict(triples='cached')])
        options = constructor.call_args.kwargs
        self.assertFalse(options['async_scheduling'])
        self.assertFalse(options['enforce_eager'])
        self.assertFalse(options['enable_prefix_caching'])
        self.assertEqual(options['dtype'], 'bfloat16')
        self.assertEqual(options['seed'], 42)
        self.assertEqual(options['max_num_seqs'], 128)
        self.assertEqual(options['max_model_len'], 4096)
        self.assertEqual(pipeline.eos_ids, {2})

    def test_root_routes_benchmark_config(self):
        """Preserve existing root benchmark calls after moving implementation."""
        for args in [['--config', 'assets.json', '--plan'], ['--config=assets.json', '--collect']]:
            run = Mock()
            with patch.dict(sys.modules, {'eval.benchmark': types.SimpleNamespace(main=run)}):
                inference.main(args)
            run.assert_called_once_with(args)

    def test_root_preserves_evidence_cli(self):
        """Keep the newer evidence-based CLI available through the same root."""
        args = ['--evidence-triples', 'triples', '--completion', 'The answer is']
        run = Mock()
        with patch.dict(sys.modules, {'eval.run_inference': types.SimpleNamespace(main=run)}):
            inference.main(args)
        run.assert_called_once_with(args)


if __name__ == '__main__':
    unittest.main()
