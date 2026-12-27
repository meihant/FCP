"""Check text/triple CLI routing without model downloads or GPU allocation."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import inference
from eval import run_inference


class InferenceCLI(unittest.TestCase):
    """Keep the two evidence modes on their intended shared pipeline paths."""

    def test_text_extracts_and_triples_skip_the_extractor(self):
        """Load two models for raw text and only the answer model for supplied triples."""
        triple = '[Start]Marie Curie[Mid-SR]place_of_birth[Mid-RO]Warsaw[End]'
        for text_mode in (True, False):
            with self.subTest(text_mode=text_mode), tempfile.TemporaryDirectory() as folder:
                argv = ['--completion', 'Marie Curie was born in', '--work-dir', folder]
                argv += (['--evidence-text', 'Marie Curie was born in Warsaw.']
                         if text_mode else ['--evidence-triples', triple])
                with patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()), \
                        patch.object(run_inference, 'resolve_model_directory', return_value=Path(folder)) as resolve, \
                        patch('eval.generation.FCPPipeline.from_pretrained') as factory:
                    pipeline = factory.return_value.__enter__.return_value
                    pipeline.generate_batch.return_value = [dict(generated_text=' Warsaw')]
                    result = inference.main(argv)
                    self.assertEqual(resolve.call_count, 2 if text_mode else 1)
                    self.assertEqual(factory.call_args.kwargs['reuse_triples'], not text_mode)
                    self.assertEqual(factory.call_args.kwargs['extractor_model'], Path(folder) if text_mode else None)
                    record = pipeline.generate_batch.call_args.args[0][0]
                    self.assertNotIn('question', record)
                    self.assertEqual(record['completion'], 'Marie Curie was born in')
                    self.assertEqual('triples' in record, not text_mode)
                    self.assertEqual(result['generated_text'], ' Warsaw')

    def test_invalid_evidence_fails_before_loading(self):
        """Reject empty text and malformed triple serialization at argument parsing."""
        for argv in (['--evidence-text', '  '], ['--evidence-triples', 'not a triple']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run_inference.parse_args(argv + ['--completion', 'Answer'])

    def test_existing_benchmark_cli_is_forwarded(self):
        """Preserve the benchmark entrypoint for existing --config command lines."""
        with patch('eval.benchmark.main') as main:
            inference.main(['--config', 'assets.json', '--out', 'results'])
            main.assert_called_once_with(['--config', 'assets.json', '--out', 'results'])

    def test_direct_invocation_uses_downloaded_model_names(self):
        """Use the same local model layout even when run.sh has not set model overrides."""
        with patch.dict(os.environ, {}, clear=True), patch.dict(inference.CONFIG, extractor=None, reranker=None):
            args = inference.parse_args(['Who wrote Hamlet?'])
        models = inference.WORK / 'models'
        self.assertEqual(args.checkpoint, models / 'FCP-360M')
        self.assertEqual(args.extractor, models / 'Qwen3-8B')
        self.assertEqual(args.reranker, models / 'Qwen3-Reranker-4B')
