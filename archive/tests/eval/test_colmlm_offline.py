"""Exercise the Co-LMLM entrypoint and annotation cache without GPU inference."""
import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from baseline.colmlm import annotations, generation
from eval import share


class OfflineCoLMLM(unittest.TestCase):
    def setUp(self):
        """Build local fixtures with two source IDs and a small annotator identity."""
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / 'annotations'
        self.vendor = self.root / 'src'
        self.vendor.mkdir()
        self.annotator = self.root / 'annotator'
        share.write_json(self.annotator / 'config.json', {})
        (self.annotator / 'model.safetensors').touch()
        self.flags = ['--dataset', 'nq', '--vendor-src', str(self.vendor),
                      '--annotation-cache', str(self.cache)]
        self.rows = [dict(source_id=key, context='evidence ' + key, completion='The answer is')
                     for key in ('b', 'a')]
        self.data = (self.rows, dict(data_sha256='source', completion_version='v1'))
        self.enterContext(patch.dict(generation.CONFIG, checkpoint=None, out=None, annotator_model=None,
                                     representations=None))
        self.enterContext(patch.object(annotations, 'load_benchmark_arguments', return_value=self.data))
        self.enterContext(patch.object(annotations, 'build_runtime_records', side_effect=lambda rows, v: rows))
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def prepare(self):
        """Run a mock span annotator and exercise the actual cache writer."""
        annotate = Mock(return_value=['tagged b', 'tagged a'])
        with (patch.dict(sys.modules, {'baseline.colmlm.retrieval': SimpleNamespace(annotate_contexts=annotate)}),
              patch.object(generation, 'load_annotator', return_value='annotator') as load):
            generation.main(self.flags + ['--prepare-only', '--annotator-model', str(self.annotator)])
            generation.main(self.flags + ['--prepare-only'])
            load.assert_called_once()
        annotate.assert_called_once_with('annotator', ['evidence b', 'evidence a'], ['nq:b', 'nq:a'])

    def test_cache_and_alignment(self):
        """Plans are read-only. Reuse checks source order, IDs, content and file hashes."""
        generation.main(self.flags + ['--plan'])
        self.assertFalse(self.cache.exists())
        self.assertEqual(json.loads(self.output.getvalue())['missing'], 2)
        self.prepare()
        args = generation.build_generation_parser().parse_args(self.flags)
        args.dataset = 'nq'
        folder = self.cache / 'nq/colmlm'
        texts = annotations.read_annotations(folder, args, self.rows[::-1], self.data[1])
        self.assertEqual(texts, ['tagged a', 'tagged b'])
        with self.assertRaisesRegex(ValueError, 'evidence'):
            annotations.read_annotations(folder, args, [dict(r, context='changed') for r in self.rows], self.data[1])
        share.write_json(folder / 'rows.json', [])
        with self.assertRaisesRegex(ValueError, 'changed'):
            generation.main(self.flags + ['--plan'])

    def test_workers_and_automatic_output(self):
        """Check ordered workers, checkpoint isolation and shared official settings."""
        self.prepare()
        models = self.root / 'models'
        expected = {'gemma1b': 'Gemma-3-1B', 'smollm17b': 'SmolLM2-1.7B'}
        for model in expected.values():
            folder = models / f'Co-LMLM-{model}-20B-8k/checkpoints/20B'
            share.write_json(folder / 'config.json', {})
            (folder / 'model.safetensors').touch()
        calls = []

        def worker(command, **kwargs):
            """Run each worker through parsing and attachment, stopping before GPU generation."""
            with (patch.object(share, 'load_generation_data', return_value=self.data),
                  patch.object(generation, 'build_runtime_records', return_value=self.rows),
                  patch.object(share, 'run_generation') as run):
                generation.main(command[3:])
            args = run.call_args.args[0]
            rows = run.call_args.kwargs['prepare'](args, self.rows[1:], self.data[1])
            self.assertEqual(rows[0]['annotated_text'], 'tagged a')
            self.assertEqual(args.backend, 'official_hf')
            self.assertTrue(args.retrieval_only)
            self.assertFalse(args.show_examples)
            self.assertEqual(args.checkpoint.parent.parent.name, 'Co-LMLM-' + expected[args.architecture] + '-20B-8k')
            self.assertEqual(args.out.parts[-2:], (args.architecture, 'nq'))
            self.assertEqual(args.out.parents[2], self.root / 'results')
            self.assertEqual(args.decoding.repetition_penalty, 1.1)
            calls.append(args.architecture)
            share.write_json(args.out / 'completed.json', dict(n=2, alias_hit_percent=50))
            return subprocess.CompletedProcess(command, 0)

        with patch.object(subprocess, 'run', side_effect=worker):
            generation.main(self.flags + ['--checkpoint', str(models), '--architecture', *expected,
                                         '--retrieval-only', '--repetition-penalty', '1.1'])
        self.assertEqual(calls, list(expected))
        self.assertEqual(self.output.getvalue().count('Alias Hit=50.00%'), 2)

    def test_resume_retrieval_after_one_token(self):
        """A rolled back trigger masks one step only, leaving the last input uncached."""
        source = Path(generation.__file__).with_name('retrieval.py')
        cls = next(n for n in ast.parse(source.read_text()).body
                   if isinstance(n, ast.ClassDef) and n.name == 'ResumingRetrieverGenerator')
        call = Mock()
        ns = dict(_CappedRetrieverGenerator=type('Upstream', (), {'_call_generate': call}))
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(source), 'exec'), ns)
        generator = ns['ResumingRetrieverGenerator']()
        cache = Mock()
        cache.get_seq_length.return_value = 10
        ids = SimpleNamespace(shape=(1, 10))
        generator._call_generate(ids, 90, {3, 9}, [3], cache)
        cache.crop.assert_called_once_with(9)
        call.assert_called_once_with(ids, 1, {3, 9}, [3], cache)
        ids.shape = (1, 11)
        generator._call_generate(ids, 89, {9}, [3], cache)
        call.assert_called_with(ids, 89, {9}, [3], cache)
        cache.crop.assert_called_once_with(9)
        cache.get_seq_length.return_value = 12
        with self.assertRaisesRegex(ValueError, 'Cache exceeds'):
            generator._call_generate(ids, 89, set(), [3], cache)

    def test_frequency_penalty_skips_injections_and_prompt(self):
        """Count only visible answer tokens in the official segment processor."""
        import torch
        source = Path(generation.__file__).with_name('retrieval.py')
        helper = next(n for n in ast.parse(source.read_text()).body
                      if isinstance(n, ast.FunctionDef) and n.name == 'get_visible_answer_tokens')
        ns = {}
        exec(compile(ast.Module(body=[helper], type_ignores=[]), str(source), 'exec'), ns)
        model = SimpleNamespace(generate=lambda **kw: kw['logits_processor'][0])
        generator = SimpleNamespace(model=model, _prompt_len=2, tokenizer=SimpleNamespace(eos_token_id=0),
                                    ann_ids=SimpleNamespace(fact_start=1, fact_end=2))
        with patch.dict(sys.modules, {'baseline.colmlm.retrieval': SimpleNamespace(**ns)}):
            generation.add_frequency_penalty(generator, 0.5)
        processor = model.generate(logits_processor=[])
        scores = processor(torch.tensor([[3, 4, 3, 1, 4, 4, 2, 3]]), torch.zeros(1, 5))
        self.assertEqual(scores.tolist(), [[0, 0, 0, -1, 0]])
