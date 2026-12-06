"""Verify baseline method selection and preservation of shared evaluation guards."""
import contextlib
import importlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from eval.generation import build_generation_parser, generate_benchmark_answers

ARGUMENTS = ['--dataset', 'nq', '--architecture', 'smollm360m',
             '--checkpoint', 'model', '--out', 'results']


class BaselineGenerationCLI(unittest.TestCase):
    """Exercise actual CLI parsing without loading models or downloading data."""

    def test_entrypoints_select_their_method(self):
        """Inputs: baseline modules. Outputs: matching fixed-method shared calls."""
        for method in ('vanilla', 'kllm', 'colmlm'):
            entry = importlib.import_module(f'baseline.{method}.generation')
            with self.subTest(method=method), patch('eval.generation.generate_benchmark_answers') as run:
                entry.main(ARGUMENTS)
                run.assert_called_once_with(ARGUMENTS, method=method)
                self.assertEqual(build_generation_parser(method).parse_args(ARGUMENTS).method, method)

    def test_conflicting_methods_and_smoke_bypass_are_rejected(self):
        """Inputs: conflicting choices and bypass flags. Outputs: failure before data loading."""
        for method in ('vanilla', 'kllm', 'colmlm'):
            with self.subTest(method=method), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    build_generation_parser(method).parse_args(ARGUMENTS + ['--method', 'fcp'])
                with patch('eval.generation.load_benchmark_arguments') as load, self.assertRaises(ValueError):
                    generate_benchmark_answers(ARGUMENTS + ['--skip-smoke'], method=method)
                load.assert_not_called()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            build_generation_parser().parse_args(ARGUMENTS)
        self.assertEqual(build_generation_parser().parse_args(ARGUMENTS + ['--method', 'fcp']).method, 'fcp')

    def test_script_and_module_help_work_outside_repo(self):
        """Inputs: direct scripts and modules. Outputs: method-bound help from any directory."""
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as folder:
            for method in ('vanilla', 'kllm', 'colmlm'):
                for command in ([sys.executable, str(root / 'baseline' / method / 'generation.py'), '--help'],
                                [sys.executable, '-m', f'baseline.{method}.generation', '--help']):
                    result = subprocess.run(command, cwd=folder, env=dict(os.environ, PYTHONPATH=str(root)),
                                            text=True, capture_output=True, check=True)
                    self.assertIn('--method {' + method + '}', result.stdout)


if __name__ == '__main__':
    unittest.main()
