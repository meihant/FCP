"""Regress the scorer environment leaking into vLLM extraction initialization."""
import os
from pathlib import Path
import runpy
import sys
import types
import unittest
from unittest.mock import patch

RUNNER = Path(__file__).resolve().parents[3]/'experiments/factscore/run.py'


class StageEnvironment(unittest.TestCase):
    """Exercise the actual CLI dispatcher before its GPU module import."""

    def run_stage(self, stage, inherited):
        """Capture the environment seen by configuration and the delegated stage."""
        observed = []
        protocol = types.ModuleType('protocol')
        protocol.MODELS = [dict(name='fcp')]

        def configure(path):
            """Reproduce the public scorer default while observing dispatch order."""
            os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
            observed.append(os.environ['TORCHDYNAMO_DISABLE'])

        def execute(*args, **kwargs):
            """Record what a GPU stage sees when it begins importing its runtime."""
            observed.append(os.environ['TORCHDYNAMO_DISABLE'])

        protocol.configure = configure
        protocol.verify_lock = lambda: None
        module = types.SimpleNamespace(extract=execute, score=execute, run=execute)
        argv = [str(RUNNER), '--config', '/unused/config.json', '--stage', stage]
        if stage != 'extract':
            argv += ['--model', 'fcp']
        with patch.dict(os.environ, {}, clear=True):
            if inherited is not None:
                os.environ['TORCHDYNAMO_DISABLE'] = inherited
            with patch.dict(sys.modules, {'protocol': protocol}), patch.object(sys, 'argv', argv), patch('importlib.import_module', return_value=module):
                runpy.run_path(str(RUNNER), run_name='__main__')
        return observed

    def test_extract_overrides_inherited_disable(self):
        self.assertEqual(self.run_stage('extract', '1'), ['0', '0'])

    def test_extract_overrides_default_disable(self):
        self.assertEqual(self.run_stage('extract', None), ['0', '0'])

    def test_scoring_stays_disabled(self):
        for stage in ('score', 'score-smoke'):
            self.assertEqual(self.run_stage(stage, None), ['1', '1'])

    def test_generation_policy_unchanged(self):
        self.assertEqual(self.run_stage('generate', None), ['1', '1'])


if __name__ == '__main__':
    unittest.main()
