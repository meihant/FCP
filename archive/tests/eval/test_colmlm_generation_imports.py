"""Regression checks for launchers whose common module shadows Co-LMLM."""
import importlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from baseline.colmlm.generation import prepare_generation_dependencies


class GenerationDependencyImports(unittest.TestCase):
    def setUp(self):
        """Create a minimal upstream package with its required registration API."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.vendor = Path(self.temp.name).resolve()
        (self.vendor / 'lmlm').mkdir()
        (self.vendor / 'common.py').write_text(
            'calls = 0\ndef register_pyrallis_encoders():\n'
            '    global calls\n    calls += 1\n    return calls\n')
        self.old_path = list(sys.path)
        self.addCleanup(lambda: sys.path.__setitem__(slice(None), self.old_path))

    def test_existing_launcher_common_is_preserved(self):
        """An imported launcher retains its identity and data across activation."""
        caller = types.ModuleType('common')
        caller.OUT = 'launcher-output'
        with patch.dict(sys.modules, {'common': caller}):
            prepare_generation_dependencies(self.vendor)
            from common import register_pyrallis_encoders
            self.assertIs(sys.modules['common'], caller)
            self.assertEqual(caller.OUT, 'launcher-output')
            self.assertEqual(register_pyrallis_encoders(), 1)
            prepare_generation_dependencies(self.vendor)
            self.assertIs(caller.register_pyrallis_encoders, register_pyrallis_encoders)
            self.assertEqual(register_pyrallis_encoders(), 2)
            self.assertEqual(sys.path.count(str(self.vendor)), 1)

    def test_fresh_process_resolves_upstream_common(self):
        """Without a cached caller module the vendor path wins normal imports."""
        with patch.dict(sys.modules):
            sys.modules.pop('common', None)
            prepare_generation_dependencies(self.vendor)
            common = importlib.import_module('common')
            self.assertEqual(Path(common.__file__), self.vendor / 'common.py')
            self.assertEqual(common.register_pyrallis_encoders(), 1)

    def test_missing_vendor_fails_before_path_mutation(self):
        """An invalid dependency must not silently modify import search paths."""
        before = list(sys.path)
        with self.assertRaises(FileNotFoundError):
            prepare_generation_dependencies(self.vendor / 'absent')
        self.assertEqual(sys.path, before)

    def test_shared_evaluation_delegates_to_generation_entrypoint(self):
        """The common evaluation route uses the method-owned compatibility helper."""
        from eval.share import activate_colmlm_dependency
        with patch.dict('os.environ', {'NLTK_DATA': self.temp.name}), patch(
            'baseline.colmlm.generation.prepare_generation_dependencies',
            return_value=self.vendor) as activate:
            self.assertEqual(activate_colmlm_dependency(self.vendor), self.vendor)
            activate.assert_called_once_with(self.vendor)


if __name__ == '__main__':
    unittest.main()
