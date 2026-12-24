"""Test the Co-LMLM worker lifetime and scoring recovery without a GPU."""
import contextlib
import io
import os
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

from baseline.colmlm import generation
from eval import share


def record_worker(out, task, rows):
    """Save the worker PID for the parent to check after generation."""
    (out / 'pid').write_text(str(os.getpid()))
    if not rows:
        raise ValueError('no rows')


class CoLMLMRunner(unittest.TestCase):
    def setUp(self):
        """Load the launcher without changing the test process's paths or environment."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name).resolve()
        script = share.SHARED_ROOT / 'experiment/co-lmlm/run_colmlm_factscore.py'
        with patch.dict(os.environ), patch.object(sys, 'path', sys.path.copy()):
            self.runner = runpy.run_path(str(script))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_worker_exits_before_return_and_propagates_errors(self):
        """Use a real spawn worker for successful and failed generation."""
        isolated = self.runner['generate_isolated']
        with (patch.dict(isolated.__globals__, configure_nltk=None),
              patch.object(generation, 'generate', record_worker)):
            isolated(self.out, 'factscore', ['example'])
            pid = int((self.out / 'pid').read_text())
            self.assertNotEqual(pid, os.getpid())
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
            with self.assertRaisesRegex(ValueError, 'no rows'):
                isolated(self.out, 'factscore', [])

    def test_score_only_validates_and_reuses_predictions(self):
        """Bypass model preparation and reject changed prediction files before scoring."""
        main = self.runner['main']
        rows = [dict(source_id='0', topic='Alex', context='A', completion='Alex is')]
        receipt = dict(dataset='factscore', n=1)
        path = self.out / 'predictions.jsonl'
        path.write_text('{"source_id":"0","generated_text":" a scientist."}\n')
        digest = share.hash_file(path)
        share.write_json(self.out / 'completed.json', dict(
            passed=True, method='colmlm', n=1, predictions_sha256=digest))
        share.write_json(self.out / 'data_receipt.json', receipt)

        def score(command, check):
            """Emulate the scorer writing a verified result in the same output directory."""
            self.assertEqual(command[2:4], [str(share.EVALUATION_ROOT / 'evaluation.py'), str(path)])
            share.write_json(self.out / 'score.json', dict(
                n=1, predictions_sha256=digest, data=receipt, decisions=[None], factscore_percent=None))

        with (patch.dict(main.__globals__, load_topics=lambda: (rows, receipt)),
              patch.object(sys, 'argv', ['runner', '--score-only', str(self.out)]),
              patch.object(generation, 'main') as generate,
              patch('subprocess.run', side_effect=score) as run):
            main()
            main()
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'matching'):
                main()
            run.assert_called_once()
            generate.assert_not_called()
