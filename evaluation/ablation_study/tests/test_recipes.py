"""Check the exported launch recipes without launching distributed training."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class RecipeTests(unittest.TestCase):
    """Keep the three nominal 2B training schedules aligned."""

    def test_all_variants_complete_at_9756(self):
        """Verify launch arguments use the same final step and effective batch size."""
        script = Path(__file__).resolve().parents[1] / 'run_training.sh'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / 'torchrun'
            executable.write_text('#!/usr/bin/env python3\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n')
            executable.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'],
                BASE_CONFIG=str(root / 'base'), TRAIN_WORK=str(root / 'work'),
                TRAIN_DATA=str(root / 'data'), TRAIN_OUTPUT=str(root / 'output'),
                DONOR_POOL=str(root / 'pool'), NNODES='1', NPROC_PER_NODE='8',
                PER_DEVICE_BATCH='16', GRAD_ACCUM='4')
            for variant in ['kllm', 'random-text', 'random-triple']:
                with self.subTest(variant=variant):
                    output = subprocess.check_output(['bash', str(script), variant], env=env, text=True)
                    args = json.loads(output)
                    self.assertEqual(args[args.index('--max_steps') + 1], '9756')
                    self.assertEqual(args[args.index('--learning_rate') + 1], '5e-4')
                    self.assertEqual(args[args.index('--per_device_train_batch_size') + 1], '16')
                    self.assertEqual(args[args.index('--gradient_accumulation_steps') + 1], '4')
                    self.assertEqual(args[args.index('--save_steps') + 1], '500')


if __name__ == '__main__':
    unittest.main()
