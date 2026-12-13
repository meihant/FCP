"""CPU checks for noisy biography inputs, padding and shared stage dispatch."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'experiments/noisy_evidence'))
import run_factscore as runner
from rank_passages import pad_ranked_hits


class NoisyFactScore(unittest.TestCase):
    """Check population preservation and delegation without loading GPU models."""

    def test_short_lists_preserve_ranked_prefix(self):
        for n in (1, 4, 18, 20):
            hits = [dict(id=str(i), text=str(i)) for i in range(n)]
            padded, repeats = pad_ranked_hits(hits)
            self.assertEqual(len(padded), 20)
            self.assertEqual(padded[:n], hits)
            self.assertEqual(len(repeats), 20-n)
            self.assertEqual([h['id'] for h in padded[n:]], [str(i % n) for i in range(20-n)])
            self.assertEqual(len(hits), n)
        self.assertEqual([x['source_rank'] for x in pad_ranked_hits(hits[:18])[1]], [1, 2])

    def test_empty_retrieval_rejected(self):
        with self.assertRaises(AssertionError):
            pad_ranked_hits([])

    def test_nested_inputs_keep_sample_and_golden_evidence(self):
        row = dict(source_id=349, topic='Deyverson', completion='Deyverson is',
                   context='Golden article.', context_sha256='original')
        hits, _ = pad_ranked_hits([dict(id=str(i), text='Passage '+str(i)) for i in range(18)])
        previous = row['context']
        for k in runner.KS:
            result = runner.augmented(row, hits, k)
            self.assertTrue(result['context'].startswith(previous))
            self.assertEqual(result['source_id'], 349)
            self.assertEqual(result['completion'], row['completion'])
            self.assertEqual(result['golden_context_sha256'], 'original')
            self.assertEqual(len(result['ranked_document_ids']), k)
            previous = result['context']

    def test_score_delegates_to_public_factscore(self):
        with patch.object(runner, 'ROOT', Path('/tmp/noisy-launch')), patch.object(runner.subprocess, 'run') as call:
            runner.public('score', 20, 'fcp', model='fcp')
        args = call.call_args.args[0]
        self.assertEqual(args[2], str(REPO/'experiments/factscore/run.py'))
        self.assertEqual(args[-4:], ['--stage', 'score', '--model', 'fcp'])
        self.assertTrue(call.call_args.kwargs['check'])

    def test_sealed_configuration_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(runner, 'ROOT', root), patch.object(runner, 'PLAN', root/'PLAN.json'):
                runner.save(runner.PLAN, dict(baseline_files={}))
                for k in runner.KS:
                    for method in ('vanilla', 'fcp'):
                        runner.save(runner.config_path(k, method), {})
                runner.seal()
                runner.verify()
                runner.save(runner.config_path(5, 'vanilla'), dict(changed=True))
                with self.assertRaises(AssertionError):
                    runner.verify()


if __name__ == '__main__':
    unittest.main()
