"""CPU failure gates for the independent Inside-Out candidate-ranking experiment."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / 'experiments/inside_out'
sys.path.insert(0, str(SOURCE))
from probing import cached_result, knowledge_score, read_json, select_training_pair
from prepare_dataset import build_probe_population, completion_prefix


class InsideOutTests(unittest.TestCase):
    """Exercise ranking, immutable resume and leakage/frequency boundaries."""

    def test_strict_ties(self):
        """Require ties to contribute zero rather than AUC's half-credit."""
        self.assertEqual(knowledge_score([1., 1., 0.], [True, False, False]), 0.5)

    def test_multiple_gold_negative(self):
        """Skip a second correct alias when selecting the hardest incorrect candidate."""
        pair = select_training_pair({'fact_id': 'f', 'object_key': 'a', 'gold': {'text': 'A'}}, ['A', 'A!', 'B'], [0., 1., 2.])
        self.assertEqual(pair['negative_index'], 2)

    def test_wrong_top1_not_training(self):
        """Reject facts whose most likely candidate is incorrect."""
        self.assertIsNone(select_training_pair({'fact_id': 'f', 'object_key': 'a', 'gold': {'text': 'A'}}, ['A', 'B'], [1., 0.]))

    def test_stable_top1_tie(self):
        """Resolve equal NLL using original candidate order."""
        row = {'fact_id': 'f', 'object_key': 'a', 'gold': {'text': 'A'}}
        self.assertIsNotNone(select_training_pair(row, ['A', 'B'], [0., 0.]))
        self.assertIsNone(select_training_pair(row, ['B', 'A'], [0., 0.]))

    def test_cached_resume_and_rejections(self):
        """Require matching identity/content and never rerun a valid cached producer."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'result.json'
            signature = {'version': 1}
            self.assertEqual(cached_result(path, signature, lambda: {'value': 3}), {'value': 3})
            with patch('builtins.print', side_effect=AssertionError('producer rerun')):
                self.assertEqual(cached_result(path, signature, lambda: print('bad')), {'value': 3})
            with self.assertRaises(AssertionError):
                cached_result(path, {'version': 2}, lambda: None)
            saved = read_json(path); saved['value']['value'] = 4
            path.write_text(json.dumps(saved))
            with self.assertRaises(AssertionError):
                cached_result(path, signature, lambda: None)

    def test_template_requires_answer_final(self):
        """Reject prefixes with a suffix that changes the answer-final completion."""
        self.assertEqual(completion_prefix('[X] wrote [Y].', 'S'), 'S wrote')
        self.assertIsNone(completion_prefix('[X] wrote [Y] in Paris.', 'S'))

    def test_population_no_frequency_cutoff_no_leakage_fixed_pool(self):
        """Include low/unknown-frequency training facts while preserving held-out subjects and pools."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            templates = [{'template': t} for t in ['[X] wrote [Y].', '[X] authored [Y].', 'The author [X] wrote [Y].']]
            old = []
            recall = []
            for subject, split, count in [('Train', 'train', 600), ('Valid', 'validation', 600), ('Test', 'test', 401), ('Boundary', 'test', 400)]:
                row = dict(id=subject, fact_id=subject, subject=subject, subject_key=subject.lower(), object_key='a',
                           dataset='trex', relation='R', query=subject+' wrote', gold={'text':'A'}, split=split, cooccurrence_document_count=count)
                old.append(row)
                recall.append(dict(row, candidates=['A','B'], phrases=[dict(t, query=completion_prefix(t['template'],subject)) for t in templates]))
            payloads = {'facts.json':old, 'pools.json':{'trex':{'R':['A','B']}}, 'templates.json':{'trex':{'R':templates}}}
            for name, value in payloads.items():
                (root/name).write_text(json.dumps(value))
            (root/'recall.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in recall))
            frequency = [dict(dataset='trex',subject='Low',object='A',document_count=0)]
            (root/'frequency.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in frequency))
            config={'evaluation_threshold':400,'data':dict(facts=str(root/'facts.json'),candidate_pools=str(root/'pools.json'),
                    templates=str(root/'templates.json'),frequencies=str(root/'frequency.jsonl'),source_dir=str(root),recall={'trex':str(root/'recall.jsonl')})}
            source=[('trex',s,'R',a) for s,a in [('Low','A'),('Unknown','A'),('Test','A'),('Valid','B'),('Outside','C')]]
            with patch('prepare_dataset.iter_source_facts', return_value=iter(source)):
                data=build_probe_population(config)
            self.assertEqual({r['subject'] for r in data['train']},{'Low','Unknown'})
            self.assertEqual([r['subject'] for r in data['test']],['Test'])
            self.assertEqual([r['id'] for r in data['recall']['trex']],['Train','Valid','Test'])
            self.assertEqual(data['audit']['training_frequency_le50'],1)
            self.assertEqual(data['audit']['training_frequency_unknown'],1)
            self.assertEqual(data['pools'],{'trex':{'R':['A','B']}})
            # Strict threshold is applied to the same deduplicated population,
            # including the 400/401 boundary and unknown-frequency exclusion.
            frequency += [dict(dataset='trex', subject=s, object='A', document_count=n)
                          for s, n in [('AtCutoff', 400), ('AboveCutoff', 401)]]
            (root/'frequency.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in frequency))
            source += [('trex', s, 'R', 'A') for s in ['AtCutoff', 'AboveCutoff']]
            with patch('prepare_dataset.iter_source_facts', return_value=iter(source)):
                unfiltered = build_probe_population(config)
            config['training_frequency_threshold'] = 400
            with patch('prepare_dataset.iter_source_facts', return_value=iter(source)):
                filtered = build_probe_population(config)
            self.assertEqual([r['subject'] for r in filtered['train']], ['AboveCutoff'])
            self.assertEqual(filtered['audit']['training_frequency_unknown_excluded'], 1)
            self.assertEqual(filtered['audit']['training_frequency_at_or_below_threshold_excluded'], 2)
            self.assertEqual(filtered['train'], [r for r in unfiltered['train']
                             if r['cooccurrence_document_count'] is not None and r['cooccurrence_document_count'] > 400])
            for field in ['validation', 'test', 'recall', 'pools']:
                self.assertEqual(filtered[field], unfiltered[field])
            for invalid in [-1, True, 400.5, '400']:
                with self.subTest(invalid=invalid), self.assertRaises(AssertionError):
                    build_probe_population(dict(config, training_frequency_threshold=invalid))


    def test_source_does_not_depend_on_private_cluster_paths(self):
        """Keep portable experiment Python files independent of private filesystem locations."""
        for path in SOURCE.glob('*.py'):
            self.assertNotIn('/cluster/',path.read_text())


if __name__ == '__main__':
    unittest.main()
