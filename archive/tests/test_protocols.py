"""CPU-only regression tests for selection, calibration, corpus filtering, and gold integrity."""
import ast
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

from archive.evaluation.context_faithfulness.evaluate import selected_ids, validate_rows
from archive.evaluation.context_faithfulness.calibration import calibrate
from archive.evaluation.context_faithfulness.prepare import normalize_rows, attach_rewrites
from archive.evaluation.parametric_knowledge_probing.cooccurrence import filter_relations
from archive.evaluation.parametric_knowledge_probing.rank import rank_record, validate_pools
from archive.evaluation.parametric_knowledge_probing.prepare import prepare_rows
from archive.evaluation.multi_hop_reasoning.prepare import stable_split, hotpot_rows
from archive.evaluation.factoid_qa.oracle_qa import exact_match, token_f1
from archive.evaluation.io import sha256


def score(identifier, true, counterfactual, context='absent'):
    """Construct a controlled answer-likelihood record for protocol tests."""
    return dict(id=identifier,target_true='Paris',target_new='Rome',nll_true=true,nll_cf=counterfactual,context_condition=context)


class ProtocolTests(unittest.TestCase):
    """Check independently specified edge cases that can change reported results."""

    def test_selection_direction_and_strict_ties(self):
        """Only lower original-answer NLL qualifies for the vanilla subset."""
        self.assertEqual(selected_ids([score('win',1,2),score('tie',1,1),score('lose',2,1)]),['win'])

    def test_intersection_uses_identical_ids_and_both_wins(self):
        """FCP failures remove rows from the intersection without changing vanilla-only."""
        vanilla=[score('a',1,2),score('b',1,3)]
        fcp=[score('a',2,1),score('b',1,2)]
        self.assertEqual(selected_ids(vanilla,fcp),['b'])
        with self.assertRaises(ValueError):
            selected_ids(vanilla,list(reversed(fcp)))

    def test_contextual_scores_cannot_select(self):
        """Reject context leakage into the closed-book selection step."""
        with self.assertRaises(ValueError):
            selected_ids([score('a',1,2,'present')])

    def test_nonfinite_and_mismatched_answers_rejected(self):
        """Reject invalid likelihoods and accidental pairing across different targets."""
        with self.assertRaises(ValueError):
            selected_ids([score('a',math.nan,2)])
        with self.assertRaises(ValueError):
            selected_ids([score('a',1,2)],[dict(score('a',1,2),target_true='Lyon')])

    def test_calibration_binary_softmax_and_tie(self):
        """Check analytical probabilities for equal logits and a log(3) margin."""
        rows=[score('a',math.log(3),0,'present'),score('b',0,0,'present')]
        summary,details,bins=calibrate(rows,n_bins=4)
        self.assertAlmostEqual(details[0]['confidence'],0.75)
        self.assertEqual(details[1]['confidence'],0.5)
        self.assertFalse(details[1]['correct'])
        self.assertEqual(summary['accuracy'],0.5)
        self.assertAlmostEqual(summary['ece'],0.375)
        self.assertEqual(sum(item['n'] for item in bins),2)

    def test_calibration_extreme_logits_remain_finite(self):
        """Large NLL margins must not overflow the softmax computation."""
        summary,details,_=calibrate([score('a',10000,0,'present')])
        self.assertEqual(details[0]['confidence'],1)
        self.assertEqual(summary['ece'],0)

    def test_empty_calibration_is_undefined_not_perfect(self):
        """An empty subset must not misleadingly report zero ECE or perfect accuracy."""
        summary,_,_=calibrate([])
        self.assertIsNone(summary['accuracy'])
        self.assertIsNone(summary['ece'])

    def test_cooccurrence_threshold_is_strict_and_pools_are_relation_local(self):
        """Exclude count 50 and prevent objects leaking across relations."""
        rows=[dict(id=str(i),dataset='test',subject='S',relation=rel,object=obj,document_count=count)
              for i,(rel,obj,count) in enumerate([('r','A',50),('r','B',51),('r','C',52),('s','D',60)])]
        kept=filter_relations(rows)
        self.assertEqual([row['object'] for row in kept],['B','C','D'])
        self.assertEqual([item['text'] for item in kept[0]['candidates']],['B','C'])
        self.assertEqual([item['text'] for item in kept[2]['candidates']],['D'])
        self.assertEqual(len(filter_relations(rows,49)),4)

    def test_rank_uses_mean_nll_instead_of_total(self):
        """A longer answer may rank first despite a larger summed NLL."""
        row=dict(id='x',relation='r',gold={'text':'long answer'},candidates=[{'text':'short'},{'text':'long answer'}])
        result=rank_record(row,[dict(avg_nll=2,sum_nll=2),dict(avg_nll=1,sum_nll=3)])
        self.assertTrue(result['correct'])

    def test_rank_tie_matches_stable_candidate_order(self):
        """Record ties explicitly while preserving the original deterministic rank rule."""
        row=dict(id='x',relation='r',gold={'text':'B'},candidates=[{'text':'A'},{'text':'B'}])
        result=rank_record(row,[dict(avg_nll=1),dict(avg_nll=1)])
        self.assertEqual(result['rank'],2)
        self.assertTrue(result['top_tie'])

    def test_mixed_relation_pools_rejected(self):
        """Same-relation rows must use the same ordered entity pool."""
        row=dict(id='a',relation='r',gold={'text':'A'},candidates=[{'text':'A'}])
        with self.assertRaises(ValueError):
            validate_pools([row,dict(row,id='b',candidates=[{'text':'A'},{'text':'B'}])])

    def test_myriad_requires_one_object_uri(self):
        """Exclude ambiguous relations and non-final answer slots before corpus counting."""
        good=dict(sub_ent='S',rel_uri='r',obj_ents=['O'],obj_uris=['u'],template='[X] likes [Y].')
        rows=list(prepare_rows('myriadlama',[good,dict(good,obj_uris=['u','v']),dict(good,template='[Y] likes [X]')]))
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['query'],'S likes')

    def test_qa_reference_aliases_and_f1(self):
        """Verify normalized exact match and max-reference token-overlap F1."""
        self.assertTrue(exact_match('The Eiffel Tower!',['Eiffel Tower']))
        self.assertAlmostEqual(token_f1('red blue',['red green']),0.5)
        self.assertEqual(token_f1('',['red']),0)

    def test_reasoning_split_is_order_independent(self):
        """Dataset iteration order must not change train/test membership."""
        rows=[{'id':str(i)} for i in range(100)]
        left=stable_split(rows);right=stable_split(list(reversed(rows)))
        self.assertEqual({r['id'] for r in left[0]},{r['id'] for r in right[0]})
        self.assertFalse({r['id'] for r in left[0]} & {r['id'] for r in left[1]})

    def test_hotpot_keeps_full_paragraphs(self):
        """Preserve non-cited sentences inside a supporting paragraph."""
        raw=dict(id='x',question='Q',answer='A',context={'title':['T'],'sentences':[['First.','Second.']]},supporting_facts={'title':['T'],'sent_id':[1]})
        self.assertEqual(next(hotpot_rows([raw],'validation'))['context'],'First.Second.')

    def test_released_consensus_matches_votes_and_hashes(self):
        """Verify all 60 documents, 1,951 labels, and 1,684 majority-positive triples."""
        root=Path(__file__).resolve().parents[2]/'archive/triple_quality_eval/human_eval/data'
        manifest=json.loads((root/'manifest.json').read_text())
        total=positive=0
        self.assertEqual(len(manifest['documents']),60)
        for identifier in manifest['documents']:
            self.assertTrue((root/'texts'/f'{identifier}.txt').is_file())
            with (root/'annotations'/f'{identifier}.tsv').open() as stream:
                rows=list(csv.DictReader(stream,delimiter='\t'))
            total+=len(rows)
            for row in rows:
                self.assertEqual(int(row['majority_correct']),int(int(row['positive_votes'])>=2))
                positive+=int(row['majority_correct'])
            self.assertEqual(sha256(root/'gold'/f'{identifier}_gold.tsv'),manifest['gold_sha256'][str(identifier)])
        self.assertEqual((total,positive),(1951,1684))

    def test_all_functions_have_docstrings(self):
        """Keep function documentation mandatory for every released Python source."""
        root=Path(__file__).resolve().parents[2]
        for path in root.rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    self.assertTrue(ast.get_docstring(node),f'{path.relative_to(root)}:{node.lineno}')


if __name__=='__main__':
    unittest.main()
