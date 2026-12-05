"""Offline contract checks for human migration and the two-metric LLM judge workflow."""
import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from archive.triple_quality_eval.human_eval.prepare_run import prepare_run
from archive.triple_quality_eval.llm_judge_eval.prepare_sample import prepare_rows
from archive.triple_quality_eval.llm_judge_eval.native_metrics import metric_inputs
from archive.triple_quality_eval.llm_judge_eval.recall_replay import extract_json
from archive.triple_quality_eval.llm_judge_eval.verdict_audit import audit_precision
from archive.triple_quality_eval.llm_judge_eval.run_judges import METRICS, run_rows, summarize

FACT = '[Start]A[Mid-SR]is_a[Mid-RO]B[End]'


def nli_call(verdicts, expected=None):
    """Construct a native precision trace with explicit source and response claims."""
    return dict(metric='factual_precision', messages=[[dict(content='input: '+json.dumps(
        dict(context='source text', statements=expected or [v['statement'] for v in verdicts]))) ]],
        generations=[[dict(text=json.dumps(dict(statements=verdicts))) ]])


class TripleQualityTests(unittest.TestCase):
    """Prevent metric direction changes, silent retry inflation, and lost human resources."""

    def test_metric_inputs_have_exactly_precision_and_source_recall(self):
        """Never feed original text as retrieved context when measuring source recall."""
        row = dict(text='source text', response='rendered triples', user_input='extract facts')
        inputs = metric_inputs(row)
        self.assertEqual(set(inputs), {'factual_precision', 'context_recall'})
        self.assertEqual(tuple(inputs), METRICS)
        self.assertEqual(inputs['factual_precision'], dict(response='rendered triples', reference='source text'))
        self.assertEqual(inputs['context_recall']['retrieved_contexts'], ['rendered triples'])
        self.assertEqual(inputs['context_recall']['reference'], 'source text')

    def test_native_precision_uses_tp_and_fp(self):
        """Reproduce native precision with rounding and reject a mismatched stored score."""
        verdicts = [dict(statement=str(i), verdict=v) for i, v in enumerate([1, 0, 1])]
        call = nli_call(verdicts)
        value, audit = audit_precision(dict(text='source text'), [call], 0.67)
        self.assertEqual(value, .67)
        self.assertEqual((audit['tp'], audit['fp']), (2, 1))
        with self.assertRaisesRegex(ValueError, 'reproduction'):
            audit_precision(dict(text='source text'), [call], .5)
        call['metric'] = 'coverage'
        self.assertEqual(audit_precision(dict(text='source text'), [call])[0], .67)

    def test_precision_cardinality_and_wording(self):
        """Reject missing verdicts while retaining same-length wording warnings."""
        verdicts = [dict(statement='paraphrase', verdict=1)]
        _, audit = audit_precision(dict(text='source text'), [nli_call(verdicts, ['original'])])
        self.assertTrue(audit['wording_warning'])
        with self.assertRaisesRegex(ValueError, 'cardinality'):
            audit_precision(dict(text='source text'), [nli_call(verdicts, ['one', 'two'])])

    def test_json_parser_keeps_braces_inside_strings(self):
        """Recover complete classifications despite unmatched braces in quoted statements."""
        obj = dict(classifications=[dict(statement='A contains } and [', reason='present', attributed=1),
                                   dict(statement='B', reason='absent', attributed=0)])
        self.assertEqual(json.loads(extract_json('```json\n'+json.dumps(obj)+'\n``` trailing')), obj)

    def test_preparation_keeps_duplicates_and_frozen_rendering(self):
        """Preserve duplicates and preexisting response text used by historical judges."""
        rows = list(prepare_rows([dict(id='a', facts=FACT+'\n'+FACT, text='source text')]))
        self.assertEqual(rows[0]['response'], 'A is a B.\nA is a B.')
        self.assertEqual(rows[0]['triple_count'], 2)
        self.assertEqual(list(prepare_rows([dict(rows[0], response='frozen')]))[0]['response'], 'frozen')
        malformed = list(prepare_rows([dict(facts='unparsed nonempty facts', text='source')]))[0]
        self.assertEqual(malformed['response'], malformed['facts'])
        with self.assertRaises(ValueError):
            list(prepare_rows([dict(id='../escape', facts=FACT, text='source')]))
        with self.assertRaises(ValueError):
            list(prepare_rows([dict(facts='', text='source')]))

    def test_human_data_survives_new_package_path(self):
        """Prepare the original sixty-document gold set from the new public module path."""
        with tempfile.TemporaryDirectory() as directory:
            manifest = prepare_run(Path(directory)/'run')
            self.assertEqual(len(manifest['documents']), 60)
            self.assertEqual(manifest['gold_triples'], 1684)

    def test_retry_only_failures_resume_and_account_attempts(self):
        """A low valid score is final; failed rows retry twice and saved rows are reusable."""
        calls = []

        async def scorer(row, signature, metrics, attempt):
            """Fail the second row once, while leaving a valid zero score untouched."""
            calls.append((row['id'], attempt))
            failed = row['id']=='b' and attempt==0
            return dict(id=row['id'], signature=signature, attempt=attempt,
                        status='failed' if failed else 'complete',
                        scores={m:0.0 for m in METRICS}, errors={'api':{}} if failed else {}, calls=[])

        with tempfile.TemporaryDirectory() as directory:
            rows = [dict(id=x) for x in 'abc']
            report = asyncio.run(run_rows(rows, directory, 'signature', {}, concurrency=2, scorer=scorer))
            self.assertTrue(report['passed'])
            self.assertEqual(calls.count(('a',0)),1)
            self.assertEqual(calls.count(('b',1)),1)
            self.assertTrue((Path(directory)/'previous_attempts/b.attempt0.json').is_file())
            previous = list(calls)
            asyncio.run(run_rows(rows, directory, 'signature', {}, concurrency=2, scorer=scorer))
            self.assertEqual(calls,previous)
            with self.assertRaisesRegex(ValueError,'another run'):
                asyncio.run(run_rows(rows, directory, 'changed', {}, scorer=scorer))

    def test_preflight_failure_stops_remaining_rows(self):
        """Never launch the rest of the dataset after an unauditable first passage."""
        calls=[]

        async def scorer(row, signature, metrics, attempt):
            """Return a reproducible first-passage service failure."""
            calls.append((row['id'],attempt))
            return dict(id=row['id'], signature=signature, attempt=attempt, status='failed', scores={}, errors={'api':{}},calls=[])

        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError,'smoke failed'):
                asyncio.run(run_rows([dict(id='a'),dict(id='b')],directory,'sig',{},scorer=scorer))
            self.assertEqual(calls,[('a',0),('a',1),('a',2)])

    def test_incomplete_summaries_do_not_claim_complete_population(self):
        """Keep both metrics paired and withhold a final receipt on incomplete coverage."""
        report=summarize([dict(id='a'),dict(id='b')],{'a':dict(id='a',status='complete',scores={m:.5 for m in METRICS})})
        self.assertFalse(report['passed'])
        self.assertEqual(report['complete'],1)
        self.assertEqual(set(report['metrics']),set(METRICS))


if __name__ == '__main__':
    unittest.main()
