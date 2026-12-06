"""Exercise nonblocking repeat diagnostics with strict input and response integrity."""
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock

from eval.generation import record_fcp_answer_repeats


class RepeatEvidenceTests(unittest.TestCase):
    """Check successful repeats and preserved evidence for each failure mode."""

    def run_fixture(self, outputs, *, mutate=False, expected_error=None):
        """Run the real gate on controlled responses. Inputs: outcomes. Outputs: persisted receipt/files."""
        rows = [dict(source_id='sample', context='evidence', question='where', completion='in',
                     triples='(event, location, Paris)', target='Paris', answers=['Paris'],
                     required_alias_groups=[])]
        prepared = [dict(rows[0], ids=[1, 2])]

        def generate(records, budget):
            """Return a controlled model response. Inputs: prepared rows/budget. Outputs: next answer."""
            self.assertEqual(budget, 32)
            if mutate:
                records[0]['ids'].append(3)
            result = outputs.pop(0)
            if isinstance(result, Exception):
                raise result
            return result

        pipeline = types.SimpleNamespace(backend='vllm', _prepare_rows=Mock(return_value=prepared),
                                         _generate_rows=generate)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            if expected_error:
                with self.assertRaisesRegex(ValueError, expected_error):
                    record_fcp_answer_repeats(pipeline, rows, 'triviaqa', path)
            else:
                record_fcp_answer_repeats(pipeline, rows, 'triviaqa', path)
            return {p.name: json.loads(p.read_text()) for p in path.iterdir()}

    def test_success_preserves_exact_inputs_and_both_answers(self):
        """Inputs: identical answers. Outputs: successful receipt with full token evidence."""
        answer = [dict(generated_token_ids=[4], generated_text='Paris')]
        files = self.run_fixture([answer, answer])
        self.assertTrue(files['repeat_check.json']['passed'])
        self.assertEqual(files['repeat_first.json'], files['repeat_second.json'])
        self.assertEqual(files['repeat_inputs.json']['prepared'][0]['ids'], [1, 2])

    def test_changed_tokens_are_nonblocking(self):
        """Inputs: changed continuation with the same correct answer. Outputs: diagnostic differences without aborting."""
        first = [dict(generated_token_ids=[4], generated_text='Paris')]
        second = [dict(generated_token_ids=[4, 5], generated_text='Paris, France')]
        files = self.run_fixture([first, second])
        diff = files['repeat_check.json']['differences'][0]
        self.assertTrue(diff['first_score']['correct'] and diff['second_score']['correct'])
        self.assertEqual(diff['first_difference'], 1)
        self.assertTrue(files['repeat_check.json']['passed'])
        self.assertFalse(files['repeat_check.json']['token_repeat_passed'])

    def test_changed_correctness_is_preserved(self):
        """Inputs: correct then incorrect answer. Outputs: both actual public scores."""
        files = self.run_fixture([[dict(generated_token_ids=[4], generated_text='Paris')],
            [dict(generated_token_ids=[5], generated_text='London')]])
        diff = files['repeat_check.json']['differences'][0]
        self.assertTrue(diff['first_score']['correct'])
        self.assertFalse(diff['second_score']['correct'])

    def test_input_mutation_fails_even_when_outputs_match(self):
        """Inputs: mutated prompt with identical answers. Outputs: failed input identity receipt."""
        answer = [dict(generated_token_ids=[4], generated_text='Paris')]
        files = self.run_fixture([answer, answer], mutate=True, expected_error='inputs changed')
        self.assertFalse(files['repeat_check.json']['input_unchanged'])

    def test_missing_response_fails(self):
        """Inputs: missing second response. Outputs: failed count receipt."""
        files = self.run_fixture([[dict(generated_token_ids=[4], generated_text='Paris')], []],
                                 expected_error='wrong row count')
        self.assertEqual(files['repeat_check.json']['response_counts'], [1, 0])

    def test_first_answer_survives_second_call_error(self):
        """Inputs: second call raises. Outputs: first answer and prompt remain inspectable."""
        files = self.run_fixture([[dict(generated_token_ids=[4], generated_text='Paris')],
                                  ValueError('engine failed')], expected_error='engine failed')
        self.assertIn('repeat_first.json', files)
        self.assertIn('repeat_inputs.json', files)
        self.assertNotIn('repeat_check.json', files)


if __name__ == '__main__':
    unittest.main()
