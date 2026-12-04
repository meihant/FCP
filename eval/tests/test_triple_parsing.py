"""Verify recoverable formatting mistakes never invent fields or lose good neighbors."""
import json
import unittest

from eval.triple_parsing import parse_triple_blocks, parse_triples_with_audit


class TolerantTripleParsing(unittest.TestCase):
    """Cover marker recovery, explicit structured formats and conservative rejection."""

    def setUp(self):
        """Use Unicode and punctuation that must survive parsing without normalization."""
        self.fields = ['Marie Curie', 'born_in', 'Warsaw']
        self.block = '[Start]Marie Curie[Mid-SR]born_in[Mid-RO]Warsaw[End]'

    def test_canonical_bytes_and_duplicates_are_preserved(self):
        """Leave exact deduplication to the merger; preserve field whitespace and case."""
        block = '[Start] Marie Curie [Mid-SR] born_in [Mid-RO] Warszawa（波兰） [End]'
        self.assertEqual(parse_triple_blocks('Intro\n```text\n' + block * 2 + '\n```'), [block, block])

    def test_marker_spacing_and_case_are_recoverable(self):
        """Repair structural syntax only, retaining every explicitly supplied field."""
        text = '[ start ]Marie Curie[ mid _ sr ]born_in[MID - RO]Warsaw[ end ]'
        blocks, audit = parse_triples_with_audit(text)
        self.assertEqual(blocks, [self.block])
        self.assertEqual(audit['repaired_tagged_blocks'], 1)

    def test_missing_end_does_not_consume_the_next_fact_or_explanation(self):
        """Bound a recovered object by the next start or line, preserving source order."""
        other = '[Start]Marie Curie[Mid-SR]moved_to[Mid-RO]Paris[End]'
        self.assertEqual(parse_triple_blocks(self.block[:-5] + other), [self.block, other])
        self.assertEqual(parse_triple_blocks(self.block[:-5] + '\nExplanation: unrelated'), [self.block])
        self.assertEqual(parse_triple_blocks('```\n' + self.block[:-5] + '\n```'), [self.block])

    def test_bad_neighbor_does_not_discard_valid_facts(self):
        """Skip missing fields, wrong marker order and empty fields while retaining good blocks."""
        for broken in ('[Start]broken[End]', '[Start]A[Mid-RO]B[Mid-SR]C[End]',
                       '[Start]A[Mid-SR][Mid-RO]C[End]', '[Start]A[Mid-SR]r[Mid-RO][End]'):
            with self.subTest(broken=broken):
                self.assertEqual(parse_triple_blocks(broken + self.block), [self.block])
                self.assertEqual(parse_triple_blocks(self.block + broken), [self.block])

    def test_repeated_separator_recovers_existing_words(self):
        """Repair a real model error without dropping the object's remaining phrase."""
        raw = '[Start]Thursday Night Football[Mid-SR]aired_as[Mid-RO]Saturday Night Football[Mid-RO]on[Mid-RO]Saturday[End]'
        expected = '[Start]Thursday Night Football[Mid-SR]aired_as[Mid-RO]Saturday Night Football on Saturday[End]'
        self.assertEqual(parse_triple_blocks(raw), [expected])

    def test_json_python_and_unquoted_tuples(self):
        """Accept explicit triple fields with supported dictionary names and list syntax."""
        objects = [self.fields, [self.fields], {'triples': [self.fields]},
                   dict(subject='Marie Curie', relation='born_in', object='Warsaw'),
                   dict(subject='Marie Curie', predicate='born_in', object='Warsaw'),
                   dict(head='Marie Curie', relation='born_in', tail='Warsaw'),
                   dict(s='Marie Curie', r='born_in', o='Warsaw')]
        for obj in objects:
            with self.subTest(obj=obj):
                self.assertEqual(parse_triple_blocks('Here are the facts:\n```json\n' + json.dumps(obj) + '\n```'), [self.block])
        for text in (str(tuple(self.fields)), str([tuple(self.fields)]), '(Marie Curie, born_in, Warsaw)'):
            self.assertEqual(parse_triple_blocks(text), [self.block])

    def test_structured_invalid_entries_are_skipped_individually(self):
        """Do not invent a missing relation or stringify null/nested fields."""
        obj = {'triples': [dict(subject='A', object='B'), ['A', None, 'B'],
                           ['A', 'r', {'text': 'B'}], self.fields]}
        self.assertEqual(parse_triple_blocks(json.dumps(obj)), [self.block])
        self.assertEqual(parse_triple_blocks('Marie Curie was born in Warsaw.'), [])

    def test_quoted_commas_and_unicode_preserve_field_boundaries(self):
        """Parse quoted commas safely and reject ambiguous unquoted four-field tuples."""
        fields = ['Curie, Marie', 'born_in', 'Warszawa（波兰）']
        expected = '[Start]Curie, Marie[Mid-SR]born_in[Mid-RO]Warszawa（波兰）[End]'
        self.assertEqual(parse_triple_blocks(json.dumps([fields], ensure_ascii=False)), [expected])
        self.assertEqual(parse_triple_blocks(str(tuple(fields))), [expected])
        self.assertEqual(parse_triple_blocks('(Curie, Marie, born_in, Warsaw)'), [])

    def test_table_headers_and_mixed_format_order(self):
        """Ignore table scaffolding and preserve order across tagged and structured triples."""
        table = '| subject | relation | object |\n| --- | --- | --- |\n| Marie Curie | born_in | Warsaw |'
        self.assertEqual(parse_triple_blocks(table), [self.block])
        other = '[Start]X[Mid-SR]r[Mid-RO]Y[End]'
        self.assertEqual(parse_triple_blocks(json.dumps(self.fields) + '\n' + other + '\n' + table),
                         [self.block, other, self.block])


if __name__ == '__main__':
    unittest.main()
