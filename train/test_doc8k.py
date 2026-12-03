"""Offline correctness tests: python -m unittest discover -s train -p 'test_*.py'."""
import random
import unittest
from unittest.mock import patch

from _packing import bfd, documents, locate_source, norm, prefix_end, split_units, step_ranges
from preprocessing import pack_samples, render, shared_special_tokens


class FakeTokenizer:
    eos_token_id = -999

    def encode(self, text, add_special_tokens=False):
        return list(text.encode())


class PackingTests(unittest.TestCase):
    def test_long_document_facts_duplicates_and_true_end(self):
        units = [dict(source_row=i, text=chr(65+i)*512, facts=f'duplicate\nfact_{i}', source_tokens=512)
                 for i in range(20)]
        tokenizer = FakeTokenizer()
        parts = list(split_units(units, lambda g, e: render(g, tokenizer, e)))
        self.assertEqual(len(parts), 2)
        for sample, group, terminal in parts:
            self.assertLessEqual(len(sample['input_ids']), 8192)
            prefix_end = next(i for i, label in enumerate(sample['labels']) if label != -100)
            prefix = bytes(sample['input_ids'][:prefix_end]).decode()
            facts = prefix.split('Factual triples:\n')[1].split('<|im_end|>')[0]
            self.assertEqual(facts, '\n'.join(r['facts'] for r in group))
            self.assertEqual(facts.count('duplicate'), len(group))
            self.assertEqual(sample['input_ids'].count(tokenizer.eos_token_id), int(terminal))
            self.assertEqual(bytes([i for i in sample['input_ids'][prefix_end:] if i != tokenizer.eos_token_id]).decode(),
                             ''.join(r['text'] for r in group))
        self.assertEqual([u['source_row'] for _, g, _ in parts for u in g], list(range(20)))
        self.assertFalse(parts[0][2]); self.assertTrue(parts[-1][2])

    def test_missing_tail_and_gap_cannot_manufacture_document_end(self):
        raw = [dict(doc_id='one', raw_row=0, text='AAA missing BBB', normalized=norm('AAA missing BBB')),
               dict(doc_id='two', raw_row=1, text='CCC tail', normalized=norm('CCC tail')),
               dict(doc_id='three', raw_row=2, text='DDD', normalized='DDD')]
        source = [dict(source_row=i, original=text) for i, text in enumerate(['AAA', 'BBB', 'CCC', 'DDD'])]
        audit = dict(incomplete_source_fragments=0, complete_documents=0,
                     verified_document_ends=0, budget_partial_documents=0)
        with patch('_packing.raw_documents', return_value=iter(raw)):
            found = list(documents('.', 0, iter(source), audit))
        self.assertEqual([doc['text'].strip() for doc, _, _ in found], ['AAA', 'BBB', 'CCC', 'DDD'])
        self.assertEqual([end for _, _, end in found], [False, True, False, True])
        self.assertEqual([doc['doc_id'] for doc, _, _ in found], ['one', 'one', 'two', 'three'])
        self.assertEqual(audit['incomplete_source_fragments'], 2)

    def test_partial_and_overflow(self):
        units = [dict(source_row=i) for i in range(4)]
        result = list(split_units(units, lambda g, e: dict(input_ids=[1]*(len(g)*5+int(e))), 11, False))
        self.assertTrue(all(not e for _, _, e in result))
        with self.assertRaises(AssertionError):
            list(split_units(units[:1], lambda g, e: dict(input_ids=[1]*8193)))

    def test_pilot_break_audits_last_yielded_end(self):
        audit = dict(complete_documents=0, verified_document_ends=0)
        raw = [dict(doc_id='one', raw_row=0, text='AAA', normalized='AAA')]
        with patch('_packing.raw_documents', return_value=iter(raw)):
            generator = documents('.', 0, iter([dict(source_row=0, original='AAA')]), audit)
            next(generator)
            self.assertEqual(audit['verified_document_ends'], 1)
            self.assertEqual(audit['complete_documents'], 1)

    def test_bfd_membership_and_independent_attention_lengths(self):
        lengths = [8192, 4000, 4192, 8191, 2500, 1000, 1500, 2]
        members = bfd(lengths)
        self.assertEqual(sorted(i for group in members for i in group), list(range(len(lengths))))
        samples = [dict(input_ids=[i]*n, labels=[-100]+[i]*(n-1), source_tokens=n,
                        fragment=dict(source_rows=[i], document_end=True)) for i, n in enumerate(lengths)]
        packs = pack_samples(samples, random.Random(42))
        for pack in packs:
            self.assertEqual(sum(pack['seq_lengths']), len(pack['input_ids']))
            self.assertLessEqual(len(pack['input_ids']), 8192)
            cursor = 0
            for n in pack['seq_lengths']:
                self.assertEqual(pack['labels'][cursor], -100)
                cursor += n
        self.assertEqual(sorted(f['source_rows'][0] for p in packs for f in p['fragments']), list(range(len(lengths))))

    def test_distributed_tail_no_loss_or_duplication(self):
        for n in range(8, 1025):
            ranges = step_ranges(n)
            self.assertEqual([i for a, b in ranges for i in range(a, b)], list(range(n)))
            for a, b in ranges:
                self.assertLessEqual(b-a, 128)
                self.assertTrue(all(len(range(a+r, b, 8)) for r in range(8)))

    def test_omission_inside_initial_table_cell(self):
        source = '|ℰ=−||dΦB||∇×E=−||∂B|' + 'A long uniquely anchored scientific passage follows the formula.'*3
        raw = source[:2] + '=−||dΦB||∮E·ds' + source[2:]
        start, end, ranges = locate_source(source, raw)
        self.assertEqual(''.join(raw[a:b] for a,b in ranges), source)
        self.assertEqual((start,end),(0,len(raw)))

    def test_vocabulary_deterministic(self):
        tokens = shared_special_tokens()
        self.assertEqual(tokens, shared_special_tokens())
        self.assertEqual(len(tokens), len(set(tokens)))
        self.assertEqual(sum(t.startswith('<KID_') for t in tokens), 100)

    def test_internal_raw_deletions_keep_source_text_and_identity(self):
        left = 'A source sentence with a long unique anchor to prove the original identity. '
        right = 'Another sufficiently long retained source sentence ending the original document.'
        source = left + right
        raw_text = left + 'This sentence was absent from the archived chunk. ' + right
        raw = [dict(doc_id='one', raw_row=0, text=raw_text, normalized=norm(raw_text))]
        audit = dict(complete_documents=0, verified_document_ends=0)
        with patch('_packing.raw_documents', return_value=iter(raw)):
            found = list(documents('.', 0, iter([dict(source_row=0, original=source)]), audit))
        self.assertEqual(found[0][0]['text'], source)
        self.assertTrue(found[0][2])
        self.assertEqual(audit['source_internal_gap_rows'], 1)
        self.assertIsNone(locate_source(norm(source.replace('retained', 'fabricated')), norm(raw_text)))

    def test_repeated_suffix_requires_entire_source_to_match(self):
        left = 'A sufficiently long unique source prefix for document matching. '
        suffix = 'the main sequence.'
        middle = ' This retained explanation belongs after the earlier occurrence. '
        source = norm(left + suffix + middle + suffix)
        raw = norm(left + 'A long deleted paragraph. '*12 + suffix + middle + suffix)
        start, end, ranges = locate_source(source, raw)
        self.assertEqual(end, len(raw))
        self.assertEqual(''.join(raw[a:b] for a,b in ranges), source)

    def test_utf8_tail_does_not_consume_next_chunks_characters(self):
        self.assertEqual(prefix_end('prefix�', 'prefixாண்டிக்'), len('prefixா'))
        self.assertEqual(prefix_end('�ண்டிக்', 'ண்டிக்'), len('ண்டிக்'))

    def test_suffix_itself_can_span_omitted_table_rows(self):
        prefix = 'An exact retained source paragraph establishes this document identity. ' * 2
        source = norm(prefix + 'Op.|Op.')
        raw = norm(prefix + 'Op.18/6||B♭Major||1798||full||Op.74||E♭Major||1809||full||Op.95||next')
        start, end, ranges = locate_source(source, raw)
        self.assertEqual(''.join(raw[a:b] for a,b in ranges), source)
        self.assertLess(end, len(raw))


if __name__ == '__main__':
    unittest.main()
