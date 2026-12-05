import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from fcp_random_text import RandomTextPool, pack_ids, unpack_ids, text_hash


class CharTokenizer:
    all_special_ids = [0]
    def encode(self, text, **kwargs):
        """Encode characters as integer IDs for deterministic tests."""
        return list(map(ord, text))
    def decode(self, ids, **kwargs):
        """Decode character IDs for deterministic sampling tests."""
        return ''.join(chr(i) for i in ids)


class RandomTextTests(unittest.TestCase):
    def setUp(self):
        """Create a temporary donor pool and deterministic test tokenizer."""
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'pool.sqlite'
        db = sqlite3.connect(str(self.path))
        db.execute('CREATE TABLE docs (id INTEGER PRIMARY KEY, source TEXT, line INTEGER, text_hash TEXT, text TEXT, ntokens INTEGER, tokens BLOB)')
        for i, text in enumerate(['The target document.', 'Whales inhabit oceans and communicate with songs.',
                                  'Mountain trails offer scenic views of the valley.']):
            db.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?)',
                       (i, 'training.jsonl.gz', i, text_hash(text), text, len(text), pack_ids(map(ord, text))))
        db.commit()
        db.close()
        self.pool = RandomTextPool(self.path)
        self.tok = CharTokenizer()

    def tearDown(self):
        """Close the donor database and remove temporary test resources."""
        if self.pool._db:
            self.pool._db.close()
        self.tmp.cleanup()

    def test_pack_roundtrip(self):
        """Verify pack roundtrip."""
        self.assertEqual(list(unpack_ids(pack_ids([1, 50000, 7]))), [1, 50000, 7])

    def test_deterministic_other_document(self):
        """Verify deterministic other document."""
        first = self.pool.sample(self.tok, 'The target document.', 'facts', 10)
        self.assertEqual(first, self.pool.sample(self.tok, 'The target document.', 'facts', 10))
        ids, audit = first
        self.assertEqual(len(ids), 10)
        self.assertNotEqual(audit['donor_id'], 0)
        self.assertNotEqual(audit['donor_text_hash'], audit['target_text_hash'])
        self.assertNotIn(audit['fragment'].casefold(), 'the target document.')

    def test_continuous_original_span(self):
        """Verify continuous original span."""
        ids, audit = self.pool.sample(self.tok, 'Target text is different.', 'facts', 15)
        text = self.pool._db.execute('SELECT text FROM docs WHERE id=?', (audit['donor_id'],)).fetchone()[0]
        start = audit['start_token']
        self.assertEqual(self.tok.decode(ids), text[start:start+15])

    def test_normalized_duplicate_excluded(self):
        """Verify normalized duplicate excluded."""
        _, audit = self.pool.sample(self.tok, '  THE  TARGET document. ', 'facts', 10)
        self.assertNotEqual(audit['donor_id'], 0)

    def test_longer_than_entire_pool_reuses_donors(self):
        """Verify longer than entire pool reuses donors."""
        ids, audit = self.pool.sample(self.tok, 'The target document.', 'facts', 1000)
        self.assertEqual(len(ids), 1000)
        self.assertGreater(len(audit['segments']), len(set(s['donor_id'] for s in audit['segments'])))
        self.assertTrue(all(s['donor_id'] != 0 for s in audit['segments']))

    def test_long_slot_joins_other_documents(self):
        """Verify long slot joins other documents."""
        ids, audit = self.pool.sample(self.tok, 'The target document.', 'facts', 70)
        self.assertEqual(len(ids), 70)
        self.assertGreater(len(audit['segments']), 1)
        self.assertIn('\n', audit['fragment'])
        self.assertTrue(all(s['donor_id'] != 0 for s in audit['segments']))

    def test_old_dead_end_length_always_fills(self):
        """Verify old dead end length always fills."""
        for seed in range(50):
            ids, audit = self.pool.sample(self.tok, 'The target document.', 'facts', 1556, seed)
            self.assertEqual(len(ids), 1556)
            self.assertTrue(all(s['donor_id'] != 0 for s in audit['segments']))

    def test_target_substring_is_allowed_in_other_document(self):
        """Verify target substring is allowed in other document."""
        ids, audit = self.pool.sample(self.tok, 'Whales', 'facts', 1000)
        self.assertEqual(len(ids), 1000)
        self.assertIn(1, {s['donor_id'] for s in audit['segments']})

    def test_no_other_document_fails_clearly(self):
        """Verify no other document fails clearly."""
        db = sqlite3.connect(str(self.path))
        db.execute('DELETE FROM docs WHERE id != 0')
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, 'no document other than'):
            self.pool.sample(self.tok, 'The target document.', 'facts', 10)

    def test_empty_span(self):
        """Verify empty span."""
        self.assertEqual(self.pool.sample(self.tok, 'target', 'facts', 0)[0], [])


if __name__ == '__main__':
    unittest.main()
