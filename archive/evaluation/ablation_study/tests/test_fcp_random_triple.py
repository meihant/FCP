import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sqlite3
import tempfile
import unittest
from pathlib import Path
from fcp_random_text import pack_ids, text_hash
from fcp_random_triple import RandomTriplePool


class CharTokenizer:
    def encode(self, text, **kwargs):
        """Encode characters as integer IDs for deterministic tests."""
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        """Decode character IDs for deterministic sampling tests."""
        return ''.join(map(chr, ids))


class RandomTripleTests(unittest.TestCase):
    def setUp(self):
        """Create a temporary donor pool and deterministic test tokenizer."""
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / 'pool.sqlite'
        self.facts = ['[S] Alice [P] lives in [O] Paris [End]',
                      '[S] Earth [P] orbits [O] Sun [End]',
                      '[S] Whales [P] inhabit [O] Oceans [End]']
        db = sqlite3.connect(str(self.path))
        db.execute('CREATE TABLE docs (id INTEGER PRIMARY KEY, source TEXT, line INTEGER, text_hash TEXT, text TEXT, ntokens INTEGER, tokens BLOB)')
        for i, facts in enumerate(self.facts):
            db.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?)',
                       (i, 'training.jsonl.gz', i, text_hash('article ' + str(i)),
                        facts, len(facts), pack_ids(map(ord, facts))))
        db.commit()
        db.close()
        self.pool = RandomTriplePool(self.path)
        self.tok = CharTokenizer()

    def tearDown(self):
        """Close the donor database and remove temporary test resources."""
        if self.pool._db:
            self.pool._db.close()
        self.tmp.cleanup()

    def test_exclude_article_not_facts(self):
        """Verify exclude article not facts."""
        _, audit = self.pool.sample(self.tok, '  ARTICLE  0 ', 'irrelevant facts', 1556)
        self.assertTrue(all(s['donor_id'] != 0 for s in audit['segments']))

    def test_real_facts_from_start_exact_length(self):
        """Verify real facts from start exact length."""
        for count in [1, 2, 35, 785, 1556, 4096]:
            ids, audit = self.pool.sample(self.tok, 'article 0', self.facts[0], count)
            self.assertEqual(len(ids), count)
            for s in audit['segments']:
                self.assertEqual(s['fragment'], self.facts[s['donor_id']][:s['num_tokens']])
                self.assertEqual(s['start_token'], 0)

    def test_deterministic(self):
        """Verify deterministic."""
        a = self.pool.sample(self.tok, 'article 0', self.facts[0], 100)
        self.assertEqual(a, self.pool.sample(self.tok, 'article 0', self.facts[0], 100))

    def test_repeats_allowed_no_dead_end(self):
        """Verify repeats allowed no dead end."""
        for seed in range(100):
            ids, audit = self.pool.sample(self.tok, 'article 0', self.facts[0], 1556, seed)
            self.assertEqual(len(ids), 1556)
            self.assertGreater(len(audit['segments']), 2)
            self.assertEqual({s['donor_id'] for s in audit['segments']}, {1, 2})

    def test_zero_negative(self):
        """Verify zero negative."""
        self.assertEqual(self.pool.sample(self.tok, 'article 0', '', 0)[0], [])
        with self.assertRaises(ValueError):
            self.pool.sample(self.tok, 'article 0', '', -1)

    def test_no_other_donor(self):
        """Verify no other donor."""
        db = sqlite3.connect(str(self.path))
        db.execute('DELETE FROM docs WHERE id != 0')
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, 'no document other than'):
            self.pool.sample(self.tok, 'article 0', self.facts[0], 10)


if __name__ == '__main__':
    unittest.main()
