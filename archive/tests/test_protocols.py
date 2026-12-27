"""Verify the released human judgments and Python source documentation."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import unittest


class ProtocolTests(unittest.TestCase):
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
            self.assertEqual(hashlib.sha256((root/'gold'/f'{identifier}_gold.tsv').read_bytes()).hexdigest(),manifest['gold_sha256'][str(identifier)])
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
