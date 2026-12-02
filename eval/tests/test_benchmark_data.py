import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'_current'))
from benchmark_data import normalized,validate_rewrite,completion_version,extraction_input,FIELDS,runtime_row
from scoring import score
from seal_scoring import score as seal_score
class BenchmarkData(unittest.TestCase):
    def row(self):
        return dict(source_id='1',question='Who wrote X?',context='A wrote X.',completion='The writer of X is',target='A',answers=['A','Author A'],triples='fact',query_origin='original')
    def test_lossless_normalization_and_score(self):
        r=self.row();n=normalized('nq','golden_evidence',r,'X was written by')
        self.assertEqual(tuple(n),FIELDS);self.assertEqual(score('Author A',r),score('Author A',runtime_row(n,'new')))
        self.assertEqual(n['evidence'],r['context']);self.assertNotIn('original_completion',n)
        self.assertEqual(extraction_input(r),extraction_input(n))
    def test_seal_groups_preserved(self):
        r=self.row();r['required_alias_groups']=[['A'],['B','Bee']]
        n=normalized('sealqa','golden_evidence',r,r['completion'])
        for x in ['A','A Bee','B']:self.assertEqual(seal_score(x,r),seal_score(x,runtime_row(n,'new')))
    def test_reject_label_or_order_change(self):
        r=self.row();validate_rewrite([r],[dict(r,completion='Another prefix')])
        for changed in [dict(r,answers=['B']),dict(r,source_id='2'),dict(r,context='different')]:
            with self.assertRaises(ValueError):validate_rewrite([r],[changed])
    def test_mixed_versions_rejected(self):
        with self.assertRaises(ValueError):completion_version([self.row(),dict(self.row(),completion_version='new')])
if __name__=='__main__':unittest.main()
