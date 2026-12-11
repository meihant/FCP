"""CPU checks for evidence order, fallback, populations and immutable resume."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / 'experiments/noisy_evidence'))
import protocol as p
from eval.share import build_generation_prompt
from eval.evaluation import score_dataset_prediction

class CharacterTokenizer:
    """Use character IDs to test window behavior without model downloads."""
    def encode(self, text, add_special_tokens=True):
        return list(text.encode('utf-8'))

class NoisyEvidence(unittest.TestCase):
    """Check scientific comparisons and artifact identity with real shared helpers."""
    def setUp(self):
        self.row = dict(source_id='one', context='Golden.', question='Who wrote it?',
                        completion='The author was', target='Jane Austen', answers=['Jane Austen','Austen'])
        self.hits = [dict(id=str(i), text='Passage '+str(i)) for i in range(20)]

    def test_nested_evidence_and_labels(self):
        previous = 'Golden.'
        for k in p.KS:
            row = p.make_variant(self.row, self.hits, k)
            self.assertTrue(row['context'].startswith(previous))
            self.assertEqual(row['context'].count('Passage '), k)
            for field in ('question','completion','target','answers'):
                self.assertEqual(row[field], self.row[field])
            previous = row['context']
        self.assertEqual(p.make_variant(self.row,self.hits,0)['context'],self.row['context'])

    def test_exact_dedup_does_not_filter_answers(self):
        hits = [dict(text='Jane Austen'),dict(text='Jane Austen'),dict(text='jane austen')]
        self.assertEqual(p.deduplicate_passages(hits),[hits[0],hits[2]])
        with self.assertRaises(AssertionError):
            p.append_evidence('gold',[],5)

    def test_public_prompt_and_empty_fallback(self):
        tok = CharacterTokenizer()
        row = dict(self.row, triples='', fallback_to_raw=True)
        for method in p.METHODS:
            actual = p.prepare_prompt(method,row,tok)
            self.assertEqual(actual['ids'],tok.encode(build_generation_prompt(method,row)))
            self.assertIn(self.row['context'],bytes(actual['ids']).decode())
            self.assertTrue(bytes(actual['ids']).decode().endswith(self.row['completion']))

    def test_overflow_falls_back_without_truncation(self):
        row = dict(self.row, triples='x'*9000)
        actual = p.prepare_prompt('fcp',row,CharacterTokenizer())
        self.assertTrue(actual['input_overflow_fallback'])
        self.assertEqual(actual['ids'],CharacterTokenizer().encode(build_generation_prompt('fcp',row,force_raw=True)))

    def test_one_common_cohort_for_all_cells(self):
        source = [dict(source_id='first'),dict(source_id='second')]
        lengths = {m:{r['source_id']:{str(k):100 for k in p.KS} for r in source} for m in p.METHODS}
        lengths['fcp']['first']['20'] = 8161
        ids, excluded = p.common_cohort(source,lengths)
        self.assertEqual(ids,['second'])
        self.assertEqual(excluded[0]['source_id'],'first')
        lengths['fcp']['second']['0'] = 0
        with self.assertRaises(AssertionError):p.common_cohort(source,lengths)

    def test_alias_containment_is_not_whole_answer_em(self):
        self.assertTrue(score_dataset_prediction('nq','Jane Austen wrote the novel.',self.row)['correct'])
        self.assertFalse(score_dataset_prediction('nq','Charles Dickens',self.row)['correct'])

    def test_input_identity_changes(self):
        original = p.make_variant(self.row,self.hits,5)
        for field in ('context','question','completion','target'):
            changed = dict(original);changed[field] += ' change'
            self.assertNotEqual(p.object_hash(changed),p.object_hash(original))

    def test_eos_and_budget(self):
        p.validate_outputs([dict(generated_token_ids=[1]*32,stop='max_new_tokens')],{99})
        p.validate_outputs([dict(generated_token_ids=[1,99],stop='eos')],{99})
        for ids,stop in [([], 'eos'),([1]*33,'max_new_tokens'),([99,1],'eos'),([1],'max_new_tokens')]:
            with self.assertRaises(AssertionError):
                p.validate_outputs([dict(generated_token_ids=ids,stop=stop)],{99})

    def test_config_and_source_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp);repo=base/'repo';code=repo/'experiments/noisy_evidence/main.py'
            code.parent.mkdir(parents=True);code.write_text('# original')
            cfg=json.loads((REPO/'experiments/noisy_evidence/config.example.json').read_text())
            cfg.update(out=str(base/'out'),files={str(code):p.file_hash(code)},
                       model_hashes={m:{'weights':'hash'} for m in p.METHODS},
                       extractor_hashes={'weights':'hash'},reranker_content_hashes={'weights':'hash'})
            config=base/'config.json';p.write_json(config,cfg)
            with patch.object(p,'REPOSITORY',repo),patch.object(p,'CONFIG_FILE',config),patch.object(p,'OUTPUT',base/'out'):
                p.verify_config()
                code.write_text('# changed')
                with self.assertRaises(AssertionError):p.verify_config()
                code.write_text('# original');cfg['expected_n']['nq']+=1;p.write_json(config,cfg)
                with self.assertRaises(AssertionError):p.verify_config()

if __name__ == '__main__':unittest.main()
