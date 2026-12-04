import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from train.common.corpus_preparation import *
from baseline.colmlm.prepare_corpus import restore_colmlm, FACT
from baseline.kllm.prepare_corpus import restore_kllm, recover_kllm_spans

class StructuralTokenizerTests(unittest.TestCase):
    def make_training_tokenizer(self):
        """Create a local tokenizer fixture. Inputs: none. Outputs: fast tokenizer with existing IDs."""
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast
        backend = Tokenizer(WordLevel({'[UNK]': 0, 'Alice': 1, 'Paris': 2}, unk_token='[UNK]'))
        backend.pre_tokenizer = Whitespace()
        return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token='[UNK]')

    def test_missing_structural_markers_fail_closed(self):
        """Reject legacy assets. Inputs: tokenizer without FCP markers. Outputs: actionable failure."""
        tok = self.make_training_tokenizer()
        with self.assertRaisesRegex(ValueError, 'regenerate the corpus'):
            validate_training_special_tokens(tok)

    def test_registration_preserves_ids_and_survives_reload(self):
        """Check atomic markers after reload. Inputs: expanded fixture. Outputs: unchanged IDs and four atomic FCP tokens."""
        import tempfile
        from transformers import AutoTokenizer
        from train.preprocessing import FCP_SPECIAL_TOKENS
        tok = self.make_training_tokenizer()
        tok.add_special_tokens({'additional_special_tokens': ['<end>', '<FACT>', '<custom>']})
        before = tok.get_vocab()
        identities = register_training_special_tokens(tok)
        self.assertTrue(all(tok.get_vocab()[token] == index for token, index in before.items()))
        self.assertEqual(register_training_special_tokens(tok), identities)
        with tempfile.TemporaryDirectory() as path:
            tok.save_pretrained(path)
            restored = AutoTokenizer.from_pretrained(path, local_files_only=True)
            self.assertEqual(validate_training_special_tokens(restored), identities)
            self.assertEqual(restored.encode(''.join(FCP_SPECIAL_TOKENS), add_special_tokens=False),
                             [identities[token] for token in FCP_SPECIAL_TOKENS])

    def test_fcp_duplicate_triples_keep_atomic_prefix_markers(self):
        """Check duplicate facts and masked targets. Inputs: two identical triples. Outputs: preserved marker multiplicity and one real ending."""
        from train.preprocessing import encode_document_fragment, FCP_SPECIAL_TOKENS
        tok = self.make_training_tokenizer()
        identities = register_training_special_tokens(tok)
        triple = '[Start]Alice[Mid-SR]lives in[Mid-RO]Paris[End]'
        sample = encode_document_fragment([dict(text='Alice Paris', facts=triple)] * 2, tok, True)
        for marker in FCP_SPECIAL_TOKENS:
            positions = [i for i, value in enumerate(sample['input_ids']) if value == identities[marker]]
            self.assertEqual(len(positions), 2)
            self.assertTrue(all(sample['labels'][i] == -100 for i in positions))
        self.assertEqual(sample['input_ids'].count(identities['<end>']), 1)


class ProtocolTests(unittest.TestCase):
    def test_late_annotation_rows_restore_order_without_dedup(self):
        """Check appended-result repair. Inputs: shuffled annotated rows. Outputs: exact rows in source order."""
        import tempfile, gzip, json
        from unittest.mock import patch
        from baseline.colmlm.prepare_corpus import iter_ordered_annotation_file, shared
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source.jsonl.gz'
            rows = [dict(source_row=i, annotated_text='duplicate triple; duplicate triple') for i in [0, 4, 9, 2]]
            with gzip.open(source, 'wt') as stream:
                for row in rows: stream.write(json.dumps(row) + '\n')
            original = source.read_bytes()
            with patch.object(shared, 'ROOT', root):
                result = list(iter_ordered_annotation_file(source))
                self.assertEqual(result, sorted(rows, key=lambda row: row['source_row']))
                self.assertEqual(list(iter_ordered_annotation_file(source)), result)
            self.assertEqual(source.read_bytes(), original)

    def test_native_bos_prefix_and_first_content_label(self):
        """Check native BOS handling. Inputs: two tokenizer policies. Outputs: preserved causal labels."""
        from types import SimpleNamespace
        native = SimpleNamespace(bos_token_id=2, encode=lambda text, **kwargs: [2])
        smol = SimpleNamespace(bos_token_id=0, encode=lambda text, **kwargs: [])
        self.assertEqual(document_bos_prefix(native), [2])
        self.assertEqual(document_bos_prefix(smol), [])
        prefix = document_bos_prefix(native)
        sample = encode_causal_sample(prefix + [7, 8], len(prefix))
        self.assertEqual(sample['labels'], [-100, 7, 8])

    def test_ten_k_document_triples_stay_local_duplicates_survive(self):
        units=[dict(source_row=i,body=[i]*512,facts=['duplicate',str(i)]) for i in range(20)]
        def render(group,end):
            facts=[f for u in group for f in u['facts']]
            return dict(input_ids=[1]*(len(group)*512+len(facts)*100+10+int(end)),
                        body=[t for u in group for t in u['body']],facts=facts,end=end)
        parts=list(split_aligned_document_chunks(units,render))
        self.assertEqual(len(parts),2)
        self.assertFalse(parts[0][2]);self.assertTrue(parts[1][2])
        for sample,group,end in parts:
            self.assertLessEqual(len(sample['input_ids']),8192)
            self.assertEqual(sample['facts'],[f for u in group for f in u['facts']])
            self.assertEqual(sample['facts'].count('duplicate'),len(group))
            self.assertEqual(set(sample['body']),{u['source_row'] for u in group})
        self.assertEqual([u['source_row'] for _,g,_ in parts for u in g],list(range(20)))

    def test_partial_document_never_has_end(self):
        render=lambda u,e:dict(input_ids=[1]*(len(u)*5+int(e)))
        parts=list(split_aligned_document_chunks([dict(source_row=i) for i in range(4)],render,11,False))
        self.assertTrue(all(not end for _,_,end in parts))

    def test_oversized_atomic_annotation_rejected(self):
        with self.assertRaises(AssertionError):
            list(split_aligned_document_chunks([dict(source_row=1)],lambda u,e:dict(input_ids=[1]*8193)))

    def test_exact_capacity_does_not_get_false_terminal(self):
        render=lambda g,e:dict(input_ids=[1]*(4*len(g)+int(e)))
        parts=list(split_aligned_document_chunks([dict(source_row=i) for i in range(3)],render,8))
        self.assertEqual([len(g) for _,g,_ in parts],[2,1])
        self.assertEqual([end for _,_,end in parts],[False,True])

    def test_alignment_preserves_raw_whitespace(self):
        raw='Alice\n\nwent to Paris.'
        annotated='<FACT q="Who?" a="Alice">Alice</FACT> went to Paris.'
        restored=restore_colmlm('Alice went to Paris.',annotated,raw)
        self.assertIn('</FACT>\n\nwent',restored)
        self.assertEqual(FACT.sub(lambda m:m[3],restored),raw)

    def test_corruption_mapping_is_narrow(self):
        self.assertEqual(match_source_prefix('a\ufffd\ufffdb','a中b'),3)
        self.assertEqual(map_normalized_boundaries('a\ufffd\ufffdb','a中b')[-1],3)
        with self.assertRaises(AssertionError):map_normalized_boundaries('Alice','Bob')
        self.assertIsNone(match_source_prefix('a\ufffdb','aWORDb'))

    def test_archived_colmlm_marker_and_split_utf8(self):
        audit = {}
        self.assertEqual(restore_colmlm('Alice', '8<FACT_ID><FACT>Alice</FACT>', 'Alice', audit), '<FACT>Alice</FACT>')
        self.assertEqual(audit['colmlm_marker_repair_rows'], 1)
        self.assertEqual(restore_colmlm('Īpašā', '<FACT>�</FACT><FACT>�pašā</FACT>', 'Īpašā', audit), 'Īpašā')
        self.assertEqual(audit['colmlm_corrupt_span_fallback_rows'], 1)
        with self.assertRaises(AssertionError):
            restore_colmlm('Alice', '<FACT>Bob</FACT>', 'Alice')

    def test_kllm_roundtrip(self):
        spans=recover_kllm_spans('Alice visited Paris.','<PERSON> <KID_ABC> visited <GPE> <KID_DEF>.')
        self.assertEqual(spans,[(0,5,'PERSON'),(14,19,'GPE')])
        anon='<PERSON> <KID_ABC><GPE> <KID_DEF>.'
        self.assertEqual(restore_kllm('AliceParis.',anon,'AliceParis.'),anon)

    def test_bfd_and_distributed_tail_cover_once(self):
        lengths=[8192,4000,4192,1+8190,2500,1000,1500,2]
        bins=pack_best_fit_decreasing(lengths)
        self.assertEqual(sorted(i for b in bins for i in b),list(range(len(lengths))))
        self.assertTrue(all(sum(lengths[i] for i in b)<=8192 for b in bins))
        for n in range(8,1025):
            ranges=get_distributed_step_ranges(n)
            self.assertEqual([i for lo,hi in ranges for i in range(lo,hi)],list(range(n)))
            for lo,hi in ranges:
                self.assertLessEqual(hi-lo,128)
                self.assertTrue(all(len(range(lo+r,hi,8))>0 for r in range(8)))


class PublicEntrypointTests(unittest.TestCase):
    def test_training_common_contains_only_training_modules(self):
        root=Path(__file__).resolve().parents[1]
        self.assertFalse((root/'_training').exists())
        self.assertFalse((root/'share').exists())
        self.assertEqual({p.name for p in (root/'train/common').glob('*.py')},{'corpus_preparation.py','distributed_training.py'})
        for stage in ['preprocessing','train']:
            text=(root/'train'/(stage+'.py')).read_text()
            self.assertNotIn('baseline.',text)
            self.assertIn('train.common',text)
        for method in ['vanilla','colmlm','kllm']:
            for stage in ['prepare_corpus','train_model']:
                self.assertTrue((root/'baseline'/method/(stage+'.py')).is_file())

    def test_published_runtime_rejects_changed_source(self):
        import json,tempfile
        from unittest.mock import patch
        from train.common import corpus_preparation as entrypoints
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve();code=root/'train.py';code.write_text('original')
            manifest=root/'runtime.json'
            manifest.write_text(json.dumps(dict(hyperparameters=dict(window=8192,world_size=8),
                public_files={'train.py':entrypoints.hash_file(code)},data_root=str(root),checkpoint_root=str(root))))
            with patch.object(entrypoints,'REPOSITORY',root),patch.dict(entrypoints.os.environ):
                entrypoints.verify_pinned_runtime(manifest)
                code.write_text('changed')
                with self.assertRaises(AssertionError):entrypoints.verify_pinned_runtime(manifest)


class LiteralEndTests(unittest.TestCase):
    def test_literal_end_preserves_text_and_only_real_end_is_special(self):
        """Check reserved-marker safety. Inputs: content with literal end markers. Outputs: exact text and one real ending."""
        class Tokenizer:
            def convert_tokens_to_ids(self, text):
                """Resolve the ending. Inputs: token spelling. Outputs: reserved ID."""
                return 999
            def __call__(self, text, **kwargs):
                """Encode a synthetic alphabet. Inputs: text/batch. Outputs: IDs and masks."""
                if isinstance(text,list):
                    values=[self(x) for x in text]
                    return {k:[v[k] for v in values] for k in values[0]}
                ids=[]
                while text:
                    if text.startswith('<end>'):ids.append(999);text=text[5:]
                    else:ids.append(ord(text[0]));text=text[1:]
                return dict(input_ids=ids,attention_mask=[1]*len(ids))
            def encode(self,text,**kwargs):
                """Encode text. Inputs: content. Outputs: token IDs."""
                return self(text,**kwargs)['input_ids']
        from baseline.vanilla.prepare_corpus import encode_document_fragment
        tok=Tokenizer();text='before <end> after <end>'
        for terminal in (False,True):
            sample=encode_document_fragment([dict(text=text)],tok,terminal)
            self.assertEqual(sample['input_ids'].count(999),int(terminal))
            body=sample['input_ids'][:-1] if terminal else sample['input_ids']
            self.assertEqual(''.join(map(chr,body)),text)
            self.assertEqual(len(sample['input_ids']),len(sample['labels']))
        protected=document_content_tokenizer(tok)
        batch=protected(['<end>','short'],truncation=True,max_length=3)
        self.assertEqual([len(x) for x in batch['input_ids']],[3,3])
        self.assertEqual(batch['attention_mask'],[[1,1,1],[1,1,1]])

if __name__=='__main__':unittest.main()
