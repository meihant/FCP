import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import unittest
from train.preprocessing import *
from baseline.colmlm.prepare_corpus import restore_colmlm, FACT
from baseline.kllm.prepare_corpus import restore_kllm, recover_kllm_spans

class CapacityProbeTests(unittest.TestCase):
    def test_capacity_settings_do_not_mutate_training_protocol(self):
        """Check probe isolation and rank workloads. Inputs: powers-of-two batches. Outputs: unchanged training defaults."""
        from train.train import configure_capacity_probe
        from train import preprocessing
        original = dict(preprocessing.C)
        for batch in [2, 4, 8, 16, 32, 64, 128]:
            settings = configure_capacity_probe(batch, 10)
            self.assertEqual(settings['global_batch'], preprocessing.WORLD * batch)
            self.assertEqual(settings['gradient_accumulation'], 1)
            ranges = get_distributed_step_ranges(10 * preprocessing.WORLD * batch, batch=settings['global_batch'])
            self.assertEqual(len(ranges), 10)
            self.assertTrue(all(len(range(lo + rank, hi, preprocessing.WORLD)) == batch for lo, hi in ranges for rank in range(preprocessing.WORLD)))
        self.assertEqual(preprocessing.C, original)
        for batch, steps in [(0, 10), (-1, 10), (2, 3)]:
            with self.assertRaises(ValueError):configure_capacity_probe(batch, steps)


    def test_single_gpu_probe_keeps_formal_world_size(self):
        """Verify one-GPU benchmark isolation. Inputs: temporary topology. Outputs: four-GPU training defaults unchanged."""
        from unittest.mock import patch
        from train.train import configure_capacity_probe
        from train import preprocessing
        original = dict(preprocessing.C)
        with patch.object(preprocessing, 'WORLD', 1):
            settings = configure_capacity_probe(64, 10)
            self.assertEqual(settings['global_batch'], 64)
            self.assertEqual(settings['world_size'], 1)
            ranges = get_distributed_step_ranges(640, batch=64, world=1)
            self.assertEqual(len(ranges), 10)
        self.assertEqual(preprocessing.WORLD, 4)
        self.assertEqual(preprocessing.C, original)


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

    def test_method_tokenizers_register_only_their_own_markers(self):
        """Check independent vocabularies. Inputs: four native fixtures. Outputs: only each method's required additions."""
        import os
        from unittest.mock import patch
        from baseline.common.corpus_preparation import configure_baseline_environment, get_baseline_special_tokens
        from train.preprocessing import FCP_SPECIAL_TOKENS
        for method in ['fcp', 'vanilla', 'colmlm', 'kllm']:
            with patch.dict(os.environ):
                os.environ.pop('FCP_STRUCTURAL_TOKENS', None)
                if method != 'fcp':
                    configure_baseline_environment(method)
                tok = self.make_training_tokenizer()
                before = set(tok.get_vocab())
                markers = get_training_special_tokens()
                register_training_special_tokens(tok)
                self.assertEqual(set(tok.get_vocab()) - before, set(markers) - before)
                if method != 'fcp':
                    self.assertEqual(markers, get_baseline_special_tokens(method))
                    self.assertTrue(all(marker not in tok.get_vocab() for marker in FCP_SPECIAL_TOKENS))
                if method in ['fcp', 'vanilla']:
                    self.assertNotIn('<FACT>', tok.get_vocab())
                    self.assertNotIn('<PERSON>', tok.get_vocab())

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

    def test_colmlm_attributes_preserve_greater_than_and_quotes(self):
        """Preserve attribute boundaries. Inputs: navigation/math annotations. Outputs: exact fields/text."""
        original = 'Menu then Bash.'
        raw = 'Menu\nthen Bash.'
        annotated = ('<FACT q="Is 3 > 2?" a="Settings -> Control Panel">Menu</FACT>'
                     ' then <FACT q="What is \"Bash\"?" a="Bash">Bash</FACT>.')
        restored = restore_colmlm(original, annotated, raw)
        self.assertEqual([(m[1], m[2]) for m in FACT.finditer(restored)],
                         [(m[1], m[2]) for m in FACT.finditer(annotated)])
        self.assertEqual(FACT.sub(lambda m: m[3], restored), raw)

    def test_nested_colmlm_markup_keeps_original_text_as_fallback(self):
        """Reject source annotation corruption. Inputs: nested tags in fields. Outputs: unchanged raw text."""
        for annotated in ('<FACT q="Name?" a="La Mél<FACT>op>ée">Mélopée</FACT>',
                          '<FACT q="Bad <FACT q=\"Name?" a="x">Mélopée</FACT>',
                          '<FACT q="Name?" a="x"><FACT>Mélopée</FACT></FACT>'):
            audit = {}
            self.assertEqual(restore_colmlm('Mélopée', annotated, 'Mélopée', audit), 'Mélopée')
            self.assertEqual(audit['colmlm_nested_markup_fallback_rows'], 1)
            self.assertEqual(audit['colmlm_malformed_markup_fallback_rows'], 1)
        valid = '<FACT q="Is 2 > 1?" a="2 > 1">Mélopée</FACT>'
        self.assertEqual(restore_colmlm('Mélopée', valid, 'Mélopée', {}), valid)

    def test_colmlm_mapping_rejects_missing_and_shifted_entries(self):
        """Reject corrupt mappings. Inputs: packed fact/question metadata. Outputs: fail-closed checks."""
        from baseline.colmlm.prepare_corpus import validate_fact_question_alignment
        sample = dict(input_ids=[1, 2, 3], fact_positions=[0, 2],
                      fact_to_question_idx=[0, 1], question_fact_q_positions=[0, 1])
        validate_fact_question_alignment(sample)
        for mapping in ([0], [0, 2], [1, 0], [0, 0]):
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                validate_fact_question_alignment(dict(sample, fact_to_question_idx=mapping))
        validate_fact_question_alignment(dict(sample, fact_to_question_idx=[-1, 0],
                                             question_fact_q_positions=[0]))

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
            ranges=get_distributed_step_ranges(n, world=8)
            self.assertEqual([i for lo,hi in ranges for i in range(lo,hi)],list(range(n)))
            for lo,hi in ranges:
                self.assertLessEqual(hi-lo,128)
                self.assertTrue(all(len(range(lo+r,hi,8))>0 for r in range(8)))


class PublicEntrypointTests(unittest.TestCase):
    def test_fcp_entrypoints_are_complete_without_baseline_imports(self):
        """Check the ownership boundary. Inputs: public source tree. Outputs: complete FCP and separate baseline adapters."""
        root = Path(__file__).resolve().parents[2]
        self.assertFalse((root / 'train/common').exists())
        self.assertEqual({p.name for p in (root / 'baseline/common').glob('*.py')},
                         {'corpus_preparation.py', 'distributed_training.py'})
        for stage in ['preprocessing', 'train']:
            text = (root / 'train' / (stage + '.py')).read_text()
            self.assertNotIn('baseline.', text)
            self.assertNotIn('train.common', text)
        self.assertIn('def prepare_training_shard(', (root/'train/preprocessing.py').read_text())
        self.assertIn('def train_distributed_model(', (root/'train/train.py').read_text())

    def test_standalone_fcp_import_rejects_all_baseline_access(self):
        """Import FCP with baseline imports blocked. Inputs: isolated subprocess. Outputs: successful native FCP registration setup."""
        import subprocess
        script = """import sys,importlib.abc,os
class BlockBaselines(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname == 'baseline' or fullname.startswith('baseline.'):
            raise RuntimeError('FCP accessed a baseline module')
sys.meta_path.insert(0,BlockBaselines())
for key in ['FCP_CORPUS_ADAPTER','FCP_STRUCTURAL_TOKENS','FCP_EXTRA_CODE_PATHS']:
    os.environ.pop(key,None)
from train import preprocessing,train
assert set(preprocessing.FCP_SPECIAL_TOKENS).issubset(preprocessing.get_training_special_tokens())
assert preprocessing.load_preprocessing_adapter('fcp') is preprocessing
assert callable(train.train_distributed_model)
"""
        subprocess.run([sys.executable, '-B', '-c', script], cwd=Path(__file__).resolve().parents[2], check=True)

    def test_published_runtime_rejects_changed_source(self):
        """Check immutable runtime binding. Inputs: a modified pinned file. Outputs: rejection."""
        import json,tempfile
        from unittest.mock import patch
        from train import preprocessing as entrypoints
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
