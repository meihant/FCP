import gzip,importlib.util,json,subprocess,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'_current'))
from suite import read,sha,data,model_input,rescore
from cli import source,verify_package,preprocess
from scoring import contains
from relaxed_blocks_reference import blocks

class Protocol(unittest.TestCase):
    def test_packaged_population_and_maps(self):
        verify_package();p=read(ROOT/'protocol.json');total=0
        for task,spec in p['datasets'].items():
            golden=data(task);self.assertEqual(len(golden),spec['n']);total+=len(golden)
            for evidence in ['golden_evidence']+(['retrieval_evidence'] if task in p['groundedness'] else []):
                raw=source(task,evidence);rows=data(task,raw)
                self.assertEqual([r['source_id'] for r in rows],[r['source_id'] for r in golden])
                for g,r in zip(golden,rows):
                    for key in ['question','completion','target','answers','required_alias_groups']:self.assertEqual(g.get(key),r.get(key))
                prefix='' if evidence=='golden_evidence' else 'retrieval_'
                anon=ROOT/task/'data'/(prefix+'kllm.json.gz');aa=read(anon);receipt=read(anon.with_suffix('.READY.json'))
                self.assertEqual(receipt['data_sha256'],sha(raw));self.assertEqual(receipt['sha256'],sha(anon))
                self.assertEqual([r['source_id'] for r in rows],[r['source_id'] for r in aa])
                fcp=data(task,source(task,evidence,'fcp'));self.assertEqual([r['source_id'] for r in fcp],[r['source_id'] for r in rows])
                for a,b in zip(fcp,rows):
                    for key in ['context','completion','question','target','answers']:self.assertEqual(a.get(key),b.get(key))
        self.assertEqual(total,85808)
    def test_no_universal_filter_and_correct_scope(self):
        p=read(ROOT/'protocol.json');self.assertEqual(p['scope']['total_cells'],208)
        self.assertEqual(p['decoding']['max_answer_tokens'],32)
        with self.assertRaises(ValueError):source('zsre','retrieval_evidence')
    def test_fallback_and_salvage(self):
        row=dict(context='Original evidence.',completion='The city is',triples='')
        self.assertTrue(model_input('fcp',row).endswith('Original evidence.\n\nThe city is'))
        self.assertEqual(model_input('vanilla',row),'Original evidence.\n\nThe city is')
        good='[Start]A[Mid-SR]r[Mid-RO]B[Mid-RO]C[End]'
        self.assertEqual(blocks('[Start]unfinished'+good+'[Start]unfinished'),[good])
    def test_numeric_scoring_and_row_integrity(self):
        self.assertFalse(contains('15','5'));self.assertFalse(contains('-5','5'));self.assertTrue(contains('1,000','1000'))
        rows=[dict(source_id='a',target='Paris',answers=['Paris'])]
        with self.assertRaises(AssertionError):rescore('nq',[],rows)
    def test_out_is_forwarded_not_abbreviated(self):
        module=types.ModuleType('extract');called=[]
        module.main=lambda task:called.append((task,list(sys.argv)))
        with patch.dict(sys.modules,{'extract':module}),patch('cli.verify_package'),patch.object(sys,'argv',['pre-processing.py','--stage','extract','--model','model','--out','destination']):preprocess('nq')
        self.assertEqual(called[0][0],'nq');self.assertIn('--out',called[0][1])
    def test_entrypoint_help(self):
        for task in read(ROOT/'protocol.json')['datasets']:
            for name in ['pre-processing.py','generation.py','evaluation.py']:
                p=subprocess.run([sys.executable,str(ROOT/task/name),'--help'],capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stderr)
    def test_co_lmlm_import_collision(self):
        from runtime_paths import activate_colmlm
        common=types.ModuleType('common');common.driver_value=42
        with tempfile.TemporaryDirectory() as d:
            vendor=Path(d);(vendor/'lmlm').mkdir();(vendor/'common.py').write_text('def register_pyrallis_encoders(): return "vendor"\n')
            old=list(sys.path)
            try:
                with patch.dict(sys.modules,{'common':common}):
                    activate_colmlm(vendor)
                    self.assertEqual(common.driver_value,42);self.assertEqual(common.register_pyrallis_encoders(),'vendor')
            finally:sys.path[:]=old
if __name__=='__main__':unittest.main()
