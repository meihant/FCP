"""Guard lossless Parquet loading and serial singleton timing."""
import argparse
import copy
import sys
import tempfile
import types
from pathlib import Path
import unittest
from unittest.mock import patch
from archive.tests.eval.test_unified import fixture
from eval.factoid_qa_eval.prepare_dataset import download_benchmark_bundle
from eval.speed_benchmark import summarize_speed, validate_speed_options, run_speed
from eval.share import write_json

class ParquetSource(unittest.TestCase):
    def test_pinned_root_file_and_exact_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            data=Path(directory)/'nq.parquet';data.write_bytes(b'fixture')
            rows=[fixture()];calls=[];commit='b'*40
            def download(repo,name,**kw):
                calls.append((repo,name,kw));return str(data)
            hub=types.SimpleNamespace(HfApi=lambda:types.SimpleNamespace(repo_info=lambda *a,**k:types.SimpleNamespace(sha=commit)),hf_hub_download=download)
            parquet=types.ModuleType('pyarrow.parquet');parquet.read_table=lambda path:types.SimpleNamespace(to_pylist=lambda:copy.deepcopy(rows))
            arrow=types.ModuleType('pyarrow');arrow.parquet=parquet
            with patch.dict(sys.modules,{'huggingface_hub':hub,'pyarrow':arrow,'pyarrow.parquet':parquet}):
                result,receipt=download_benchmark_bundle('nq','owner/new','dataset','main','')
                self.assertEqual(result,rows);self.assertEqual(calls[0][1],'nq.parquet')
                self.assertEqual(calls[0][2]['revision'],commit);self.assertEqual(receipt['revision'],commit)
                self.assertEqual(receipt['split'],'test');self.assertEqual(receipt['n'],1)
                with self.assertRaisesRegex(ValueError,'immutable'):
                    download_benchmark_bundle('nq','owner/new','dataset','main','',local_files_only=True)
                rows[0]['completion']=''
                with self.assertRaisesRegex(ValueError,'completion'):
                    download_benchmark_bundle('nq','owner/new','dataset',commit,'',local_files_only=True)

class SpeedProtocol(unittest.TestCase):
    def options(self,path):
        return argparse.Namespace(datasets=['nq'],architectures=['smollm360m'],batch_size=1,reuse_triples=False,
             engine='vllm',collect=False,plan=False,config=path/'assets.json',out=path/'output',methods=['fcp','colmlm','vanilla','kllm'])
    def test_weighted_rate_and_duplicate_rejection(self):
        rows=[dict(source_id='a',seconds=1,answer_tokens=10),dict(source_id='b',seconds=9,answer_tokens=18)]
        self.assertEqual(summarize_speed(rows)['answer_tokens_per_second'],2.8)
        with self.assertRaises(ValueError):summarize_speed(rows+rows)
    def test_no_cache_no_batch(self):
        a=self.options(Path('/tmp'));validate_speed_options(a)
        a.reuse_triples=True
        with self.assertRaises(ValueError):validate_speed_options(a)
        a.reuse_triples=False;a.batch_size=2
        with self.assertRaises(ValueError):validate_speed_options(a)
    def test_fixed_serial_order_and_failure_stops_later_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            args=self.options(Path(directory));write_json(args.config,{'models':{'smollm360m':{m:directory for m in args.methods}}})
            rows=[dict(fixture(),id=str(i)) for i in range(2735)];calls=[]
            def child(command,check):
                method=command[-1];calls.append(method)
                if method=='colmlm':raise RuntimeError('native smoke failed')
                write_json(args.out/method/'RESULTS.json',dict(passed=True,n=2735,answer_tokens_per_second=1))
            with patch('eval.factoid_qa_eval.prepare_dataset.load_benchmark_arguments',return_value=(rows,{'completion_version':'test'})),patch('eval.speed_benchmark.subprocess.run',side_effect=child):
                with self.assertRaisesRegex(RuntimeError,'native smoke'):run_speed(args)
            self.assertEqual(calls,['vanilla','kllm','colmlm'])

if __name__=='__main__':unittest.main()
