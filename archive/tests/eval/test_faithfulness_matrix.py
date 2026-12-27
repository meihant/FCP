"""Check the four-dataset matrix and group-specific aggregation."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from eval import benchmark as inference
from eval.run_inference import generate_benchmark_answers
from eval.share import run_baseline
from eval.share import write_json,hash_file

class FaithfulnessMatrix(unittest.TestCase):
    def test_all_architectures_reach_shared_generation_data_loader(self):
        """Accept every faithfulness cell. Inputs: 64 CLI selections. Outputs: shared loader calls."""
        for architecture in ('smollm135m', 'smollm360m', 'smollm17b', 'gemma1b'):
            for dataset in inference.FAITHFULNESS:
                for method in ('vanilla', 'kllm', 'colmlm', 'fcp'):
                    arguments = ['--dataset', dataset, '--architecture', architecture,
                                 '--method', method, '--checkpoint', 'model', '--out', 'results']
                    if method == 'colmlm':
                        arguments += ['--vendor-src', 'vendor', '--annotator-model', 'annotator']
                    elif method == 'kllm':
                        arguments += ['--ner-model', 'ner']
                    with self.subTest(architecture=architecture, dataset=dataset, method=method):
                        with patch('eval.factoid_qa_eval.prepare_dataset.load_benchmark_arguments',
                                   side_effect=RuntimeError('shared data loader reached')) as load:
                            with self.assertRaisesRegex(RuntimeError, 'shared data loader reached'):
                                if method == 'fcp':
                                    generate_benchmark_answers(arguments)
                                else:
                                    run_baseline(method, arguments)
                            load.assert_called_once()
                            args, task = load.call_args.args
                            self.assertEqual((args.architecture, args.method, task),
                                             (architecture, method, dataset))

    def test_four_cells_and_macro_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'assets.json';write_json(config,{})
            args=argparse.Namespace(out=root,config=config,datasets=list(inference.FAITHFULNESS),architectures=['smollm360m'],methods=['fcp'])
            cells=inference.benchmark_cells(args.datasets,args.architectures,args.methods);self.assertEqual(len(cells),4)
            for i,cell in enumerate(cells):
                folder=root/cell['dataset']/cell['architecture']/cell['method'];folder.mkdir(parents=True)
                pred=folder/'predictions.jsonl';pred.write_text('{}\n')
                write_json(folder/'CELL_COMPLETE.json',dict(passed=True,**cell,identity={'code':{},'config':{}},score={'alias_hit_percent':10*(i+1),'data':{'repo_id':'owner/dataset','revision':'a'*40,'prefix':''},'predictions_sha256':hash_file(pred)}))
            with patch.object(inference,'get_evaluation_code_identity',return_value={}):
                result=inference.collect_benchmark_scores(args)
                self.assertEqual(result['faithfulness_macro_percent'],{'smollm360m':{'fcp':25}})
                self.assertEqual(result['groundedness_macro_percent'],{})
                args.datasets=args.datasets[:3]
                self.assertEqual(inference.collect_benchmark_scores(args)['faithfulness_macro_percent'],{})
    def test_parser_accepts_four_datasets_and_keeps_groundedness_default(self):
        with patch.object(inference,'read_json',return_value={}),patch.object(inference,'run_benchmark_dataset') as run:
            inference.main(['--config','unused','--out','unused','--datasets',*inference.FAITHFULNESS,'--methods','fcp','--architectures','smollm360m'])
            self.assertEqual([c.args[2] for c in run.call_args_list],list(inference.FAITHFULNESS))
            run.reset_mock();inference.main(['--config','unused','--out','unused'])
            self.assertEqual([c.args[2] for c in run.call_args_list],list(inference.GROUNDEDNESS))

    def test_skip_is_forwarded_and_never_recorded_as_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);config=root/'assets.json';write_json(config,{})
            args=argparse.Namespace(out=root,config=config,datasets=['counterfact'],architectures=['smollm360m'],methods=['fcp'],
                repo_id='owner/data',repo_type='dataset',revision='a'*40,prefix='',cache_dir=None,local_files_only=True,
                plan=False,engine='vllm',triple_cache=None,reuse_triples=True,skip_smoke=True,batch_size=128,
                extraction_batch_size=2048,extraction_max_num_batched_tokens=8192,answer_batch_wait_ms=20,extraction_memory_utilization=.9)
            receipt={'revision':'a'*40}
            def stage(command,output):
                self.assertIn('--skip-smoke',command)
                output.mkdir(parents=True,exist_ok=True)
                predictions=output/'predictions.jsonl';predictions.write_text('{}\n')
                write_json(output/'run_identity.json',{'test':True})
                write_json(output/'SMOKE_SKIPPED.json',{'skipped':True,'identity':{'test':True}})
                write_json(output/'score.json',{'smoke':False,'n':1,'data':receipt,'predictions_sha256':hash_file(predictions)})
            with patch.object(inference,'load_benchmark_arguments',return_value=([{}],receipt)),patch.object(inference,'run_recorded_stage',side_effect=stage):
                inference.run_benchmark_dataset(args,{'models':{'smollm360m':{'fcp':directory}}},'counterfact')
            cell=inference.read_json(root/'counterfact/smollm360m/fcp/CELL_COMPLETE.json')
            self.assertTrue(cell['smoke_skipped']);self.assertFalse(cell['smoke_passed'])
