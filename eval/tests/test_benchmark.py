"""Protect matrix coverage, shared preparation, and smoke failure propagation."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import inference as benchmark
from eval.share import write_json


class BenchmarkScheduling(unittest.TestCase):
    def options(self, folder):
        """Build portable test options. Inputs: temporary root. Outputs: CLI namespace."""
        return argparse.Namespace(out=folder, config=folder/'assets.json', datasets=list(benchmark.GROUNDEDNESS),
            architectures=list(benchmark.ARCHITECTURES), methods=list(benchmark.METHODS),
            repo_id='owner/data', repo_type='model', revision='a'*40, prefix='release', cache_dir=None, local_files_only=True, plan=False, engine='vllm', triple_cache=None, batch_size=128, extraction_batch_size=64, extraction_max_num_batched_tokens=8192, answer_batch_wait_ms=10, extraction_memory_utilization=.9)

    def test_full_matrix_has_96_unique_cells(self):
        """Check default coverage. Inputs: public defaults. Outputs: all required cells exactly once."""
        cells=benchmark.benchmark_cells()
        self.assertEqual(len(cells),96)
        self.assertEqual(len({tuple(c.values()) for c in cells}),96)

    def test_preparation_failure_prevents_generation(self):
        """Reject failed extraction smoke. Inputs: failing preparation stage. Outputs: no generation call."""
        with tempfile.TemporaryDirectory() as directory:
            args=self.options(Path(directory));args.methods=['kllm']
            with patch.object(benchmark,'load_benchmark_arguments',return_value=([{}],{'revision':'a'*40})), patch.object(benchmark,'prepare_shared_representations',side_effect=RuntimeError('GPU smoke failed')), patch.object(benchmark,'run_recorded_stage') as run:
                with self.assertRaisesRegex(RuntimeError,'smoke failed'):
                    benchmark.run_benchmark_dataset(args,{},'nq')
                run.assert_not_called()

    def test_generation_failure_stops_cell_release(self):
        """Keep failed runtime smoke from producing scores. Inputs: failed generation. Outputs: no completion receipt."""
        with tempfile.TemporaryDirectory() as directory:
            args=self.options(Path(directory));args.methods=['vanilla']
            config={'models':{a:{'vanilla':directory} for a in args.architectures}}
            with patch.object(benchmark,'load_benchmark_arguments',return_value=([{}],{'revision':'a'*40})), patch.object(benchmark,'run_recorded_stage',side_effect=RuntimeError('smoke failed')) as run:
                with self.assertRaisesRegex(RuntimeError,'smoke failed'):
                    benchmark.run_benchmark_dataset(args,config,'nq')
                self.assertEqual(run.call_count,1)
                self.assertFalse(list(Path(directory).rglob('CELL_COMPLETE.json')))

    def test_incomplete_matrix_has_no_macro_means(self):
        """Avoid partial comparison averages. Inputs: missing cells. Outputs: incomplete summary only."""
        with tempfile.TemporaryDirectory() as directory:
            args=self.options(Path(directory));write_json(args.config,{})
            summary=benchmark.collect_benchmark_scores(args)
            self.assertEqual(summary['expected'],96)
            self.assertFalse(summary['complete'])
            self.assertEqual(summary['groundedness_macro_percent'],{})

    def test_preparation_uses_extractor_tokenizer(self):
        """Share one extractor tokenizer. Inputs: FCP asset directory. Outputs: canonical preparation CLI."""
        with tempfile.TemporaryDirectory() as directory:
            args=self.options(Path(directory));folder=args.out/'representations/nq/fcp'
            def stage(command, output):
                """Emulate successful preparation. Inputs: argv/folder. Outputs: checked cache files."""
                write_json(output/'rows.json',[])
                write_json(output/'READY.json',dict(passed=True,smoke=False,sha256=benchmark.hash_file(output/'rows.json')))
                self.assertIn(str(Path(directory)/'tokenizer.json'),command)
                self.assertIn('--local-files-only',command)
                self.assertIn('representations',command)
            with patch.object(benchmark,'run_recorded_stage',side_effect=stage):
                self.assertEqual(benchmark.prepare_shared_representations(args,{'extractor':directory},'nq','fcp'),folder)

    def test_merge_keeps_first_exact_block_and_preserves_distinct_facts(self):
        """Check exact-only deduplication. Inputs: repeated facts and retries. Outputs: stable distinct blocks."""
        from eval.query_guided_triple_extraction_pipeline import merge_chunk_triples
        attempts={'a':[{'blocks':['old']},{'blocks':['x','x']}], 'b':[{'blocks':['x','y']}]}
        self.assertEqual(merge_chunk_triples(['a','b','a'],attempts),['x','y'])
        attempts['b'].append({'blocks':[]})
        self.assertEqual(merge_chunk_triples(['b'],attempts),['x','y'])
        self.assertEqual(merge_chunk_triples(['c'],{'c':[{'blocks':[]}]}),[])

    def test_merge_does_not_normalize_or_merge_similar_facts(self):
        """Preserve distinct text. Inputs: case, whitespace and qualifier variants. Outputs: unchanged fact order."""
        from eval.query_guided_triple_extraction_pipeline import merge_chunk_triples
        facts=['[Start]Alice[Mid-SR]born_in[Mid-RO]Paris[End]',
               '[Start]alice[Mid-SR]born_in[Mid-RO]Paris[End]',
               '[Start]Alice [Mid-SR]born_in[Mid-RO]Paris[End]',
               '[Start]Alice[Mid-SR]lives_in[Mid-RO]Paris[End]']
        attempts={'one':[{'blocks':facts+facts[:1]}]}
        self.assertEqual(merge_chunk_triples(['one','one'],attempts),facts)
        self.assertEqual(merge_chunk_triples(['one'],attempts),facts)
