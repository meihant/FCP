"""Verify explicit reuse policy, including empty cached results and fresh run isolation."""
import argparse
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval.generation import FCPPipeline, build_generation_parser, load_evidence_representations
from eval.share import read_json, write_json, hash_file, EVALUATION_ROOT
from test_fcp_stages import Extractor
from test_fcp_vllm import Tokenizer, record
import test_benchmark
from eval.factoid_qa_eval import run_benchmark as benchmark


def decode(group, budget):
    """Return source IDs as answers without initializing a GPU."""
    return [dict(generated_text=r['source_id'], generated_token_ids=[65], stop='eos') for r in group]


class ReusePipeline(unittest.IsolatedAsyncioTestCase):
    async def test_default_reuses_full_and_empty_but_extracts_missing(self):
        """An empty cached result is still reusable; only an absent triples key is missing."""
        ext = Extractor()
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=ext)
        missing = record('missing');del missing['triples']
        rows = [record('cached'), record('empty', triples='', fallback_to_raw=True), missing]
        before = copy.deepcopy(rows)
        with patch.object(pipe, '_generate_rows', side_effect=decode):
            result = await pipe.agenerate_batch(rows, return_details=True)
        self.assertEqual(ext.sizes, [1])
        self.assertEqual([a['reused_triples'] for a in result], [True, True, False])
        self.assertTrue(result[1]['fallback_to_raw'])
        self.assertEqual(rows, before)

    async def test_disabled_reuse_discards_stale_triples_and_failure_flags(self):
        """Force a new extraction for every input without mutating callers' cached records."""
        ext = Extractor()
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=ext, reuse_triples=False)
        rows = [record('old', triples='STALE'), record('empty', triples='', fallback_to_raw=True,
                extraction_failed=True, output_exhausted=True, _pipeline_extraction={'stale': True})]
        before = copy.deepcopy(rows)
        with patch.object(pipe, '_generate_rows', side_effect=decode):
            result = await pipe.agenerate_batch(rows, return_details=True)
        self.assertEqual(ext.sizes, [2])
        self.assertTrue(all(not a['reused_triples'] and not a['fallback_to_raw'] for a in result))
        self.assertEqual([a['triples'] for a in result], ['fact old', 'fact empty'])
        self.assertTrue(all(not a['reuse_triples'] for a in result))
        self.assertEqual(rows, before)

    def test_disabled_reuse_requires_extractor_before_loading_weights(self):
        """Never silently turn a timing request into raw-evidence answer-only decoding."""
        with self.assertRaisesRegex(ValueError, 'requires extractor_model'):
            FCPPipeline.from_pretrained('/missing', reuse_triples=False)
        with self.assertRaisesRegex(ValueError, 'boolean'):
            FCPPipeline.from_pretrained('/missing', reuse_triples='false')


class ReuseCLI(unittest.TestCase):
    def test_default_and_explicit_disable(self):
        """Dataset generation exposes an on-by-default boolean switch."""
        parser = build_generation_parser()
        args = ['--dataset', 'nq', '--method', 'fcp', '--architecture', 'smollm360m',
                '--checkpoint', '/model', '--out', '/output']
        self.assertTrue(parser.parse_args(args).reuse_triples)
        self.assertFalse(parser.parse_args(args + ['--no-reuse-triples']).reuse_triples)

    def test_representation_selection_and_run_local_resume(self):
        """No-reuse ignores external results but preserves current-run resume integrity."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);external = root/'cached';out = root/'run'
            row = dict(source_id='one', context='evidence', question='question', completion='prefix',
                       target='target', answers=['target'], required_alias_groups=[])
            receipt = dict(revision='a'*40, data_sha256='source', completion_version='v')
            protocol = read_json(EVALUATION_ROOT/'factoid_qa_eval/protocol.json')['extraction']
            def save(folder, triple):
                """Build a checked representation fixture for one exact input."""
                write_json(folder/'rows.json', [dict(row, triples=triple)])
                write_json(folder/'READY.json', dict(passed=True, method='fcp', dataset='nq',
                    data_sha256='source', sha256=hash_file(folder/'rows.json'),
                    chunk_tokenizer_sha256=protocol['chunk_tokenizer_sha256'], merge_policy=protocol['merge_policy']))
            save(external, 'OLD')
            args = argparse.Namespace(method='fcp', dataset='nq', representations=external,
                reuse_triples=True, smoke=False, repo_id='r', repo_type='model', prefix='p',
                extractor=Path('/extractor'), chunk_tokenizer=Path('/extractor/tokenizer.json'),
                ner_model=None, cache_dir=None, local_files_only=True)
            with patch('eval.generation.subprocess.run') as run:
                selected, _ = load_evidence_representations(args, [row], receipt, out)
                self.assertEqual(selected[0]['triples'], 'OLD');run.assert_not_called()
            args.reuse_triples=False
            def prepare(command, **kwargs):
                """Produce fresh triples only in the newly selected run directory."""
                folder = Path(command[command.index('--out')+1])
                self.assertEqual(folder, out/'fresh_representations');save(folder, 'NEW')
            with patch('eval.generation.subprocess.run', side_effect=prepare) as run:
                selected, _ = load_evidence_representations(args, [row], receipt, out)
                self.assertEqual(selected[0]['triples'], 'NEW')
                load_evidence_representations(args, [row], receipt, out)
                self.assertEqual(run.call_count, 1)
            self.assertEqual(read_json(external/'rows.json')[0]['triples'], 'OLD')

    def test_matrix_disabled_reuse_skips_shared_cache(self):
        """Forward the selected policy and extractor to each fresh FCP run."""
        with tempfile.TemporaryDirectory() as directory:
            args=test_benchmark.BenchmarkScheduling().options(Path(directory))
            args.reuse_triples=False;args.methods=['fcp'];args.architectures=['smollm360m']
            config=dict(models={'smollm360m':{'fcp':directory}}, extractor='/extractor')
            with patch.object(benchmark,'load_benchmark_arguments',return_value=([{}],{'revision':'a'*40})), \
                 patch.object(benchmark,'prepare_shared_representations') as prepare, \
                 patch.object(benchmark,'run_recorded_stage',side_effect=RuntimeError('stop at GPU')) as run:
                with self.assertRaisesRegex(RuntimeError,'stop at GPU'):
                    benchmark.run_benchmark_dataset(args,config,'nq')
                prepare.assert_not_called()
                command=run.call_args.args[0]
                self.assertIn('--no-reuse-triples', command)
                self.assertIn('--extractor', command)
                self.assertNotIn('--representations', command)


if __name__ == '__main__':
    unittest.main()
