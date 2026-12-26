"""CPU checks for the common offline evaluation driver."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from eval import generation as g
from eval import share
from experiments.factscore.prompt_inputs import control_ids


def parse(*flags):
    return share.parse_generation_args(g.build_generation_parser(), flags)


class GenerationSuite(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_dataset_lists_and_worker_override(self):
        names = [*g.QA, 'factscore']
        csv = ','.join(names)
        self.assertEqual(parse('--dataset', csv).dataset, names)
        self.assertEqual(parse('--dataset', *names).dataset, names)
        self.assertEqual(parse('--dataset', 'NQ,', 'SQuAD', 'TriviaQA,HotpotQA,2WikiMultiHopQA').dataset, list(g.QA))
        self.assertIsNone(parse().dataset)
        self.assertEqual(g.CONFIG['datasets'], list(g.QA))
        for name in names:
            worker = parse('--dataset', csv, '--dataset', name)
            self.assertEqual(worker.dataset, [name])
            self.assertEqual(worker.max_new_tokens, 128 if name == 'factscore' else 32)

    def test_invalid_dataset_lists(self):
        for value in ('nq,,squad', 'nq,', 'nq,unknown', 'nq,NQ'):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                g.main(['--dataset', value, '--plan'])

    def test_methods_and_policies(self):
        for method in g.METHODS:
            for dataset in g.DATASETS:
                args = parse('--dataset', dataset, '--method', method)
                self.assertEqual(args.retrieval_only, method == 'co-lmlm')
                self.assertEqual(args.backend == 'official_hf', method.startswith('co-lmlm'))
                self.assertEqual((args.max_new_tokens, args.decoding.temperature, args.decoding.top_p),
                                 (128, 0.7, 0.9) if dataset == 'factscore' else (32, 0, 1))
                self.assertFalse(args.show_examples)
        self.assertTrue(parse('--show-examples').show_examples)
        for flag in ('--seed', '--temperature', '--top-k', '--max-new-tokens'):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse(flag, '1')

    def test_index_setup_is_opt_in_and_limited_to_the_default_path(self):
        index = self.root / 'wiki' / 'factscore' / 'index'
        flags = ['--evidence', 'retrieval', '--wiki', str(index)]
        with (patch.object(g, 'WORK', self.root),
              patch('eval.build_factscore_index.prepare_default_index') as prepare):
            for extra in ([], ['--allow-download', '--plan'],
                          ['--allow-download', '--wiki', str(self.root / 'custom')]):
                with self.assertRaisesRegex(ValueError, 'does not exist'):
                    g.wiki_index(parse(*flags, *extra))
            prepare.assert_not_called()
            prepare.side_effect = lambda root: (root / 'factscore' / 'index').mkdir(parents=True)
            self.assertEqual(g.wiki_index(parse(*flags, '--allow-download')), index.resolve())
            self.assertEqual(g.wiki_index(parse(*flags, '--allow-download')), index.resolve())
            prepare.assert_called_once_with(self.root / 'wiki')

    def test_index_setup_reuses_local_database_and_checks_snapshot(self):
        from eval import build_factscore_index as builder
        db = self.root / 'enwiki-20230401.db'
        db.write_bytes(b'incomplete database')
        with patch.object(builder, 'configure_java'), self.assertRaisesRegex(ValueError, 'checksum'):
            builder.prepare_default_index(self.root)
        self.assertFalse((self.root / 'factscore').exists())
        self.assertEqual(db.read_bytes(), b'incomplete database')

    def test_retrieval_replaces_gold_and_reuses_ranking(self):
        index = self.root / 'wiki' / 'index'
        index.mkdir(parents=True)
        (index / 'segments_1').write_text('snapshot')
        args = parse('--evidence', 'retrieval', '--wiki-root', str(self.root), '--wiki', 'wiki',
                     '--retrieval-cache', str(self.root / 'cache'), '--reranker', 'qwen', '--topk', '1')
        original = [dict(question='What?', evidence='gold', answer='target')]
        source = dict(data_sha256='gold')
        hits = [dict(text='first'), dict(text='second')]

        def rank(folder, dest, queries, model, size):
            self.assertEqual(queries, ['What?'])
            ranked = g.rerank('What?', g.cached_hits(folder, 'What?'), lambda pairs: [0.1, 0.8], size)
            g.fill_cache(dest, [('What?', ranked)])

        with (patch.object(share, 'load_generation_data', return_value=(original, source)),
              patch.object(share, 'get_model_identity', return_value={'model': 'qwen'}),
              patch.object(g, 'bm25_search', return_value=[('What?', hits)]) as search,
              patch.object(g, 'isolated', side_effect=lambda fn, *a: rank(*a)) as worker):
            first, one = g.load_data(args, 'nq')
            args.retrieval_top_k = 2
            second, two = g.load_data(args, 'nq')
        search.assert_called_once_with(index.resolve(), ['What?'], 100)
        worker.assert_called_once()
        self.assertEqual(first[0]['evidence'], 'second')
        self.assertEqual(second[0]['evidence'], 'second\n\nfirst')
        self.assertEqual(original[0]['evidence'], 'gold')
        self.assertNotEqual(g.representation_source(one), g.representation_source(two))

    def test_factscore_uses_only_topics_for_retrieval(self):
        args = parse('--dataset', 'factscore', '--evidence', 'retrieval', '--wiki', 'wiki')
        rows = [dict(topic='A', completion='A is', source_id='0')]
        with (patch('eval.factscore_eval.load_topics', return_value=(rows, {})) as load,
              patch.object(g, 'retrieve', return_value=([[dict(text='passage')]], {})) as search):
            data, _ = g.load_data(args, 'factscore')
        load.assert_called_once_with(topics_only=True)
        search.assert_called_once_with(args, ['A is'])
        self.assertEqual(data[0]['context'], 'passage')

    def test_three_seeds_and_one_example(self):
        rows = [dict(topic='A', completion='A is', source_id='0', context='text')]
        seeds = []

        def score(args, argv, public, receipt):
            self.assertEqual(args.decoding.seed, args.seed)
            seeds.append(args.seed)
            share.write_json(args.out / 'runtime_input.json', public)
            share.write_json(args.out / 'score.json', dict(n=1, factscore_percent=2 * args.seed))

        with (patch.object(g, 'load_data', return_value=(rows, {})),
              patch.object(g, 'generate_and_score', side_effect=score),
              patch.object(g, 'print_examples') as preview):
            g.main(['--dataset', 'factscore', '--method', 'vanilla', '--checkpoint', 'custom',
                    '--out', str(self.root), '--show-examples'])
        preview.assert_called_once_with('factscore', self.root / 'seed-42', rows)
        self.assertEqual(seeds, [42, 43, 44])
        summary = share.read_json(self.root / 'summary.json')
        self.assertEqual(summary['mean_percent'], 86)
        self.assertEqual(summary['sample_variance_pp2'], 4)

    def test_control_inputs(self):
        class Tokenizer:
            def encode(self, text):
                return text
        row = dict(context='gold', completion='A is', triples='[Start]A[Mid-SR]was_in[Mid-RO]B[End]')
        def prompt(method, mode):
            return control_ids(Tokenizer(), row, method, mode)[0]
        self.assertEqual(prompt('vanilla', 'raw'), 'gold\n\nA is')
        self.assertEqual(prompt('vanilla', 'guided_triples'), 'A was in B\n\nA is')
        self.assertIn('gold<|im_end|>', prompt('fcp', 'raw'))
        self.assertIn(row['triples'], prompt('fcp', 'guided_triples'))
        row['triples'] = ''
        self.assertNotIn('gold', prompt('fcp', 'guided_triples'))
