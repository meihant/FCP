"""CPU regression checks for the portable FActScore protocol and integrity gates."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / 'experiments/factscore'


def module(name):
    """Load an experiment module without replacing unrelated protocol modules."""
    spec = importlib.util.spec_from_file_location('factscore_test_' + name, SOURCE / (name + '.py'))
    loaded = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'protocol': protocol} if name != 'protocol' else {}):
        spec.loader.exec_module(loaded)
    return loaded


protocol = module('protocol')


class FactscoreProtocolTests(unittest.TestCase):
    def setUp(self):
        """Create an isolated config using real example protocol values."""
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = json.loads((SOURCE / 'config.random.example.json').read_text())
        self.config['output'] = str(self.root / 'results')
        self.config['resources'] = str(self.root / 'resources')
        self.path = self.root / 'config.json'
        self.bind()

    def bind(self):
        """Write and configure the current test plan."""
        self.path.write_text(json.dumps(self.config))
        protocol.configure(self.path)

    def test_single_fcp_setup(self):
        """The default work directory needs no baseline checkpoints or annotators."""
        setup = module('setup_scorer')
        setup.write_fcp_config(self.root)
        path = self.root / 'configs/factscore-fcp.json'
        protocol.configure(path)
        self.assertEqual(protocol.MODELS, [dict(name='fcp', method='fcp', input_mode='native',
                                               path=str(self.root / 'models/FCP-360M'))])
        self.assertEqual(protocol.EXTRACTOR, self.root / 'models/Qwen3-8B')
        self.assertEqual(protocol.SCORER, self.root / 'factscore/OpenFActScore')
        self.assertIsNone(protocol.ANNOTATOR)
        self.assertIsNone(protocol.NER)
        self.assertEqual(protocol.CONFIG['wiki_database'], str(self.root / 'wiki/enwiki-20230401.db'))
        setup.write_fcp_config(self.root)
        path.write_text('{"custom": true}')
        with self.assertRaises(FileExistsError):
            setup.write_fcp_config(self.root)
        self.assertEqual(json.loads(path.read_text()), {'custom': True})

    def test_punkt_checksum(self):
        """Reject a corrupt cached tokenizer before unpacking any files."""
        archive = self.root / 'nltk_data/tokenizers/punkt_tab.zip'
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            module('setup_scorer').prepare_punkt(self.root)
        self.assertFalse((archive.parent / 'punkt_tab').exists())

    def test_fixed_two_arm_scope(self):
        """The random example contains exactly the two requested input conditions."""
        self.assertEqual([(m['method'], m['input_mode']) for m in protocol.MODELS],
                         [('fcp', 'native'), ('fcp', 'random_chatml')])
        self.assertEqual(protocol.CONFIG['generation']['max_new_tokens'], 128)

    def test_npm_protocol(self):
        """Require compatible examples, isolated caches and the documented scoring defaults."""
        from types import SimpleNamespace
        from unittest.mock import Mock
        for path in SOURCE.glob('config*example.json'):
            config = json.loads(path.read_text())
            self.assertEqual(config['generation']['batch_size'], 128)
            self.assertIs(config['scoring']['is_npm'], True)
            self.assertIn('facebook/npm-single', config['scorer_model_revisions'])
        scorer = Mock()
        batches = Mock(return_value=dict(decisions=[[]], score=0., init_score=0.,
                                         respond_ratio=0., num_facts_per_response=0.))
        stubs = {'factscore.factscorer': SimpleNamespace(FactScorer=scorer),
                 'transformers': SimpleNamespace(set_seed=Mock()),
                 'batch_scoring': SimpleNamespace(score_batched=batches)}
        with patch.dict(sys.modules, stubs), patch.object(sys, 'path', sys.path.copy()), \
                patch.dict(protocol.os.environ, {}, clear=True):
            scoring = module('score_biographies')
            scoring.SCORER = self.root
            original = Path.cwd()
            result = scoring.score_texts([dict(topic='A', output='A is')], self.root)
            self.assertEqual(Path.cwd(), original)
            self.assertEqual(protocol.os.environ['FACTSCORE_NPM_MODEL'], str(protocol.RESOURCES / 'models/npm-single'))
        self.assertIs(scorer.call_args.kwargs['is_npm'], True)
        self.assertEqual(Path(scorer.call_args.kwargs['cache_dir']).name, 'is_npm1-afg128-afv128-retrieval128')
        self.assertEqual(batches.call_args.args[-2:], (128, 128))
        self.assertEqual(result['retrieval_batch_size'], 128)

    def test_npm_switch(self):
        """Read the boolean directly from the config and keep other scoring settings fixed."""
        self.config['scoring']['is_npm'] = False
        self.bind()
        self.assertIs(protocol.CONFIG['scoring']['is_npm'], False)
        self.config['scoring']['is_npm'] = 'false'
        with self.assertRaisesRegex(ValueError, 'is_npm'):
            self.bind()
        self.config['scoring'].update(is_npm=True, gamma=1)
        with self.assertRaises(AssertionError):
            self.bind()

    def test_fcp_batch_defaults(self):
        """Keep QA defaults and honor explicit sizes for preparation and generation."""
        from eval import generation
        base = ['--checkpoint', '/model', '--triple-cache', '/cache', '--out', '/output']
        with patch.object(generation, 'prepare_triples') as prepare:
            generation.main(base + ['--prepare-only', '--dataset', 'nq', 'factscore'])
            self.assertEqual(prepare.call_args.args[1], ['nq', 'factscore'])
            self.assertEqual(prepare.call_args.args[0].extraction_batch_size, 128)
            generation.main(base + ['--prepare-only', '--dataset', 'factscore', '--extraction-batch-size', '32'])
            self.assertEqual(prepare.call_args.args[0].extraction_batch_size, 32)
        with patch.object(generation, 'dispatch_batch', return_value=True) as dispatch:
            for dataset, flags, expected in [('factscore', [], 128), ('nq', [], 128),
                                             ('factscore', ['--batch-size=128'], 128),
                                             ('factscore', ['--batch-size', '16'], 16)]:
                generation.main(base + ['--dataset', dataset] + flags)
                self.assertEqual(dispatch.call_args.args[1].batch_size, expected)

    def test_reject_changed_protocol(self):
        """A factoid answer budget cannot silently replace the biography budget."""
        self.config['generation']['max_new_tokens'] = 32
        with self.assertRaises(AssertionError):
            self.bind()

    def test_matched_modes_require_guided_extraction_and_supported_models(self):
        """Reject context-only triples mislabeled as guided and incompatible model methods."""
        self.config['models'] = [dict(self.config['models'][0], input_mode='guided_triples')]
        with self.assertRaises(AssertionError): self.bind()
        self.config['extraction_mode'] = 'query_guided'
        for method in ('vanilla', 'fcp'):
            for mode in ('raw', 'guided_triples'):
                self.config['models'][0].update(method=method, input_mode=mode)
                self.bind()
        self.config['models'][0]['method'] = 'kllm'
        with self.assertRaises(AssertionError): self.bind()

    def test_plain_triples_preserve_entity_text_and_empty_input(self):
        """Simplification must not rewrite punctuation, entity underscores or empty evidence."""
        inputs = module('prompt_inputs')
        self.assertEqual(inputs.plain_triples('[Start]A_B, Jr.[Mid-SR]was_born_in[Mid-RO]C_D[End]'),
                         'A_B, Jr. was born in C_D')
        self.assertEqual(inputs.plain_triples(''), '')
        with self.assertRaises(AssertionError): inputs.plain_triples('unstructured evidence')

    def test_retrieval_only_is_explicit_and_colmlm_only(self):
        """Inputs: model flags. Outputs: valid Co-LMLM config or rejection."""
        self.config['models'][0].update(method='colmlm', retrieval_only=True)
        self.bind()
        self.assertTrue(protocol.MODELS[0]['retrieval_only'])
        self.config['models'][0]['method'] = 'vanilla'
        with self.assertRaises(AssertionError): self.bind()
        self.config['models'][0].update(method='colmlm', retrieval_only='false')
        with self.assertRaises(AssertionError): self.bind()

    def test_retrieval_only_keeps_index_evidence(self):
        """Inputs: fake retrieval backend. Outputs: evidence indexed, prefix decoded."""
        import ast
        from types import SimpleNamespace
        tree = ast.parse((ROOT / 'baseline/colmlm/retrieval.py').read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ('build_golden_prompts', 'build_retrieval_only_prompts', 'hash_prompt_text')]
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OnlineSystem')
        run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        import hashlib, time
        env = dict(hashlib=hashlib, time=time, torch=SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None)),
                   GOLDEN_PROMPT_POLICY='context_completion_context_index_v1')
        exec(compile(ast.Module(body=nodes+[run], type_ignores=[]), '<retrieval>', 'exec'), env)
        observed = {}
        def indexes(contexts, identities):
            observed['indexed'] = contexts
            return [SimpleNamespace(identity=identities[0])], [{}], {}
        def generate(prompts, indexes):
            observed['prompts'] = prompts
            return [dict(retrieved=[])]
        fake = SimpleNamespace(prepare_indexes=indexes, batched=SimpleNamespace(generate=generate))
        _, audit, _ = env['run'](fake, ['Evidence marker'], ['The answer is'], ['0'], retrieval_only=True)
        self.assertEqual(observed, dict(indexed=['Evidence marker'], prompts=['The answer is']))
        self.assertEqual(audit[0]['context_usage'], 'index_only')
        env['run'](fake, ['Evidence marker'], ['The answer is'], ['0'])
        self.assertEqual(observed['prompts'], ['Evidence marker\n\nThe answer is'])

    def test_reject_empty_chatml_and_unsafe_model_name(self):
        """Unsupported arms and output path traversal fail configuration."""
        self.config['models'][1]['input_mode'] = 'empty_chatml'
        with self.assertRaises(AssertionError): self.bind()
        self.config['models'][1]['input_mode'] = 'random_chatml'
        self.config['models'][1]['name'] = '../outside'
        with self.assertRaises(AssertionError): self.bind()

    def test_sampling_exact_budget_and_determinism(self):
        """Fixed input identity reproduces the exact donor trace even at clipped boundaries."""
        inputs = module('prompt_inputs')
        pool = [('doc0', [49153, 10, 49154, 20, 49155, 30, 49156]),
                ('doc1', [49153, 11, 49154, 21, 49155, 31, 49156])]
        for budget in (1, 7, 8, 9, 100):
            first = inputs.sample(pool, budget, ['0', 'evidence', 'Name is'])
            second = inputs.sample(pool, budget, ['0', 'evidence', 'Name is'])
            self.assertEqual(first, second)
            self.assertEqual(len(first[0]), budget)
        self.assertEqual(inputs.sample(pool, 1, ['x'])[1][0]['clipped'], True)

    def test_historical_extraction_parser(self):
        """Keep the evaluated relaxed parser and first whitespace-normalized duplicate."""
        inputs = module('prepare_inputs')
        first = '[Start]Alice  Smith[Mid-SR]born_in[Mid-RO]Paris[End]'
        duplicate = first.replace('Alice  Smith', 'Alice Smith')
        self.assertEqual(inputs.retained(first + '\n' + duplicate + '\n[Start]unfinished'), [first])
        self.assertEqual(inputs.retained('[Start][Mid-SR][Mid-RO][End]'), [])

    def test_mutated_source_or_asset_rejected(self):
        """A pinned output cannot resume under changed source or input bytes."""
        asset = self.root / 'asset'
        asset.write_text('original')
        protocol.OUT.mkdir()
        lock = dict(config=protocol.CONFIG, code=protocol.code_identity(), files={str(asset): protocol.sha(asset)})
        protocol.save(protocol.OUT / 'RUN_LOCK.json', lock)
        stub = type('Scorer', (), {'verify_scorer': staticmethod(lambda _: None)})
        with patch.dict(sys.modules, {'setup_scorer': stub}):
            protocol.verify_lock()
            asset.write_text('changed')
            with self.assertRaises(AssertionError): protocol.verify_lock()
            asset.write_text('original')
            lock['code']['run.py'] = 'changed'
            protocol.save(protocol.OUT / 'RUN_LOCK.json', lock)
            with self.assertRaises(AssertionError): protocol.verify_lock()

    def test_population_and_evidence_integrity(self):
        """The complete ordered population is mandatory; altered contexts cannot be accepted."""
        protocol.RESOURCES.mkdir()
        topics = ['Topic ' + str(i) for i in range(500)]
        (protocol.RESOURCES / 'topics.txt').write_text('\n'.join(topics) + '\n')
        rows = [dict(source_id=str(i), topic=t, completion=t+' is', context='evidence',
                     context_sha256=protocol.hashlib.sha256(b'evidence').hexdigest()) for i,t in enumerate(topics)]
        def seal():
            """Write a consistent file receipt while leaving semantic checks active."""
            protocol.save(protocol.OUT / 'evidence.json', rows)
            protocol.save(protocol.OUT / 'INPUTS_READY.json', dict(passed=True,n=500,data_sha256=protocol.sha(protocol.OUT / 'evidence.json')))
        seal()
        self.assertEqual(len(protocol.verify_inputs()), 500)
        rows.reverse(); seal()
        with self.assertRaises(AssertionError): protocol.verify_inputs()
        rows.reverse(); rows[0]['context'] = 'tampered'; seal()
        with self.assertRaises(AssertionError): protocol.verify_inputs()


if __name__ == '__main__':
    unittest.main()
