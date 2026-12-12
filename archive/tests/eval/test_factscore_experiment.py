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

    def test_fixed_two_arm_scope(self):
        """The random example contains exactly the two requested input conditions."""
        self.assertEqual([(m['method'], m['input_mode']) for m in protocol.MODELS],
                         [('fcp', 'native'), ('fcp', 'random_chatml')])
        self.assertEqual(protocol.CONFIG['generation']['max_new_tokens'], 128)

    def test_reject_changed_protocol(self):
        """A factoid answer budget cannot silently replace the biography budget."""
        self.config['generation']['max_new_tokens'] = 32
        with self.assertRaises(AssertionError):
            self.bind()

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
