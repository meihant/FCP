"""Verify baseline method selection and preservation of shared evaluation guards."""
import contextlib
import importlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from baseline.kllm import generation as kllm
from baseline.vanilla import generation as vanilla
from eval import share

ARGUMENTS = ['--dataset', 'nq', '--architecture', 'smollm360m',
             '--checkpoint', 'model', '--out', 'results']
METHOD_OPTIONS = {
    'vanilla': [],
    'kllm': ['--ner-model', 'ner'],
    'colmlm': ['--vendor-src', 'vendor', '--annotator-model', 'annotator'],
}


def write_example_fixture(out, count):
    """Write aligned inputs and predictions for a simulated worker with the requested row count."""
    rows = [dict(source_id=str(i), context=f'Evidence {i}\nSecond line', completion='The answer is',
                 answers=['Paris', 'City of Paris']) for i in range(count)]
    share.write_json(out / 'runtime_input.json', rows)
    with (out / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for row in rows:
            print(json.dumps(dict(source_id=row['source_id'], generated_text=' Paris',
                                  match=dict(correct=True))), file=stream)


class BaselineGenerationCLI(unittest.TestCase):
    """Exercise actual CLI parsing without loading models or downloading data."""

    def test_entrypoints_select_their_method(self):
        """Inputs: baseline modules. Outputs: matching fixed-method shared calls."""
        for method, options in METHOD_OPTIONS.items():
            entry = importlib.import_module(f'baseline.{method}.generation')
            with (self.subTest(method=method),
                  patch.object(share, 'load_generation_data', return_value=([], {'completion_version': 'v1'})),
                  patch.object(share, 'get_model_identity', return_value={}),
                  patch.object(share, 'run_generation', side_effect=lambda args, *a, **kw: setattr(args, 'anonymous', {})) as run,
                  patch.object(entry, 'build_runtime_records', create=True),
                  patch.object(entry, 'print_examples', create=True)):
                entry.main(ARGUMENTS + options)
                run.assert_called_once()
                args, argv, _, _, predict = run.call_args.args[:5]
                self.assertEqual(args.method, method)
                self.assertEqual(argv, ARGUMENTS + options)
                self.assertIs(predict, entry.generate)
                self.assertEqual(args.skip_smoke, method in ('vanilla', 'kllm'))

    def test_conflicting_methods_and_smoke_flags_are_rejected(self):
        """Reject conflicting method or smoke options before loading any data."""
        for method, options in METHOD_OPTIONS.items():
            with self.subTest(method=method), contextlib.redirect_stderr(io.StringIO()):
                parser = share.generation_parser(method)
                with self.assertRaises(SystemExit):
                    parser.parse_args(ARGUMENTS + options + ['--method', 'fcp'])
                flags = ['--skip-smoke']
                with patch.object(share, 'load_generation_data') as load, self.assertRaises(SystemExit):
                    share.run_baseline(method, ARGUMENTS + options + flags)
                load.assert_not_called()
        self.assertEqual(share.generation_parser('fcp').parse_args(ARGUMENTS).method, 'fcp')

    def test_vanilla_full_answers_only(self):
        """Return only full model outputs with source IDs, without a second decode."""
        rows = [dict(source_id=str(i), context='Paris', completion='The city is') for i in range(2)]
        tokenizer = SimpleNamespace(encode=lambda prompt, **kwargs: [1, 2])
        engine = SimpleNamespace(tokenizer=tokenizer, window=8192, generate_rows=lambda inputs, budget: [
            dict(generated_text=' Paris', generated_token_ids=[3] * budget) for _ in inputs])
        answers = vanilla.generate_batch(engine, rows, 32)
        self.assertEqual(answers, [dict(source_id=str(i), generated_text=' Paris',
                                        generated_token_ids=[3] * 32) for i in range(2)])

    def test_kllm_batch_restores_each_answer(self):
        """Preserve KID markers through decoding and restore each record's own name."""
        prompts = []
        def encode(prompt, **kwargs):
            """Collect the anonymized model inputs and return a token."""
            prompts.append(prompt)
            return [1]

        def decode(ids, **kwargs):
            """Check EOS filtering and return the shared placeholder."""
            self.assertEqual(ids, [2])
            self.assertFalse(kwargs['skip_special_tokens'])
            return '<GPE> <KID_A>'

        engine = SimpleNamespace(window=8192, eos_ids={0}, tokenizer=SimpleNamespace(encode=encode, decode=decode),
                                 generate_rows=lambda batch, budget: [dict(generated_token_ids=[2, 0]) for _ in batch])
        rows = [dict(source_id=name) for name in ('Paris', 'Rome')]
        maps = {name: kllm.anonymize_inputs(name, 'The city is', [
            dict(start=0, end=len(name), surface=name, placeholder='<GPE> <KID_A>')
        ]) for name in ('Paris', 'Rome')}
        answers = kllm.generate_batch(engine, rows, 32, anonymous=maps)
        self.assertEqual(prompts, ['<GPE> <KID_A>\n\nThe city is'] * 2)
        self.assertEqual([a['generated_text'] for a in answers], ['Paris', 'Rome'])
        self.assertTrue(all('first_10_text' not in a for a in answers))

    def test_kllm_examples_show_original_and_anonymized_text(self):
        """Match saved and in-memory KLLM prompts by ID and score only the restored answer."""
        rows = [dict(source_id='one', context='Paris is in France.', completion='The capital of France is',
                     target='Paris', answers=['Paris'])]
        item = dict(source_id='one', context='<KID_A> is in <KID_B>.', query='The capital of <KID_B> is')
        prediction = dict(source_id='one', raw_generated_text=' <KID_A>', generated_text=' Paris')
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / 'predictions.jsonl').write_text(json.dumps(prediction) + '\n')
            with contextlib.redirect_stdout(io.StringIO()) as direct:
                kllm.print_examples('nq', out, rows, anonymous={'one': item})
            share.write_json(out / 'anonymous.json', [dict(item, source_id='other', context='wrong'), item])
            with contextlib.redirect_stdout(io.StringIO()) as saved:
                kllm.print_examples('nq', out, rows)
            self.assertEqual(direct.getvalue(), saved.getvalue())
            self.assertIn('Original Context: Paris is in France.', saved.getvalue())
            self.assertIn('Original Completion: The capital of France is', saved.getvalue())
            self.assertIn('Anonymized Context: <KID_A> is in <KID_B>.', saved.getvalue())
            self.assertIn('Anonymized Completion: The capital of <KID_B> is', saved.getvalue())
            self.assertIn('Raw Prediction:  <KID_A>', saved.getvalue())
            self.assertIn('Restored Prediction:  Paris', saved.getvalue())
            self.assertIn('Correct: True', saved.getvalue())

    def test_kllm_configured_workers(self):
        """Check method-specific commands, shared cache lookup, logs and restored examples."""
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = dict(checkpoint='model', out=root, datasets=['nq', 'squad'],
                          representations=root / 'maps', ner_model=None, show_examples=True)
            for dataset in config['datasets']:
                out = root / dataset
                share.write_json(root / 'maps' / dataset / 'kllm' / 'READY.json', {})
                write_example_fixture(out, 4)
                share.write_json(out / 'completed.json', dict(n=4, alias_hit_percent=100))
            with (patch.dict(kllm.CONFIG, config),
                  patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as run,
                  contextlib.redirect_stdout(io.StringIO()) as output):
                kllm.main([])
            summary, examples = output.getvalue().split('Prediction Examples')
            self.assertEqual(summary.count('Alias Hit=100.00%'), 2)
            for call, dataset in zip(run.call_args_list, config['datasets'], strict=True):
                command = call.args[0]
                self.assertEqual(Path(command[2]), Path(kllm.__file__))
                args = share.parse_generation_args(kllm.build_generation_parser(), command[3:])
                self.assertEqual(args.method, 'kllm')
                self.assertEqual(kllm.representation_folder(args.representations, dataset),
                                 root / 'maps' / dataset / 'kllm')
                self.assertEqual(examples.count(f'[{dataset}] Example '), 1)
                self.assertTrue((root / 'logs' / f'kllm_{dataset}.log').is_file())

    def test_removed_vanilla_flags(self):
        """Reject obsolete benchmark options before launching any dataset."""
        parser = vanilla.build_generation_parser()
        for flag in ('--smoke', '--skip-smoke', '--report-speed'):
            self.assertNotIn(flag, parser.format_help())
            with self.subTest(flag=flag), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                vanilla.main(ARGUMENTS + [flag])

    def test_vanilla_config_separates_logs_and_results(self):
        """Verify per-task workers and logs, then all scores before the full-context examples."""
        def simulate_worker(command, *, stdout, stderr):
            """Parse a worker command and write a small completion receipt without a GPU."""
            self.assertEqual(stderr, subprocess.STDOUT)
            args = share.parse_generation_args(vanilla.build_generation_parser(), command[3:])
            dataset, = args.dataset
            self.assertEqual(args.out, Path(folder) / dataset)
            self.assertEqual(args.checkpoint, Path('local model'))
            self.assertTrue(args.local_files_only)
            self.assertEqual(args.decoding.frequency_penalty, 0.2)
            print(f'worker {dataset}', file=stdout)
            write_example_fixture(args.out, 4)
            share.write_json(args.out / 'completed.json', dict(n=4, alias_hit_percent=25))
            return subprocess.CompletedProcess(command, 0)

        with tempfile.TemporaryDirectory() as folder:
            config = dict(checkpoint='local model', out=folder, datasets=['nq', 'squad'], frequency_penalty=0.2)
            with (patch.dict(vanilla.CONFIG, config),
                  patch.object(subprocess, 'run', side_effect=simulate_worker) as worker,
                  contextlib.redirect_stdout(io.StringIO()) as output):
                vanilla.main(['--show-examples'])
            self.assertEqual(worker.call_count, 2)
            summary, examples = output.getvalue().split('Prediction Examples')
            self.assertEqual(summary.count('Alias Hit=25.00%'), 2)
            self.assertNotIn('Example 1', summary)
            self.assertNotIn('tokens/s', summary)
            self.assertEqual(examples.count('Context: Evidence 0\n         Second line'), 2)
            self.assertNotIn('Evidence 1', examples)
            fields = ['Context:', 'Completion:', 'Gold:', 'Prediction:', 'Correct:']
            positions = [examples.index(field) for field in fields]
            self.assertEqual(positions, sorted(positions))
            self.assertLess(examples.index('[nq] Example 1'), examples.index('[squad] Example 1'))
            for name in config['datasets']:
                self.assertEqual(examples.count(f'[{name}] Example '), 1)
                log = Path(folder) / 'logs' / f'vanilla_{name}.log'
                self.assertEqual(log.read_text().splitlines()[-1], f'worker {name}')

    def test_vanilla_rejects_invalid_config_before_launch(self):
        """Reject missing paths and invalid dataset lists before spawning a worker."""
        config = dict(vanilla.CONFIG, checkpoint='model', out='out')
        with patch.object(subprocess, 'run') as worker:
            for invalid in (dict(checkpoint=''), dict(out=''), dict(datasets=[]),
                            dict(datasets=['nq', '../bad']), dict(datasets=['nq', 'nq'])):
                with (self.subTest(invalid=invalid), patch.dict(vanilla.CONFIG, dict(config, **invalid)),
                      contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                    vanilla.main([])
            worker.assert_not_called()

    def test_vanilla_batch_cli_overrides(self):
        """Check path-only and multi-name CLI inputs against the generated worker arguments."""
        with tempfile.TemporaryDirectory() as folder:
            paths = ['--checkpoint', 'model path', '--out', folder]
            config = dict(datasets=['nq', 'triviaqa'])
            for extra, datasets in [([], config['datasets']),
                                    (['--dataset', 'squad', 'hotpotqa'], ['squad', 'hotpotqa'])]:
                with (self.subTest(extra=extra), patch.dict(vanilla.CONFIG, config),
                      patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as run,
                      contextlib.redirect_stdout(io.StringIO()) as output):
                    for dataset in datasets:
                        write_example_fixture(Path(folder) / dataset, 1)
                        share.write_json(Path(folder) / dataset / 'completed.json',
                                         dict(n=1, alias_hit_percent=100))
                    vanilla.main(paths + extra + ['--batch-size', '16', '--frequency-penalty', '0.35'])
                    self.assertEqual(run.call_count, len(datasets))
                    self.assertNotIn('Prediction Examples', output.getvalue())
                    for call, dataset in zip(run.call_args_list, datasets, strict=True):
                        args = share.parse_generation_args(vanilla.build_generation_parser(),
                                                           call.args[0][3:])
                        self.assertEqual(args.dataset, [dataset])
                        self.assertEqual(args.checkpoint, Path('model path'))
                        self.assertEqual(args.out, Path(folder) / dataset)
                        self.assertEqual(args.batch_size, 16)
                        self.assertEqual(args.decoding.frequency_penalty, 0.35)
                        self.assertEqual(args.architecture, vanilla.CONFIG['architectures'])
                        self.assertEqual(call.args[0].count('--frequency-penalty'), 1)

    def test_ordered_architectures(self):
        """Check checkpoint selection, isolated results and opt-in examples across architectures."""
        from eval import generation as fcp
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = {}
            for name, model in [('gemma1b', 'Gemma-3-1B'), ('smollm135m', 'SmolLM2-135M'),
                                ('smollm17b', 'SmolLM2-1.7B'), ('smollm360m', 'SmolLM2-360M')]:
                paths[name] = root / f'FCP-{model}-20B-8k/checkpoints/20B'
                share.write_json(paths[name] / 'config.json', {})
                (paths[name] / 'model.safetensors').touch()
            datasets = ['factscore', 'nq']
            out = root / 'out'
            flags = ['--out', str(out), '--triple-cache', 'triples']
            calls = []

            def simulate(command, **kwargs):
                """Parse the child flags and save minimal scores for both metric types."""
                args = share.parse_generation_args(fcp.build_generation_parser(), command[3:])
                name, = args.architecture
                dataset, = args.dataset
                self.assertFalse(args.show_examples)
                self.assertEqual(args.checkpoint, paths[name])
                self.assertEqual(args.out, out / name / dataset)
                self.assertEqual(args.triple_cache, Path('triples'))
                self.assertEqual(args.max_new_tokens, 128 if dataset == 'factscore' else 32)
                calls.append((name, dataset))
                share.write_json(args.out / 'score.json', dict(n=1, factscore_percent=50))
                share.write_json(args.out / 'completed.json', dict(n=1, alias_hit_percent=25))
                return subprocess.CompletedProcess(command, 0)

            with (patch.dict(fcp.CONFIG, architectures=list(paths), datasets=datasets, factscore_runs=1,
                             checkpoint=paths['smollm360m']),
                  patch.object(subprocess, 'run', side_effect=simulate),
                  contextlib.redirect_stdout(io.StringIO()) as output):
                fcp.main(flags)
                self.assertEqual(calls, [(name, task) for name in paths for task in datasets])
                self.assertEqual(output.getvalue().count('FActScore=50.00%'), 4)
                self.assertEqual(output.getvalue().count('Alias Hit=25.00%'), 4)
                self.assertNotIn('Prediction Examples', output.getvalue())
                calls.clear()
                with (patch.dict(fcp.CONFIG, architectures=['gemma1b']),
                      patch.object(share, 'load_generation_data', return_value=([], {})),
                      patch.object(share, 'run_generation') as single):
                    fcp.main(flags + ['--checkpoint', str(root), '--dataset', 'factscore'])
                    args = single.call_args.args[0]
                    self.assertEqual(args.architecture, 'gemma1b')
                    self.assertEqual(args.checkpoint, paths['gemma1b'])
                    self.assertEqual(args.out, out)
                for name in ('smollm17b', 'gemma1b'):
                    write_example_fixture(out / name / 'nq', 4)
                fcp.main(flags + ['--checkpoint', str(root), '--architecture', 'smollm17b', 'gemma1b',
                                  '--dataset', 'nq', '--show-examples'])
                self.assertEqual(calls, [('smollm17b', 'nq'), ('gemma1b', 'nq')])
                self.assertEqual(output.getvalue().count('[nq] Example'), 2)
                self.assertLess(output.getvalue().rindex('Alias Hit='), output.getvalue().index('Example 1'))

    def test_shared_vanilla_factscore(self):
        """Run Vanilla through the shared CLI and show the first biography and its verdicts."""
        from eval import generation
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / 'Vanilla-SmolLM2-360M-20B-8k/checkpoints/20B'
            checkpoint.mkdir(parents=True)
            rows = [dict(source_id=str(i), topic=f'Person {i}', context=f'Evidence {i}', completion=f'Person {i} is')
                    for i in range(4)]
            with (root / 'predictions.jsonl').open('w') as stream:
                for row in rows:
                    print(json.dumps(dict(source_id=row['source_id'], generated_text=' a scientist.')), file=stream)
            facts = [dict(atom='Person 0 is a scientist.', is_supported=True),
                     dict(atom='Person 0 was born in Paris.', is_supported=False)]
            share.write_json(root / 'runtime_input.json', rows)
            share.write_json(root / 'score.json', dict(topics=[r['topic'] for r in rows],
                             decisions=[facts, None, None, None]))
            flags = ['--dataset', 'factscore', '--checkpoint', folder, '--out', folder,
                     '--show-examples']
            with (patch.dict(generation.CONFIG, triple_cache=None, architectures=['smollm360m'], factscore_runs=1),
                  patch.object(share, 'get_model_identity', return_value={}),
                  patch.object(share, 'load_generation_data', return_value=(rows, {'completion_version': 'factscore_biography_v1'})),
                  patch.object(share, 'run_generation') as run,
                  contextlib.redirect_stdout(io.StringIO()) as output):
                generation.main(['--method', 'vanilla'] + flags)
                args = run.call_args.args[0]
                self.assertEqual(args.checkpoint, checkpoint)
                self.assertIs(run.call_args.args[4], vanilla.generate)
                self.assertEqual(run.call_args.kwargs, {'settings': {}})
                self.assertEqual(args.max_new_tokens, 128)
                self.assertEqual(args.decoding.repetition_penalty, 1.0)
                self.assertEqual(output.getvalue().count('Biography:'), 1)
                self.assertIn('Biography:\nPerson 0 is a scientist.', output.getvalue())
                self.assertLess(output.getvalue().index('Biography:'), output.getvalue().index('Atomic facts'))
                self.assertLess(output.getvalue().index('Context:'), output.getvalue().index('Completion:'))
                self.assertLess(output.getvalue().index('Completion:'), output.getvalue().index('Biography:'))
                self.assertNotIn('Triples:', output.getvalue())
                self.assertIn('Atomic facts  |  2 total  |  1 supported  |  1 unsupported', output.getvalue())
                self.assertRegex(output.getvalue(), r'1[.] \[Supported\]\s+Person 0 is a scientist[.]')
                self.assertRegex(output.getvalue(), r'2[.] \[Unsupported\]\s+Person 0 was born in Paris[.]')
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    generation.main(['--method', 'vanilla', '--prepare-only'] + flags)

    def test_factscore_example_without_decisions(self):
        """Keep unscored biographies visible and reject results from another topic or run."""
        from eval import generation
        row = dict(source_id='0', topic='Alex', completion='Alex is', context='Evidence')
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prediction = dict(source_id='0', generated_text=' unknown.', triples='[Start]Alex[Mid-SR]lives_in[Mid-RO]Paris[End]')
            (root / 'predictions.jsonl').write_text(json.dumps(prediction) + '\n')
            for facts in (None, []):
                share.write_json(root / 'score.json', dict(topics=['Alex'], decisions=[facts]))
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    generation.print_examples('factscore', root, [row])
                fields = ['Context:', 'Triples:', 'Completion:', 'Biography:', 'Atomic facts:']
                positions = [output.getvalue().index(field) for field in fields]
                self.assertEqual(positions, sorted(positions))
                self.assertIn('Alex | lives_in | Paris', output.getvalue())
                self.assertIn('Atomic facts: none scored', output.getvalue())
            for score in (dict(topics=['Other']), dict(predictions_sha256='changed')):
                share.write_json(root / 'score.json', score)
                with self.assertRaises(ValueError), contextlib.redirect_stdout(io.StringIO()):
                    generation.print_examples('factscore', root, [row])

    def test_shared_vanilla_workers(self):
        """Vanilla selected in CONFIG sends no extraction flags to dataset workers."""
        from eval import generation
        with (tempfile.TemporaryDirectory() as folder,
              patch.dict(generation.CONFIG, method='vanilla', triple_cache='cache', datasets=['factscore', 'nq']),
              patch.object(share, 'get_model_identity', return_value={}),
              patch.object(subprocess, 'run', return_value=subprocess.CompletedProcess([], 0)) as worker,
              patch('eval.baseline_cli.print_results')):
            generation.main(['--checkpoint', 'model', '--out', folder])
            self.assertEqual(worker.call_count, 2)
            for call in worker.call_args_list:
                args = vanilla.build_generation_parser().parse_args(call.args[0][3:])
                self.assertEqual(args.method, 'vanilla')
                self.assertFalse(hasattr(args, 'triple_cache'))

    def test_factscore_checkpoint_only(self):
        """Infer each release, ignore stale OUT, and keep explicit output paths."""
        from eval import generation as fcp
        with (tempfile.TemporaryDirectory() as folder,
              patch.dict(fcp.CONFIG, out='stale-output', factscore_runs=1),
              patch.object(share, 'load_generation_data', return_value=([], {})) as load,
              patch.object(share, 'run_generation') as run,
              patch.object(fcp, 'print_examples') as examples,
              contextlib.redirect_stdout(io.StringIO())):
            root = Path(folder)
            for name, model in [('smollm135m', 'SmolLM2-135M'), ('smollm360m', 'SmolLM2-360M'),
                                ('smollm17b', 'SmolLM2-1.7B'), ('gemma1b', 'Gemma-3-1B')]:
                checkpoint = root / f'models/FCP-{model}-20B-8k/checkpoints/20B'
                share.write_json(checkpoint / 'config.json', {})
                (checkpoint / 'model.safetensors').touch()
                flags = ['--dataset', 'factscore', '--checkpoint', str(checkpoint), '--triple-cache', 'cache']
                fcp.main(flags)
                args = run.call_args.args[0]
                self.assertEqual(args.architecture, name)
                self.assertEqual(args.checkpoint, checkpoint)
                self.assertEqual(args.out.parent, root / 'results')
                self.assertTrue(args.out.name.startswith(f'factscore-fcp-{name}-'))
            examples.assert_not_called()
            fcp.main(flags + ['--out', str(root / 'custom')])
            self.assertEqual(run.call_args.args[0].out, root / 'custom')
            load.reset_mock()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                fcp.main(flags + ['--architecture', 'smollm360m'])
            load.assert_not_called()

    def test_invalid_architecture_selection(self):
        """Reject duplicates and missing checkpoints before launching the first worker."""
        with tempfile.TemporaryDirectory() as folder, patch.object(subprocess, 'run') as run:
            flags = ['--checkpoint', folder, '--out', folder, '--dataset', 'nq', '--architecture']
            for other in ['gemma1b', 'smollm135m']:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    vanilla.main(flags + ['gemma1b', other])
            run.assert_not_called()

    def test_frequency_penalty_reaches_vllm(self):
        """Pass CLI penalties through shared decoding to vLLM and reject nonfinite or invalid values."""
        parser = vanilla.build_generation_parser()
        self.assertEqual(share.parse_generation_args(parser, ARGUMENTS).decoding.frequency_penalty, 0)
        sampling = SimpleNamespace(SamplingParams=dict, RequestOutputKind=SimpleNamespace(FINAL_ONLY=1))
        with patch.dict(sys.modules, {'vllm.sampling_params': sampling}):
            for value in (-2.0, 0.2, 2.0):
                args = share.parse_generation_args(parser, ARGUMENTS + ['--frequency-penalty', str(value)])
                engine = share.GenerationPipeline(None, None, [0], decoding=args.decoding)
                params = engine._sampling_params(32)
                self.assertEqual(params['frequency_penalty'], value)
                self.assertEqual(params['repetition_penalty'], 1.0)
        for value in ('nan', 'inf', '-2.1', '3'):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                share.parse_generation_args(parser, ARGUMENTS + ['--frequency-penalty', value])

    def test_single_dataset_preview_without_saved_scores(self):
        """Use the task scorer for unscored CLI predictions and reject misaligned inputs."""
        row = dict(id='one', evidence='Paris is in France.', question='Which city?',
                   completion='The city is', answer='Paris', alias=['City of Paris'],
                   required_alias_groups=[['Paris', 'City of Paris']])
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            prediction = dict(source_id='one', generated_text=' Paris')
            (out / 'predictions.jsonl').write_text(json.dumps(prediction) + '\n')
            with (patch.object(share, 'load_generation_data', return_value=([row], {'completion_version': 'v1'})),
                  patch.object(share, 'run_generation'), contextlib.redirect_stdout(io.StringIO()) as output):
                flags = ['--dataset', 'nq', '--checkpoint', 'model', '--out', folder]
                vanilla.main(flags)
                self.assertNotIn('Example', output.getvalue())
                vanilla.main(flags + ['--show-examples'])
                self.assertIn('Context: Paris is in France.', output.getvalue())
                self.assertIn('City of Paris', output.getvalue())
                self.assertIn('Correct: True', output.getvalue())
            with self.assertRaisesRegex(ValueError, 'mismatched'):
                vanilla.print_examples('nq', out, [dict(source_id='other')])

    def test_vanilla_batch_plan_uses_environment_without_writing(self):
        """Verify an environment-only batch plan lists the selected tasks without starting workers."""
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / 'results'
            command = [sys.executable, vanilla.__file__, '--plan', '--dataset', 'nq', 'hotpotqa']
            result = subprocess.run(command, env=dict(os.environ, MODEL='unused', OUT=str(out)),
                                    capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)['datasets'], ['nq', 'hotpotqa'])
            self.assertFalse(out.exists())

    def test_script_and_module_help_work_outside_repo(self):
        """Inputs: direct scripts and modules. Outputs: method-bound help from any directory."""
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as folder:
            for method in ('vanilla', 'kllm', 'colmlm'):
                for command in ([sys.executable, str(root / 'baseline' / method / 'generation.py'), '--help'],
                                [sys.executable, '-m', f'baseline.{method}.generation', '--help']):
                    result = subprocess.run(command, cwd=folder, env=dict(os.environ, PYTHONPATH=str(root)),
                                            text=True, capture_output=True, check=True)
                    self.assertIn('--method {' + method + '}', result.stdout)


if __name__ == '__main__':
    unittest.main()
