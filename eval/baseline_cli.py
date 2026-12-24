"""CLI, dataset workers and result display shared by Vanilla, KLLM and FCP."""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from itertools import islice
from pathlib import Path

from eval import share
from eval.evaluation import score_dataset_prediction
from eval.factoid_qa_eval.prepare_dataset import TASKS, add_hub_arguments


MODEL_NAMES = {
    'smollm135m': 'SmolLM2-135M',
    'smollm360m': 'SmolLM2-360M',
    'smollm17b': 'SmolLM2-1.7B',
    'gemma1b': 'Gemma-3-1B',
}


def dataset_choices(method):
    """Return the datasets supported by the selected method."""
    return TASKS + ('factscore',) if method in ('fcp', 'vanilla') else TASKS


def print_examples(dataset, out, rows, *, anonymous=None):
    """Show three examples, including the actual KLLM inputs and answers before restoration."""
    with (out / 'predictions.jsonl').open(encoding='utf-8') as stream:
        pairs = zip(rows[:3], islice(stream, 3), strict=True)
        for index, (row, line) in enumerate(pairs, 1):
            prediction = json.loads(line)
            if prediction['source_id'] != row['source_id']:
                raise ValueError(f'{dataset} example {index} has a mismatched prediction ID')
            text = prediction['generated_text']
            print(f"\n[{dataset}] Example {index} ({row['source_id']})")
            if dataset == 'factscore':
                print("Context:", row['context'])
                if "triples" in prediction:
                    print("Triples:", prediction["triples"])
                print("Completion:", row["completion"])
                print("Biography:", row['completion'] + text)
                continue
            match = prediction.get('match') or score_dataset_prediction(dataset, text, row)
            gold = row['required_alias_groups'] if dataset == 'sealqa' else row['answers']
            if 'raw_generated_text' in prediction:
                if anonymous is None:
                    anonymous = {item['source_id']: item for item in share.read_json(out / 'anonymous.json')}
                item = anonymous[row['source_id']]
                print("Original Context:", row['context'])
                print("Original Completion:", row['completion'])
                print("Anonymized Context:", item['context'])
                print("Anonymized Completion:", item['query'])
                print("Gold:", gold)
                print("Raw Prediction:", prediction['raw_generated_text'])
                print("Restored Prediction:", text)
            else:
                print("Context:", row['context'])
                if 'triples' in prediction:
                    print("Triples:", prediction['triples'])
                    if prediction.get('fallback_to_raw'):
                        print("Used raw context:", "prompt overflow" if prediction.get('input_overflow_fallback') else "empty extraction")
                print("Completion:", row['completion'])
                print("Gold:", gold)
                print("Prediction:", text)
            print("Correct:", match['correct'])


def print_results(outputs, datasets, show_examples=False):
    """Report all scores before optionally reading any example files."""
    print('\nEvaluation Summary')
    for architecture, root in outputs.items():
        for dataset in datasets:
            out = root / dataset
            if dataset == 'factscore':
                result = share.read_json(out / 'score.json')
                value = result['factscore_percent']
                metric = 'FActScore=' + ('N/A' if value is None else f'{value:.2f}%')
            else:
                result = share.read_json(out / 'completed.json')
                metric = f"Alias Hit={result['alias_hit_percent']:.2f}%"
            print(f"{architecture:<12} {dataset:<20} N={result['n']:<7} {metric}")

    if show_examples:
        print('\nPrediction Examples')
        for architecture, root in outputs.items():
            print(f'\n[{architecture}]')
            for dataset in datasets:
                out = root / dataset
                print_examples(dataset, out, share.read_json(out / 'runtime_input.json'))


def build_parser(method, config, *, methods=None):
    """Build a method-specific parser using the supplied batch defaults."""
    methods = methods or (method,)
    description = f'Generate and score {" or ".join(methods)} answers'
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    if method not in methods:
        parser.error(f'Unknown method {method!r}. Choose from {methods}.')
    parser.add_argument('--dataset', nargs='+', choices=dataset_choices(method), help='Defaults to CONFIG datasets')
    parser.add_argument('--checkpoint', type=Path,
                        help='Local checkpoint or models root containing the 8k releases')
    parser.add_argument('--out', type=Path, help='Defaults to a new directory next to models/ under results/')
    parser.add_argument('--architecture', '--architectures', nargs='+', choices=MODEL_NAMES,
                        help='Run the selected architectures in order')
    parser.add_argument('--show-examples', action=argparse.BooleanOptionalAction,
                        default=config['show_examples'], help='Show three examples per dataset after scoring')
    parser.add_argument('--method', choices=methods, default=method)
    parser.add_argument('--engine', '--backend', dest='backend', choices=['vllm'], default='vllm')
    parser.add_argument('--plan', action='store_true')
    for name in ('window', 'batch_size', 'max_new_tokens', 'top_k', 'seed'):
        parser.add_argument('--' + name.replace('_', '-'), type=int, default=config[name])
    for name in ('temperature', 'top_p', 'repetition_penalty', 'frequency_penalty'):
        parser.add_argument('--' + name.replace('_', '-'), type=float, default=config[name])
    add_hub_arguments(parser)
    return parser


def run_datasets(args, datasets):
    """Run one subprocess per dataset so vLLM and scoring share a dataset-specific log."""
    root = args.out
    logs = root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ('dataset', 'out', 'decoding', 'show_examples')}
    flags = share.configured_argv(settings, []) + ['--no-show-examples']
    for dataset in datasets:
        path = logs / f'{args.method}_{dataset}.log'
        command = [sys.executable, '-u', str(share.generation_entrypoint(args.method)), *flags,
                   '--dataset', dataset, '--out', str(root / dataset)]
        print(f'Running {args.architecture} {dataset} — {path}', flush=True)
        with path.open('a', encoding='utf-8') as log:
            print(f'{args.method} {dataset} {command[3:]}', file=log, flush=True)
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise SystemExit(f'{dataset} failed (exit {process.returncode}). See {path}')


def resolve_runs(parser, args, config, datasets):
    """Infer local release paths and a fresh output directory before starting workers."""
    if not (args.checkpoint or config['checkpoint']):
        parser.error('Provide --checkpoint or set MODEL.')
    path = Path(args.checkpoint or config['checkpoint']).expanduser()
    prefix = {'fcp': 'FCP', 'vanilla': 'Vanilla', 'kllm': 'KLLM'}[args.method]
    folders = {a: f'{prefix}-{model}-20B-8k' for a, model in MODEL_NAMES.items()}
    names = args.architecture or config['architectures']
    if not names or len(set(names)) != len(names) or any(a not in MODEL_NAMES for a in names):
        parser.error('Select one or more distinct supported architectures.')

    root = path
    if path.parts[-2:] == ('checkpoints', '20B') and path.parent.parent.name.endswith('-20B-8k'):
        if path.parent.parent.name not in folders.values():
            parser.error(f'Expected a {prefix} checkpoint. Pass --checkpoint {path.parent.parent.parent} to select from the models root.')
        root = path.parent.parent.parent
        inferred = next(a for a, folder in folders.items() if folder == path.parent.parent.name)
        if args.checkpoint and args.architecture and len(names) == 1 and names[0] != inferred:
            parser.error(f'Checkpoint is {inferred}, but --architecture specifies {names[0]}.')
        if not args.architecture and (args.checkpoint or (args.dataset and len(names) == 1)):
            names = [inferred]

    # An explicit checkpoint starts a fresh run even if OUT is left over from a previous shell command.
    out = args.out or (config['out'] if not args.checkpoint else None)
    if root == path and len(names) == 1 and not any((root / folder).is_dir() for folder in folders.values()):
        if not out:
            parser.error('For a custom checkpoint, provide --out and use --architecture to enable scoring.')
        name = names[0] if args.architecture or not args.dataset or len(datasets) > 1 else None
        return {name: path}, Path(out).expanduser()

    checkpoints = {a: root / folders[a] / 'checkpoints' / '20B' for a in names}
    for name, checkpoint in checkpoints.items():
        try:
            share.get_model_identity(checkpoint)
        except ValueError as error:
            parser.error(f'{name}: {checkpoint}: {error}')
    if not out:
        task = datasets[0] if len(datasets) == 1 else 'batch'
        label = names[0] if len(names) == 1 else 'multi'
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
        out = root.absolute().parent / 'results' / f'{task}-{args.method}-{label}-{stamp}'
    return checkpoints, Path(out).expanduser()


def dispatch_batch(parser, args, config):
    """Schedule architectures sequentially and keep single-run output paths unchanged."""
    datasets = args.dataset or config['datasets']
    if not datasets or any(name not in dataset_choices(args.method) for name in datasets) or len(set(datasets)) != len(datasets):
        parser.error('Select one or more distinct supported datasets.')
    checkpoints, args.out = resolve_runs(parser, args, config, datasets)
    if args.plan:
        print(json.dumps(dict(required_gpus=1, method=args.method, datasets=datasets,
                              checkpoints=checkpoints, out=args.out), default=str))
        return True
    print(f'Output: {args.out}', flush=True)
    if not args.dataset or len(datasets) > 1 or len(checkpoints) > 1:
        args.local_files_only = args.local_files_only or config['local_files_only']
        outputs = {}
        for name, checkpoint in checkpoints.items():
            worker = argparse.Namespace(**vars(args))
            worker.architecture, worker.checkpoint = name, checkpoint
            worker.out = args.out / name if len(checkpoints) > 1 else args.out
            outputs[name] = worker.out
            run_datasets(worker, datasets)
        print_results(outputs, datasets, args.show_examples)
        return True

    args.architecture, args.checkpoint = next(iter(checkpoints.items()))
    args.dataset = datasets[0]
    args.smoke, args.skip_smoke = False, True
    return False
