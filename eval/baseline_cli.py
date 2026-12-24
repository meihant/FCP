"""CLI, dataset workers and result display shared by Vanilla, KLLM and FCP."""
import argparse
import json
import subprocess
import sys
from itertools import islice
from pathlib import Path

from eval import share
from eval.evaluation import score_dataset_prediction
from eval.factoid_qa_eval.prepare_dataset import TASKS, add_hub_arguments


def dataset_choices(method):
    """Expose biography evaluation only on the offline FCP entrypoint."""
    return TASKS + ('factscore',) if method == 'fcp' else TASKS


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
                print("Triples:", prediction['triples'])
                print("Completion:", row['completion'])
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


def print_results(root, datasets):
    """Print all saved scores followed by three examples per dataset."""
    root = Path(root)
    print('\nEvaluation Summary')
    for dataset in datasets:
        if dataset == 'factscore':
            result = share.read_json(root / dataset / 'score.json')
            value = result['factscore_percent']
            print(f"{dataset:<20} N={result['n']:<7} FActScore=" + ('N/A' if value is None else f'{value:.2f}%'))
            continue
        result = share.read_json(root / dataset / 'completed.json')
        print(f"{dataset:<20} N={result['n']:<7} Alias Hit={result['alias_hit_percent']:.2f}%")

    print('\nPrediction Examples')
    for dataset in datasets:
        out = root / dataset
        print_examples(dataset, out, share.read_json(out / 'runtime_input.json'))


def build_parser(method, config):
    """Build a method-specific parser using the supplied batch defaults."""
    parser = argparse.ArgumentParser(description=f'Generate and score {method} answers', allow_abbrev=False)
    parser.add_argument('--dataset', nargs='+', choices=dataset_choices(method), help='Defaults to CONFIG datasets')
    parser.add_argument('--checkpoint', type=Path, default=config['checkpoint'] or None)
    parser.add_argument('--out', type=Path, default=config['out'] or None)
    parser.add_argument('--architecture', choices=['smollm135m', 'smollm360m', 'smollm17b', 'gemma1b'])
    parser.add_argument('--method', choices=[method], default=method)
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
    settings = {k: v for k, v in vars(args).items() if k not in ('dataset', 'out', 'decoding')}
    flags = share.configured_argv(settings, [])
    for dataset in datasets:
        path = logs / f'{args.method}_{dataset}.log'
        command = [sys.executable, '-u', str(share.generation_entrypoint(args.method)), *flags,
                   '--dataset', dataset, '--out', str(root / dataset)]
        print(f'Running {dataset} — {path}', flush=True)
        with path.open('a', encoding='utf-8') as log:
            print(f'{args.method} {dataset} {command[3:]}', file=log, flush=True)
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            raise SystemExit(f'{dataset} failed (exit {process.returncode}). See {path}')
    print_results(root, datasets)


def dispatch_batch(parser, args, config):
    """Handle plans and batches, returning False for a single dataset worker."""
    if not args.checkpoint or not args.out:
        parser.error('Provide --checkpoint and --out or set MODEL and OUT.')
    args.checkpoint = args.checkpoint.expanduser()
    args.out = args.out.expanduser()
    datasets = args.dataset or config['datasets']
    if not datasets or any(name not in dataset_choices(args.method) for name in datasets) or len(set(datasets)) != len(datasets):
        parser.error('Select one or more distinct supported datasets.')
    if args.plan:
        print(json.dumps(dict(required_gpus=1, method=args.method, datasets=datasets)))
        return True
    if not args.dataset or len(datasets) > 1:
        args.architecture = args.architecture or config['architecture']
        args.local_files_only = args.local_files_only or config['local_files_only']
        run_datasets(args, datasets)
        return True

    args.dataset = datasets[0]
    args.smoke, args.skip_smoke = False, True
    return False
