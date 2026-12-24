"""Run shared preparation, generation and scoring for Groundedness and Faithfulness evaluations."""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.share import EVALUATION_ROOT, get_evaluation_code_identity, hash_file, read_json, write_json
from eval.factoid_qa_eval.prepare_dataset import add_hub_arguments, load_benchmark_arguments, TASKS
from eval.run_inference import add_fcp_arguments, fcp_pipeline_options

ARCHITECTURES = ('smollm360m', 'smollm135m', 'smollm17b', 'gemma1b')
METHODS = ('vanilla', 'kllm', 'colmlm', 'fcp')
GROUNDEDNESS = tuple(read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['groundedness'])
FAITHFULNESS = tuple(read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['faithfulness'])


def benchmark_cells(datasets=GROUNDEDNESS, architectures=ARCHITECTURES, methods=METHODS):
    """Enumerate the comparison. Inputs: dataset/architecture/method names. Outputs: cell dictionaries."""
    return [dict(dataset=d, architecture=a, method=m) for d in datasets for m in methods for a in architectures]


def hub_arguments(args):
    """Forward the pinned data source. Inputs: parsed arguments. Outputs: CLI arguments."""
    result = []
    for key in ('repo_id', 'repo_type', 'revision', 'prefix', 'cache_dir'):
        value = getattr(args, key)
        if value is not None:
            result += ['--' + key.replace('_', '-'), str(value)]
    if args.local_files_only:
        result += ['--local-files-only']
    return result


def run_recorded_stage(command, output):
    """Execute an existing entry point. Inputs: argv and stage folder. Outputs: command/status receipts."""
    write_json(output / 'COMMAND.json', command)
    write_json(output / 'STATUS.json', dict(stage='running', job=os.environ.get('SLURM_JOB_ID')))
    try:
        subprocess.run(command, check=True)
    except BaseException as error:
        write_json(output / 'STATUS.json', dict(stage='failed', error=str(error)))
        raise
    write_json(output / 'STATUS.json', dict(stage='completed'))


def prepare_shared_representations(args, config, dataset, method):
    """Prepare once for all architectures. Inputs: data source/assets/method. Outputs: checked cache folder."""
    folder = args.out / 'representations' / dataset / method
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        command = [sys.executable, '-B', str(EVALUATION_ROOT / 'factoid_qa_eval/prepare_dataset.py'),
                   'representations', '--dataset', dataset, '--method', method, '--out', str(folder)] + hub_arguments(args)
        if method == 'fcp':
            extractor = Path(config['extractor'])
            command += ['--extractor', str(extractor), '--chunk-tokenizer', str(extractor / 'tokenizer.json')]
        else:
            command += ['--ner-model', config['ner_model']]
        # This entry point runs actual 32-row extraction/NER smoke before full preparation.
        run_recorded_stage(command, folder)
        ready = read_json(folder / 'READY.json')
        if not ready['passed'] or ready.get('smoke') or hash_file(folder / 'rows.json') != ready['sha256']:
            raise ValueError('Incomplete shared representations')
    return folder


def run_benchmark_dataset(args, config, dataset):
    """Evaluate one dataset. Inputs: CLI options/assets/dataset. Outputs: smoke-gated cell scores."""
    public, receipt = load_benchmark_arguments(args, dataset)
    args.revision = receipt['revision']
    identity = dict(code=get_evaluation_code_identity(), config=config, data=receipt,
                    max_answer_tokens=32,
                    reuse_triples=getattr(args, 'reuse_triples', True))
    if getattr(args, 'skip_smoke', False):
        identity['smoke_policy'] = 'skipped_by_request'
    identity['pipeline_options'] = fcp_pipeline_options(args)
    if getattr(args, 'colmlm_retrieval_only', False):
        identity['colmlm_retrieval_only'] = True
    identity['fcp_engine'] = args.engine
    identity['triple_cache'] = str(args.triple_cache) if args.triple_cache else None
    folder = args.out / dataset
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'dataset.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_file = folder / 'IDENTITY.json'
        if identity_file.exists() and read_json(identity_file) != identity:
            raise ValueError('Dataset run configuration changed; choose a new output directory')
        write_json(identity_file, identity)
        for method in args.methods:
            reuse = getattr(args, 'reuse_triples', True)
            representations = prepare_shared_representations(args, config, dataset, method) if method == 'kllm' and not args.plan else None
            if method == 'fcp' and reuse:
                existing = args.out / 'representations' / dataset / method
                if (existing / 'READY.json').is_file():
                    representations = existing
            for architecture in args.architectures:
                checkpoint = Path(config['models'][architecture][method]).resolve()
                for name, expected in config.get('model_hashes', {}).get(architecture, {}).get(method, {}).items():
                    if hash_file(checkpoint / name) != expected:
                        raise ValueError('Checkpoint changed: ' + str(checkpoint / name))
                output = folder / architecture / method
                command = [sys.executable, '-B', str(EVALUATION_ROOT / 'generation.py'), '--dataset', dataset,
                           '--method', method, '--architecture', architecture, '--checkpoint', str(checkpoint),
                           '--out', str(output)] + hub_arguments(args)
                if representations:
                    command += ['--representations', str(representations)]
                if method == 'fcp':
                    cache = (args.triple_cache or args.out / 'triple_cache') / dataset
                    command += ['--online', '--triple-cache', str(cache), '--engine', args.engine]
                    if config.get('extractor'):
                        command += ['--extractor', str(config['extractor'])]
                    if not reuse:
                        command += ['--no-reuse-triples']
                    for name, value in fcp_pipeline_options(args).items():
                        command += ['--' + name.replace('_', '-'), str(value)]
                if method == 'colmlm':
                    command += ['--vendor-src', config['vendor_src'], '--annotator-model', config['annotator_model']]
                    if getattr(args, 'colmlm_retrieval_only', False):
                        command += ['--retrieval-only']
                if getattr(args, 'skip_smoke', False):
                    command += ['--skip-smoke']
                if args.plan:
                    subprocess.run(command + ['--plan'], check=True)
                    continue
                run_recorded_stage(command, output)
                score = read_json(output / 'score.json')
                skipped = getattr(args, 'skip_smoke', False)
                gate_path = output / ('SMOKE_SKIPPED.json' if skipped else 'smoke/SMOKE_PASSED.json')
                gate = read_json(gate_path)
                valid_gate = gate.get('skipped') is True if skipped else gate.get('passed') is True
                if not valid_gate or gate['identity'] != read_json(output / 'run_identity.json'):
                    raise ValueError('Missing matching smoke policy receipt')
                if score['smoke'] or score['n'] != len(public) or score['data'] != receipt:
                    raise ValueError('Scored a different benchmark population')
                if score['predictions_sha256'] != hash_file(output / 'predictions.jsonl'):
                    raise ValueError('Prediction checksum mismatch')
                write_json(output / 'CELL_COMPLETE.json', dict(passed=True, dataset=dataset, architecture=architecture,
                           method=method, score=score, identity=identity, smoke_passed=not skipped, smoke_skipped=skipped))


def collect_benchmark_scores(args):
    """Aggregate complete comparisons only. Inputs: output and selected matrix. Outputs: summary with complete-group means."""
    cells, missing = [], []
    current_code = get_evaluation_code_identity()
    for cell in benchmark_cells(args.datasets, args.architectures, args.methods):
        output = args.out / cell['dataset'] / cell['architecture'] / cell['method']
        path = output / 'CELL_COMPLETE.json'
        if not path.exists():
            missing.append(cell)
            continue
        item = read_json(path)
        if not item['passed'] or any(item[key] != value for key, value in cell.items()):
            raise ValueError('Cell receipt mismatch')
        if item['identity']['code'] != current_code or item['identity']['config'] != read_json(args.config):
            raise ValueError('Mixed code or checkpoint configuration')
        if item['score']['predictions_sha256'] != hash_file(output / 'predictions.jsonl'):
            raise ValueError('Predictions changed after scoring')
        cells.append(item)
    means = {'groundedness': {}, 'faithfulness': {}}
    if not missing:
        sources = {(x['score']['data']['repo_id'], x['score']['data']['revision'], x['score']['data']['prefix']) for x in cells}
        if len(sources) != 1:
            raise ValueError('Mixed benchmark releases')
        for group, datasets in (('groundedness', GROUNDEDNESS), ('faithfulness', FAITHFULNESS)):
            if not set(datasets).issubset(args.datasets):
                continue
            for architecture in args.architectures:
                means[group][architecture] = {
                    method: sum(x['score']['alias_hit_percent'] for x in cells
                                if x['dataset'] in datasets and x['architecture'] == architecture
                                and x['method'] == method) / len(datasets)
                    for method in args.methods}
    summary = dict(complete=not missing, completed=len(cells), expected=len(cells)+len(missing),
                   groundedness_macro_percent=means['groundedness'],
                   faithfulness_macro_percent=means['faithfulness'], cells=cells, missing=missing)
    write_json(args.out / 'summary.json', summary)
    return summary


def main(argv=None):
    """Run or collect the matrix. Inputs: CLI arguments and portable asset JSON. Outputs: reusable benchmark artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True, help='JSON: models[architecture][method], extractor, ner_model, vendor_src, annotator_model')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=TASKS, default=list(GROUNDEDNESS))
    parser.add_argument('--architectures', nargs='+', choices=ARCHITECTURES, default=list(ARCHITECTURES))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    parser.add_argument('--colmlm-retrieval-only', action='store_true',
                        help='Run Co-LMLM with evidence used only for index construction')
    parser.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True,
                        help='Default: share cached FCP triples; disable only for fresh-extraction runs')
    parser.add_argument('--collect', action='store_true')
    parser.add_argument('--skip-smoke', action='store_true', help='Explicitly skip repeated FCP GPU smoke and preflight; record the skip without claiming a pass')
    parser.add_argument('--speed', action='store_true', help='Serial batch-one end-to-end full-NQ timing; requires no-reuse-triples')
    parser.add_argument('--engine', choices=['vllm', 'hf'], default='vllm', help='FCP answer engine')
    add_fcp_arguments(parser)
    add_hub_arguments(parser)
    args = parser.parse_args(argv)
    for names in (args.datasets, args.architectures, args.methods):
        if len(names) != len(set(names)):
            parser.error('Duplicate matrix entries')
    if args.skip_smoke and (args.methods != ['fcp'] or args.speed):
        parser.error('--skip-smoke currently applies to FCP evaluation only')
    if args.speed:
        from eval.speed_benchmark import run_speed
        run_speed(args)
        return
    if args.collect:
        summary = collect_benchmark_scores(args)
        print(f"Completed {summary['completed']}/{summary['expected']}", flush=True)
        if not summary['complete']:
            raise SystemExit(1)
    else:
        config = read_json(args.config)
        for dataset in args.datasets:
            run_benchmark_dataset(args, config, dataset)


if __name__ == '__main__':
    main()
