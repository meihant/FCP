"""Config-driven closed-book factual recall and independent Inside-Out-style probes."""
import argparse
import gc
import sys
from functools import partial
from pathlib import Path
from statistics import mean

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from prepare_dataset import build_probe_population, normalize_answer, normalize_source
from probing import (CandidateEncoder, cached_result, evaluate_probe_fact, evaluate_recall_fact,
                     extract_training_features, file_hash, fit_probe_grid, knowledge_score,
                     object_hash, read_json, save_json, scan_training, smoke_pipeline, validate_probe_grid)


def validate_config(path):
    """Read the frozen configuration and verify all source/data file identities."""
    config = read_json(path)
    assert config['evaluation_threshold'] == 400 and config['templates'] == 3
    threshold = config['training_frequency_threshold']
    assert threshold is None or (type(threshold) is int and threshold >= 0), 'Invalid training frequency threshold'
    assert config['training_selection'] == 'candidate_avg_nll_top1_correct'
    assert config['negative_selection'] == 'lowest_nll_incorrect_candidate'
    assert config['models'] and all(s['method'] in ('vanilla', 'fcp') for s in config['models'].values())
    for filename, expected in config['files'].items():
        assert file_hash(filename) == expected, ('Changed source/data file', filename)
    for spec in config['models'].values():
        assert spec['hub_prefix'].endswith('-8k/checkpoints/20B')
        assert spec['hub_revision'] == config['hub_revision']
    return config


def prepare_inputs(config, config_path):
    """Prepare the configured training population and fixed >400 evaluation sets."""
    out = Path(config['out'])
    receipt_path = out / 'INPUTS_READY.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
        assert receipt['config_sha256'] == file_hash(config_path)
        assert receipt['data_sha256'] == file_hash(out / 'data.json')
        return
    data = build_probe_population(config)
    counts = {dataset: dict(n_test=sum(r['dataset'] == dataset for r in data['test']), n_recall=len(rows))
              for dataset, rows in data['recall'].items()}
    assert counts == config['expected_evaluation_counts'], (counts, config['expected_evaluation_counts'])
    save_json(out / 'data.json', data)
    save_json(receipt_path, dict(passed=True, config_sha256=file_hash(config_path), data_sha256=file_hash(out / 'data.json'),
                                counts=counts, audit=data['audit'], gpu_smoke='pending'))
    print('INPUTS_READY', data['audit'], counts, flush=True)


def load_inputs(config, config_path):
    """Require a successful input receipt and return the exact prepared population."""
    out = Path(config['out'])
    receipt = read_json(out / 'INPUTS_READY.json')
    assert receipt['passed'] and receipt['config_sha256'] == file_hash(config_path)
    assert receipt['data_sha256'] == file_hash(out / 'data.json')
    return read_json(out / 'data.json')


def model_signature(config, config_path, name):
    """Return the complete model/config/prepared-data identity for each checkpointed stage."""
    return dict(config_sha256=file_hash(config_path), model=name,
                model_sha256=object_hash(config['models'][name]), data_sha256=file_hash(Path(config['out']) / 'data.json'))


def verify_model_files(spec):
    """Verify the local model and tokenizer against pinned, Hub-validated SHA256 values."""
    for name, digest in spec['files'].items():
        assert file_hash(Path(spec['path']) / name) == digest, name


def evaluate_model(config, config_path, name, data):
    """Run smoke, train-only selection, probe fit/validation and >400 scoring for one frozen LM."""
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    torch.set_num_threads(4)
    torch.manual_seed(config['seed'])
    out = Path(config['out'])
    dest = out / name
    dest.mkdir(parents=True, exist_ok=True)
    signature = model_signature(config, config_path, name)
    verify_model_files(config['models'][name])
    if (dest / 'COMPLETE.json').exists():
        report_model(config, config_path, name, data)
        print('REUSE_COMPLETE', name, flush=True)
        return
    encoder = CandidateEncoder(config['models'][name], config.get('candidate_batch_size', 128))
    smoke_dest = dest / 'smoke'
    smoke_dest.mkdir(exist_ok=True)
    save_json(dest / 'status.json', dict(stage='gpu_smoke', signature=signature))
    smoke = smoke_pipeline(encoder, data, smoke_dest, signature)
    save_json(smoke_dest / 'PASSED.json', smoke)
    assert smoke['passed'] and read_json(smoke_dest / 'PASSED.json')['signature'] == signature
    print('GPU_SMOKE_PASSED', name, flush=True)
    save_json(dest / 'status.json', dict(stage='training_selection', signature=signature))
    pairs = scan_training(encoder, data['train'], data['pools'], dest, signature)
    assert len(pairs) >= 2, 'Insufficient selected facts for a binary probe'
    # Every eligible training fact is used; there is no cross-model downsampling.
    chunks, labels = extract_training_features(encoder, data['train'], pairs, dest, signature)
    grid_receipt = dest / 'grid.json'
    if grid_receipt.exists():
        saved = read_json(grid_receipt)
        assert saved['signature'] == signature and saved['pairs_sha256'] == file_hash(dest / 'training_pairs.json')
        assert saved['grid_sha256'] == file_hash(dest / 'grid.npz')
        grid = saved['grid']
        loaded = np.load(dest / 'grid.npz')
        weights, biases = loaded['weights'], loaded['biases']
    else:
        save_json(dest / 'status.json', dict(stage='probe_fitting', signature=signature))
        weights, biases, grid = fit_probe_grid(chunks, labels, config['C_grid'], dest / 'grid.npz')
        save_json(grid_receipt, dict(signature=signature, grid=grid, grid_sha256=file_hash(dest / 'grid.npz'), pairs_sha256=file_hash(dest / 'training_pairs.json')))
    del chunks
    gc.collect()
    save_json(dest / 'status.json', dict(stage='validation', signature=signature))
    selected, validation = validate_probe_grid(encoder, data['validation'], data['pools'], weights, biases, config['C_grid'], dest, signature)
    layer, weight, bias = grid[selected]['layer'], weights[selected], biases[selected]
    np.savez(dest / 'selected_probe.npz', layer=layer, weight=weight, bias=bias)
    save_json(dest / 'selection.json', dict(signature=signature, selected=dict(grid[selected], validation_K=validation[selected]),
              selected_index=selected, all_validation_K=validation, n_training_pairs=len(pairs)))
    test_predictions = []
    probe_signature = dict(signature, probe_sha256=file_hash(dest / 'selected_probe.npz'))
    save_json(dest / 'status.json', dict(stage='test', signature=signature))
    for i, row in enumerate(data['test']):
        candidates = data['pools'][row['dataset']][row['relation']]
        bound = dict(probe_signature, stage='test', fact_sha256=object_hash(row))
        pred = cached_result(dest / 'test' / (row['fact_id'] + '.json'), bound,
                             partial(evaluate_probe_fact, encoder, row, candidates, layer, weight, bias))
        test_predictions.append(pred)
        if i % 100 == 0:
            print('TEST_K', name, i, len(data['test']), flush=True)
    save_json(dest / 'test_predictions.json', test_predictions)
    for dataset, rows in data['recall'].items():
        predictions = []
        for i, row in enumerate(rows):
            bound = dict(signature, stage='recall', row_sha256=object_hash(row))
            key = object_hash(row['id'])
            predictions.append(cached_result(dest / 'recall' / dataset / (key + '.json'), bound,
                                             partial(evaluate_recall_fact, encoder, row)))
            if i % 200 == 0:
                print('RECALL_TOP1', name, dataset, i, len(rows), flush=True)
        save_json(dest / ('recall_' + dataset + '.json'), predictions)
    names = ['test_predictions.json', 'selected_probe.npz', 'selection.json', 'training_pairs.json', 'smoke/PASSED.json']
    names += ['recall_' + dataset + '.json' for dataset in data['recall']]
    save_json(dest / 'COMPLETE.json', dict(passed=True, signature=signature, hashes={n: file_hash(dest / n) for n in names}))
    report_model(config, config_path, name, data)
    save_json(dest / 'status.json', dict(stage='complete', signature=signature))
    del encoder
    gc.collect()
    torch.cuda.empty_cache()


def report_model(config, config_path, name, data):
    """Independently rescore all saved candidate outputs, checking exact population and smoke."""
    import math
    dest = Path(config['out']) / name
    signature = model_signature(config, config_path, name)
    complete = read_json(dest / 'COMPLETE.json')
    assert complete['passed'] and complete['signature'] == signature
    for filename, digest in complete['hashes'].items():
        assert file_hash(dest / filename) == digest, filename
    smoke = read_json(dest / 'smoke/PASSED.json')
    assert smoke['passed'] and smoke['signature'] == signature
    assert file_hash(dest / 'smoke/outputs.json') == smoke['output_sha256']
    predictions = read_json(dest / 'test_predictions.json')
    assert [r['fact_id'] for r in predictions] == [r['fact_id'] for r in data['test']]
    for row, pred in zip(data['test'], predictions):
        assert row['cooccurrence_document_count'] > config['evaluation_threshold']
        labels = [normalize_answer(c) == row['object_key'] for c in data['pools'][row['dataset']][row['relation']]]
        assert len(pred['attempts']) == 3 and pred['dataset'] == row['dataset']
        for i, attempt in enumerate(pred['attempts']):
            assert attempt['template_index'] == i and attempt['query'] == row['phrases'][i]['query']
            assert all(math.isfinite(s) for s in attempt['scores'])
            assert knowledge_score(attempt['scores'], labels) == attempt['K']
        assert mean(a['K'] for a in pred['attempts']) == pred['mean_prompt_K']
    summary = {}
    for dataset, rows in data['recall'].items():
        recall = read_json(dest / ('recall_' + dataset + '.json'))
        assert [r['id'] for r in recall] == [r['id'] for r in rows]
        for row, pred in zip(rows, recall):
            assert row['cooccurrence_document_count'] > config['evaluation_threshold']
            assert len(pred['attempts']) == 3
            labels = [normalize_source(c) == normalize_source(row['gold']['text']) for c in row['candidates']]
            for i, attempt in enumerate(pred['attempts']):
                assert attempt['template_index'] == i and attempt['query'] == row['phrases'][i]['query']
                nll = attempt['candidate_avg_nll']
                assert len(nll) == len(labels) and all(math.isfinite(s) for s in nll)
                winner = min(range(len(nll)), key=nll.__getitem__)
                assert winner == attempt['rank1_index'] and labels[winner] == attempt['correct']
            assert mean(a['correct'] for a in pred['attempts']) == pred['mean_prompt_top1']
        subset = [r for r in predictions if r['dataset'] == dataset]
        summary[dataset] = dict(n_probe=len(subset), n_recall=len(recall), mean_prompt_K=mean(r['mean_prompt_K'] for r in subset),
                                mean_prompt_verbalized_top1=mean(r['mean_prompt_top1'] for r in recall))
    result = dict(datasets=summary, selection=read_json(dest / 'selection.json'), model=config['models'][name]['hub_prefix'])
    save_json(dest / 'summary.json', result)
    return result


def report_all(config, config_path, data):
    """Write the complete matrix only after all configured models pass independent rescoring."""
    results = {name: report_model(config, config_path, name, data) for name in config['models']}
    out = Path(config['out'])
    save_json(out / 'summary.json', dict(passed=True, models=results, config_sha256=file_hash(config_path),
              training_frequency_threshold=config['training_frequency_threshold'], evaluation_threshold=400, templates=3,
              training_selection=config['training_selection'], negative_selection=config['negative_selection'],
              candidate_pools='unchanged historical full pools', upstream=config['upstream'],
              implementation='Independent candidate-ranking adaptation; upstream has not released code'))
    save_json(out / 'COMPLETE.json', dict(passed=True, models=len(results), summary_sha256=file_hash(out / 'summary.json')))
    print('ALL_COMPLETE', len(results), flush=True)


def main():
    """Dispatch the portable prepare/evaluate/report entrypoint using one immutable config."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--stage', required=True, choices=['prepare', 'evaluate', 'report'])
    parser.add_argument('--model', help='Optional single configured model key for evaluation')
    args = parser.parse_args()
    config = validate_config(args.config)
    if args.stage == 'prepare':
        prepare_inputs(config, args.config)
        return
    data = load_inputs(config, args.config)
    if args.stage == 'evaluate':
        names = [args.model] if args.model else list(config['models'])
        for name in names:
            assert name in config['models']
            evaluate_model(config, args.config, name, data)
        if args.model:
            return
    report_all(config, args.config, data)


if __name__ == '__main__':
    main()
