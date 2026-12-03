from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.factoid_qa_eval.share import EVALUATION_ROOT
from eval.factoid_qa_eval.share import TASKS
from eval.factoid_qa_eval.share import add_hub_arguments
from eval.factoid_qa_eval.share import build_runtime_records
from eval.factoid_qa_eval.share import download_benchmark_bundle
from eval.factoid_qa_eval.share import hash_file
from eval.factoid_qa_eval.share import read_json
from eval.factoid_qa_eval.share import score_answer_aliases
from eval.factoid_qa_eval.share import score_answer_groups
from eval.factoid_qa_eval.share import write_json
import argparse
import json

def evaluate_predictions(predictions, rows, task):
    """Evaluate predictions.

Inputs: predictions, rows, task
Outputs: Return the computed result; invalid inputs raise an exception."""
    if [p['source_id'] for p in predictions] != [r['source_id'] for r in rows]:
        raise ValueError('Predictions are missing, reordered or duplicated')
    count = 0
    for p, r in zip(predictions, rows):
        text = p['contextual']['answer'] if 'contextual' in p else p['generated_text']
        match = score_answer_groups(text, r) if task == 'sealqa' else score_answer_aliases(text, r)
        if 'match' in p and p['match'] != match:
            raise ValueError('Stored prediction score mismatch')
        count += match['correct']
    return dict(n=len(rows), correct=count, alias_hit_percent=100 * count / len(rows), metric='number-aware normalized alias containment; all required groups; not exact match')

def evaluate_benchmark_predictions(argv=None):
    """Evaluate benchmark predictions.

Inputs: argv
Outputs: Return the computed result; invalid inputs raise an exception."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path)
    p.add_argument('--dataset', choices=TASKS)
    p.add_argument('--data-receipt', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--allow-smoke', action='store_true')
    add_hub_arguments(p, optional=True)
    a = p.parse_args(argv)
    receipt = read_json(a.data_receipt or a.predictions.parent / 'data_receipt.json')
    task = a.dataset or receipt['dataset']
    if task != receipt['dataset']:
        p.error('Dataset differs from generation receipt')
    for key in ('repo_id', 'repo_type', 'revision', 'prefix'):
        if getattr(a, key) is not None and getattr(a, key) != receipt[key]:
            p.error(key + ' differs from the pinned generation data')
    rows, actual = download_benchmark_bundle(task, **{k: receipt[k] for k in ('repo_id', 'repo_type', 'revision', 'prefix')}, cache_dir=a.cache_dir, local_files_only=a.local_files_only)
    for key, value in actual.items():
        if receipt[key] != value:
            raise ValueError('Data receipt mismatch: ' + key)
    if receipt.get('smoke'):
        if not a.allow_smoke:
            p.error('Smoke predictions require --allow-smoke')
        selected = set(receipt['selected_ids'])
        rows = [r for r in rows if r['id'] in selected]
        if [r['id'] for r in rows] != receipt['selected_ids']:
            raise ValueError('Invalid smoke IDs/order')
    pp = [json.loads(s) for s in a.predictions.open() if s.strip()]
    result = evaluate_predictions(pp, build_runtime_records(rows, actual['completion_version']), task)
    result.update(dataset=task, data=actual, predictions_sha256=hash_file(a.predictions), smoke=receipt.get('smoke', False))
    if a.output:
        write_json(a.output, result)
    print(json.dumps(result, indent=2))
    return result
if __name__ == '__main__':
    evaluate_benchmark_predictions()
