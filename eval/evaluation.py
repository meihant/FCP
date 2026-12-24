from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import re
import argparse
import json

import unicodedata
PATTERN = re.compile('(?<!\\w)[+-]?(?:\\d+(?:\\.\\d+)?|\\.\\d+)(?:\\s*[%‰])?(?!\\w)|[^\\W_]+')

def tokenize_answer(text):
    """Tokenize answer.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    text = unicodedata.normalize('NFKC', text).casefold().replace('−', '-')
    text = re.sub('(?<=\\d),(?=\\d{3}(?:\\D|$))', '', text)
    return [re.sub('\\s+', '', m[0]) for m in PATTERN.finditer(text)]

def contains_answer_alias(text, answer):
    """Contains answer alias.

Inputs: text, answer
Outputs: Return the computed result; invalid inputs raise an exception."""
    hay, needle = (tokenize_answer(text), tokenize_answer(answer))
    return bool(needle) and any((hay[i:i + len(needle)] == needle for i in range(len(hay) - len(needle) + 1)))

def score_answer_aliases(text, record):
    """Score answer aliases.

Inputs: text, record
Outputs: Return the computed result; invalid inputs raise an exception."""
    aliases = list(dict.fromkeys([record['target']] + record['answers']))
    matched = [a for a in aliases if contains_answer_alias(text, a)]
    return dict(correct=bool(matched), matched_answers=matched)

def score_answer_groups(prediction, record):
    """Score answer groups.

Inputs: prediction, record
Outputs: Return the computed result; invalid inputs raise an exception."""
    hay = tokenize_answer(prediction)
    groups = record['required_alias_groups']
    matched = []
    for group in groups:
        hits = []
        for alias in group:
            needle = tokenize_answer(alias)
            if needle and any((hay[i:i + len(needle)] == needle for i in range(len(hay) - len(needle) + 1))):
                hits.append(alias)
        matched.append(hits)
    return dict(correct=all((bool(g) for g in matched)), matched_groups=matched, matched_group_count=sum((bool(g) for g in matched)), required_group_count=len(groups))

def score_dataset_prediction(task, text, row):
    """Score dataset prediction.

Inputs: task, text, row
Outputs: Return the computed result; invalid inputs raise an exception."""
    if task == 'factscore':
        return None  # Biographies have no per-row alias match.
    return score_answer_groups(text, row) if task == 'sealqa' else score_answer_aliases(text, row)


def rescore_predictions(task, predictions, rows):
    """Rescore predictions.

Inputs: task, predictions, rows
Outputs: Return the computed result; invalid inputs raise an exception."""
    assert [p['source_id'] for p in predictions] == [r['source_id'] for r in rows], 'Missing, reordered or duplicate predictions'
    if task == 'factscore':
        # OpenFActScore evaluates the entire corpus after the answer model exits.
        return dict(n=len(rows), correct=None, alias_hit_percent=None)
    correct = 0
    for p, r in zip(predictions, rows):
        text = p['contextual']['answer'] if 'contextual' in p else p['generated_text']
        match = score_dataset_prediction(task, text, r)
        if 'match' in p:
            assert p['match'] == match, (task, r['source_id'], 'score mismatch')
        correct += match['correct']
    return dict(n=len(rows), correct=correct, alias_hit_percent=100 * correct / len(rows))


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
    from eval.factoid_qa_eval.prepare_dataset import TASKS, add_hub_arguments, build_runtime_records, download_benchmark_bundle
    from eval.share import hash_file, read_json, write_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', type=Path)
    p.add_argument('--dataset', choices=TASKS + ('factscore',))
    p.add_argument('--data-receipt', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--allow-smoke', action='store_true')
    add_hub_arguments(p, optional=True)
    a = p.parse_args(argv)
    receipt = read_json(a.data_receipt or a.predictions.parent / 'data_receipt.json')
    task = a.dataset or receipt['dataset']
    if task != receipt['dataset']:
        p.error('Dataset differs from generation receipt')
    if task == 'factscore':
        from eval.factscore_eval import evaluate_biographies
        result = evaluate_biographies(a.predictions, receipt)
        result['alias_hit_percent'] = None  # Unused QA field in the shared score reader.
        if a.output:
            write_json(a.output, result)
        print('FActScore (%)', result['factscore_percent'], 'N', result['n'])
        return result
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
