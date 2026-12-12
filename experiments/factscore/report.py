"""Validate and aggregate complete FActScore cells without inventing missing scores."""
import csv
from protocol import *


def validate_cell(model, rows):
    """Bind a finished score to the model, exact predictions, inputs and actual GPU gates."""
    folder = OUT / model['name']
    done = read(folder / 'GENERATION_COMPLETE.json')
    score = read(folder / 'score.json')
    assert done['passed'] and score['n'] == done['n'] == len(rows) == 500
    assert done['identity']['model'] == score['model'] == model
    assert done['identity']['code'] == score['source_code'] == code_identity()
    assert done['identity']['inputs_sha256'] == sha(OUT / 'evidence.json')
    assert done['predictions_sha256'] == score['predictions_sha256'] == sha(folder / 'generations.jsonl')
    input_path = folder / ('actual_inputs.json' if model['method'] == 'colmlm' else 'actual_inputs.jsonl')
    assert done['actual_inputs_sha256'] == sha(input_path)
    predictions = [json.loads(line) for line in (folder / 'generations.jsonl').read_text().splitlines()]
    assert [p['source_id'] for p in predictions] == [r['source_id'] for r in rows]
    assert [p['topic'] for p in predictions] == score['topics'] == [r['topic'] for r in rows]
    assert len(score['decisions']) == 500
    assert score['scoring'] == CONFIG['scoring'] and score['generation'] == CONFIG['generation']
    assert score['assets_sha256'] == sha(RESOURCES / 'ASSETS_READY.json')
    assert read(folder / 'GPU_SMOKE_PASSED.json')['passed']
    smoke = read(folder / 'SCORING_GPU_SMOKE_PASSED.json')
    assert smoke['passed'] and smoke['result']['predictions_sha256'] == score['predictions_sha256']
    return score


def main():
    """Write partial or complete JSON/CSV summaries after validating every present score."""
    rows = verify_inputs()
    results = []
    for model in MODELS:
        row = dict(name=model['name'], status='not_complete')
        if (OUT / model['name'] / 'score.json').exists():
            result = validate_cell(model, rows)
            row.update(status='complete', n=500,
                factscore_percent=None if result['score'] is None else 100 * result['score'],
                unpenalized_percent=None if result['init_score'] is None else 100 * result['init_score'],
                respond_percent=None if result['respond_ratio'] is None else 100 * result['respond_ratio'],
                facts=result['num_facts_per_response'])
        results.append(row)
    completed = sum(r['status'] == 'complete' for r in results)
    save(OUT / 'SUMMARY.json', dict(models=results, expected=len(MODELS), completed=completed,
         passed=completed == len(MODELS), topics=500, frequency_filter=None,
         protocol=CONFIG, source_code=code_identity()))
    with (OUT / 'scores.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=['name', 'status', 'n', 'factscore_percent',
            'unpenalized_percent', 'respond_percent', 'facts'])
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps(results, ensure_ascii=False, indent=2))
