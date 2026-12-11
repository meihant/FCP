"""Matched cohort, public BF16 greedy KV decoding and number-aware answer/alias scoring."""
from protocol import CONFIG_FILE, OUTPUT, DATASETS, KS, METHODS, WINDOW, BUDGET, Path, read_json, write_json, file_hash, object_hash, verify_config, require_stage, make_variant, prepare_prompt, validate_outputs
import gc, csv
from protocol import common_cohort
from eval.share import load_generation_model, generate_cached_answers, verify_cached_generation
from eval.evaluation import score_dataset_prediction

def prepare_groups(dataset, tok, method):
    """Bind cached triples to current evidence and tokenize every K for one method."""
    data = read_json(OUTPUT / dataset / 'data.json')
    groups = {k: [] for k in KS}
    lengths = {}
    for r in data:
        lengths[r['source_id']] = {}
        for k in KS:
            path = OUTPUT / dataset / 'extractions' / (object_hash(r['source_id'] + '::wiki' + str(k)) + '.json')
            obj = read_json(path)
            hits = read_json(OUTPUT / dataset / 'ranked' / (object_hash(r['question']) + '.json'))['hits']
            v = make_variant(r, hits, k)
            assert obj['input_sha256'] == object_hash(v) and obj['plan_sha256'] == file_hash(CONFIG_FILE)
            assert all((obj['row'][key] == value for key, value in v.items()))
            row = prepare_prompt(method, obj['row'], tok)
            groups[k].append(row)
            lengths[r['source_id']][str(k)] = len(row['ids'])
    return (groups, lengths)

def select_cohort():
    """Retain the same IDs across every method and K without truncating any evidence."""
    from transformers import AutoTokenizer
    p = verify_config()
    require_stage('EXTRACTION_READY.json')
    for ds in DATASETS:
        lengths = {}
        for m in METHODS:
            tok = AutoTokenizer.from_pretrained(p['models'][m], padding_side='left', local_files_only=True)
            _, lengths[m] = prepare_groups(ds, tok, m)
        source = read_json(OUTPUT / ds / 'data.json')
        good, excluded = common_cohort(source, lengths)
        write_json(OUTPUT / ds / 'COHORT.json', dict(source_n=len(source), n=len(good), ids=good, excluded=excluded, lengths=lengths, window=WINDOW, answer_budget=BUDGET, plan_sha256=file_hash(CONFIG_FILE)))

def evaluate_method(method):
    """Run actual shared GPU smoke, greedy cached answers and resumable scoring."""
    import torch
    p = verify_config()
    model, tok, eos, _ = load_generation_model(Path(p['models'][method]))
    torch.manual_seed(42)
    for ds in DATASETS:
        c = read_json(OUTPUT / ds / 'COHORT.json')
        assert c['plan_sha256'] == file_hash(CONFIG_FILE)
        allowed = set(c['ids'])
        groups, _ = prepare_groups(ds, tok, method)
        for k in KS:
            group = [r for r in groups[k] if r['original_source_id'] in allowed]
            assert [r['original_source_id'] for r in group] == c['ids']
            root = OUTPUT / ds / 'evaluations' / (method + '_k' + str(k))
            signature = object_hash(dict(plan=file_hash(CONFIG_FILE), inputs=[(r['source_id'], r['prompt_sha256']) for r in group]))
            stress = sorted(group, key=lambda r: len(r['ids']), reverse=True)[:32]
            state = verify_cached_generation(model, tok, eos, stress)
            write_json(root / 'smoke/state.json', state)
            first = generate_cached_answers(model, tok, eos, stress, budget=BUDGET)
            write_json(root / 'smoke/first.json', first)
            second = generate_cached_answers(model, tok, eos, stress, budget=BUDGET)
            write_json(root / 'smoke/second.json', second)
            validate_outputs(first + second, eos)
            assert len(first) == len(second) == len(stress)
            write_json(root / 'smoke/PASSED.json', dict(passed=True, signature=signature, different_answers=sum((a['generated_token_ids'] != b['generated_token_ids'] for a, b in zip(first, second))), repeat_policy='diagnostic only'))
            all_predictions = []
            for start in range(0, len(group), 32):
                batch = group[start:start + 32]
                path = root / 'chunks' / ('%06d.json' % start)
                if path.exists():
                    receipt = read_json(path)
                    assert receipt['signature'] == signature
                    pred = receipt['predictions']
                    assert object_hash(pred) == receipt['predictions_sha256']
                else:
                    outputs = generate_cached_answers(model, tok, eos, batch, budget=BUDGET)
                    assert len(outputs) == len(batch)
                    validate_outputs(outputs, eos)
                    pred = [dict(o, source_id=r['original_source_id'], prompt_sha256=r['prompt_sha256'], input_tokens=len(r['ids']), input_overflow_fallback=r['input_overflow_fallback'], fallback_to_raw=r.get('fallback_to_raw', False), match=score_dataset_prediction(ds, o['generated_text'], r)) for r, o in zip(batch, outputs)]
                    write_json(path, dict(signature=signature, predictions=pred, predictions_sha256=object_hash(pred)))
                assert len(pred) == len(batch)
                validate_outputs(pred, eos)
                for r, o in zip(batch, pred):
                    assert tok.decode(o['generated_token_ids'], skip_special_tokens=True, clean_up_tokenization_spaces=False) == o['generated_text']
                    assert o['source_id'] == r['original_source_id'] and o['prompt_sha256'] == r['prompt_sha256']
                    assert o['match'] == score_dataset_prediction(ds, o['generated_text'], r)
                all_predictions.extend(pred)
                if start % 320 == 0:
                    print('GENERATE', ds, method, k, len(all_predictions), '/', len(group), flush=True)
            write_json(root / 'predictions.json', all_predictions)
            score = dict(dataset=ds, method=method, k=k, n=len(group), alias_hit_percent=100 * sum((x['match']['correct'] for x in all_predictions)) / len(group), predictions_sha256=file_hash(root / 'predictions.json'), signature=signature, plan_sha256=file_hash(CONFIG_FILE), smoke_passed=True)
            write_json(root / 'score.json', score)
            print('CELL_COMPLETE', score, flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

def report():
    """Independently rescore all twenty matched cells before publishing the summary."""
    p = verify_config()
    cells = []
    for ds in DATASETS:
        cohort_receipt = read_json(OUTPUT / ds / 'COHORT.json')
        assert cohort_receipt['plan_sha256'] == file_hash(CONFIG_FILE)
        source = {r['source_id']: r for r in read_json(OUTPUT / ds / 'data.json')}
        for k in KS:
            for method in METHODS:
                root = OUTPUT / ds / 'evaluations' / (method + '_k' + str(k))
                s = read_json(root / 'score.json')
                pred = read_json(root / 'predictions.json')
                gate = read_json(root / 'smoke/PASSED.json')
                assert s['predictions_sha256'] == file_hash(root / 'predictions.json') and gate['passed'] and (gate['signature'] == s['signature']) and (s['plan_sha256'] == file_hash(CONFIG_FILE))
                assert [r['source_id'] for r in pred] == cohort_receipt['ids'] and len(pred) == s['n']
                for x in pred:
                    assert x['match'] == score_dataset_prediction(ds, x['generated_text'], source[x['source_id']])
                assert abs(s['alias_hit_percent'] - 100 * sum((x['match']['correct'] for x in pred)) / len(pred)) < 1e-10
                cells.append(s)
    write_json(OUTPUT / 'summary.json', dict(complete=True, cells=cells, expected_cells=20, metric='number-aware normalized answer/alias containment in up to 32 generated tokens', context_order='golden + ranked Wikipedia + completion', model_family='SmolLM2-360M-20B-8k'))
    with (OUTPUT / 'results.csv').open('w') as f:
        keys = ['dataset', 'k', 'method', 'n', 'alias_hit_percent']
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(({k: r[k] for k in keys} for r in cells))
    write_json(OUTPUT / 'COMPLETE.json', dict(passed=True, cells=20, summary_sha256=file_hash(OUTPUT / 'summary.json')))
