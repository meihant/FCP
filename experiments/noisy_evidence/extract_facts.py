"""Reuse public query-guided extraction; evidence is golden followed by the retrieved passages."""
from protocol import CONFIG_FILE, OUTPUT, DATASETS, KS, read_json, write_json, file_hash, object_hash, verify_config, require_stage, make_variant
import threading

def main():
    """Extract all matched evidence variants with the registered query-guided pipeline."""
    from eval.query_guided_triple_extraction_pipeline import QueryGuidedTripleExtractor
    p = verify_config()
    require_stage('RERANK_READY.json')
    ext = QueryGuidedTripleExtractor(p['extractor']).load_resident(batch_size=256, max_num_batched_tokens=8192)
    try:
        for dataset in DATASETS:
            source = read_json(OUTPUT / dataset / 'data.json')
            for start in range(0, len(source), 32):
                rows = []
                for r in source[start:start + 32]:
                    hits = read_json(OUTPUT / dataset / 'ranked' / (object_hash(r['question']) + '.json'))['hits']
                    for k in KS:
                        v = make_variant(r, hits, k)
                        path = OUTPUT / dataset / 'extractions' / (object_hash(v['source_id']) + '.json')
                        if path.exists():
                            assert read_json(path)['input_sha256'] == object_hash(v) and read_json(path)['plan_sha256'] == file_hash(CONFIG_FILE)
                        else:
                            rows.append(v)
                if not rows:
                    continue
                trace = []
                completed = set()
                by_id = {r['source_id']: r for r in rows}
                for result in ext.extract_stream(rows, stop_event=threading.Event(), trace=trace):
                    assert result['source_id'] not in completed
                    completed.add(result['source_id'])
                    original = by_id[result['source_id']]
                    assert all((result[key] == value for key, value in original.items()))
                    write_json(OUTPUT / dataset / 'extractions' / (object_hash(result['source_id']) + '.json'), dict(input_sha256=object_hash(original), row=result, plan_sha256=file_hash(CONFIG_FILE)))
                assert completed == set(by_id), 'Incomplete extraction batch'
                write_json(OUTPUT / dataset / 'extraction_trace' / ('%06d-' % start + object_hash(sorted(by_id)) + '.json'), trace)
                print('EXTRACT_SOURCE', dataset, min(start + 32, len(source)), '/', len(source), flush=True)
    finally:
        ext.close()
    write_json(OUTPUT / 'EXTRACTION_READY.json', dict(passed=True, plan_sha256=file_hash(CONFIG_FILE)))
