"""CPU: pinned datasets and full-Wikipedia BM25 candidates; never use answers to retrieve."""
from protocol import CONFIG_FILE, OUTPUT, DATASETS, Path, os, json, read_json, write_json, file_hash, object_hash, verify_config, deduplicate_passages
import time
import hashlib

def main():
    """Verify local assets, load pinned datasets and retrieve question-only BM25 candidates."""
    from eval.factoid_qa_eval.prepare_dataset import download_benchmark_bundle, build_runtime_records
    from transformers import AutoTokenizer
    os.environ.setdefault('OPENAI_API_KEY', 'unused-local-lucene-only')
    from pyserini.search.lucene import LuceneSearcher
    p = verify_config()
    for method, files in p['model_hashes'].items():
        for name, value in files.items():
            assert file_hash(Path(p['models'][method]) / name) == value, (method, name)
    for name, value in p['extractor_hashes'].items():
        assert file_hash(Path(p['extractor']) / name) == value, name
    for f, value in p['reranker_content_hashes'].items():
        if len(value) == 64:
            actual = file_hash(f)
        else:
            b = Path(f).read_bytes()
            actual = hashlib.sha1(('blob ' + str(len(b)) + '\x00').encode() + b).hexdigest()
        assert actual == value, f
    s = LuceneSearcher(p['index'])
    s.set_bm25(0.9, 0.4)
    assert s.num_docs == p['index_documents']
    tokenizer = AutoTokenizer.from_pretrained(p['models']['vanilla'], local_files_only=True)
    receipts = {}
    for dataset in DATASETS:
        rows, receipt = download_benchmark_bundle(dataset, p['dataset_repo'], 'dataset', p['dataset_revision'], '', p['hub_cache'], True)
        assert len(rows) == p['expected_n'][dataset]
        runtime = build_runtime_records(rows, receipt['completion_version'])
        write_json(OUTPUT / dataset / 'data.json', runtime)
        write_json(OUTPUT / dataset / 'data_receipt.json', receipt)
        receipts[dataset] = receipt
        for start in range(0, len(runtime), 32):
            group = runtime[start:start + 32]
            pending = []
            for row in group:
                key = object_hash(row['question'])
                path = OUTPUT / dataset / 'candidates' / (key + '.json')
                if path.exists():
                    assert read_json(path)['question'] == row['question'] and read_json(path)['plan_sha256'] == file_hash(CONFIG_FILE)
                else:
                    pending.append(row)
            if not pending:
                continue
            t = time.monotonic()
            hits = s.batch_search([r['question'] for r in pending], [r['source_id'] for r in pending], k=p['candidate_k'], threads=p.get('search_threads', 8))
            for r in pending:
                hh = [dict(id=h.docid, text=json.loads(s.doc(h.docid).raw())['contents'], bm25_score=float(h.score)) for h in hits[r['source_id']]]
                hh = deduplicate_passages(hh)
                assert len(hh) >= 20, (dataset, r['source_id'], len(hh))
                assert all((0 < len(tokenizer.encode(h['text'], add_special_tokens=False)) <= 100 for h in hh)), 'Passage boundary policy changed'
                write_json(OUTPUT / dataset / 'candidates' / (object_hash(r['question']) + '.json'), dict(question=r['question'], hits=hh, plan_sha256=file_hash(CONFIG_FILE)))
            print('BM25', dataset, start + len(group), '/', len(runtime), 'seconds', time.monotonic() - t, flush=True)
    s.close()
    write_json(OUTPUT / 'INPUTS_READY.json', dict(passed=True, plan_sha256=file_hash(CONFIG_FILE), receipts=receipts, runtime_hashes={ds: file_hash(OUTPUT / ds / 'data.json') for ds in DATASETS}, models_hash_verified=True, reranker_hash_verified=True))
