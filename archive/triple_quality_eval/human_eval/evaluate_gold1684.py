#!/usr/bin/env python3
"""Strict full-coverage, resumable evaluation using the original metric functions."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from archive.triple_quality_eval.human_eval.eval_llm_human_similarity import load_tsv_triples
from archive.triple_quality_eval.human_eval.triple_similarity_local import (VLLMJudgeClient, compute_edit_similarity_matrix,
                                     compute_llm_similarity_matrix, evaluate_from_matrix)


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--method', choices=['edit', 'llm'], required=True)
    parser.add_argument('--model-index', type=int)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shard-count', type=int, default=1)
    parser.add_argument('--model-root', type=Path, default=Path('models'))
    parser.add_argument('--api-root', default='http://127.0.0.1:8008')
    parser.add_argument('--judge-batch-size', type=int, default=256)
    args = parser.parse_args()
    if args.judge_batch_size < 1:
        parser.error('--judge-batch-size must be positive')
    manifest = json.loads((args.run_dir/'manifest.json').read_text())
    gold = {}
    for doc in manifest['documents']:
        path = args.run_dir/'gold'/f'{doc}_gold.tsv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['gold_sha256'][str(doc)]
        gold[doc] = load_tsv_triples(path)
    assert len(gold) == 60 and sum(map(len, gold.values())) == 1684
    method_dir = args.run_dir/('edit' if args.method == 'edit' else 'llm-judge')
    method_dir.mkdir(exist_ok=True)
    models = manifest['models'] if args.model_index is None else [manifest['models'][args.model_index]]
    models = models[args.shard_index::args.shard_count]
    judge = None
    pair_cache = {}
    if args.method == 'llm':
        print('JUDGE_BATCH_SIZE', args.judge_batch_size, flush=True)
        judge = VLLMJudgeClient(base_url=args.api_root+'/v1/completions', model='llama3.1-70b-judge',
                                model_path=str(args.model_root/'Llama-3.1-70B-Instruct'),
                                max_new_tokens=32, temperature=0.0, timeout=1200, strict_outputs=True)
    for spec in models:
        name = spec['model']
        paths = {doc: args.run_dir/'predictions'/name/f'{doc}_pred.tsv' for doc in gold}
        missing = [doc for doc, path in paths.items() if not path.exists()]
        if missing:
            raise RuntimeError(f'{name}: missing predictions for {missing}; refusing a partial summary')
        out = method_dir/name
        out.mkdir(exist_ok=True)
        results = []
        for doc, pred_path in paths.items():
            predictions = load_tsv_triples(pred_path)
            refs = gold[doc]
            fingerprint = hashlib.sha256(json.dumps([predictions, refs, args.method, manifest['threshold']], sort_keys=True).encode()).hexdigest()
            checkpoint = out/f'{doc}.json'
            if checkpoint.exists():
                cached = json.loads(checkpoint.read_text())
                if cached['fingerprint'] == fingerprint:
                    results.append(cached)
                    continue
            if args.method == 'edit':
                matrix = compute_edit_similarity_matrix(predictions, refs, edit_metric='token_set', remove_stopwords=True, triple_text_mode='plain')
            else:
                # Save each scored batch, so interruptions do not discard a document's work.
                matrix_path = out/f'{doc}.npz'
                if matrix_path.exists():
                    with np.load(matrix_path) as saved:
                        assert str(saved['fingerprint']) == fingerprint
                        matrix = saved['matrix']
                else:
                    matrix = np.full((len(predictions), len(refs)), np.nan)
                pending = list(zip(*np.where(np.isnan(matrix))))
                for start in range(0, len(pending), args.judge_batch_size):
                    indices = pending[start:start+args.judge_batch_size]
                    pairs = list(dict.fromkeys((predictions[i], refs[j]) for i, j in indices
                                               if (predictions[i], refs[j]) not in pair_cache))
                    if pairs:
                        for attempt in range(3):
                            try:
                                scores = judge.score_batch(pairs)
                                assert len(scores) == len(pairs)
                                break
                            except Exception:
                                if attempt == 2:
                                    raise
                                time.sleep(5*(attempt+1))
                        pair_cache.update(zip(pairs, scores))
                    for i, j in indices:
                        matrix[i, j] = pair_cache[predictions[i], refs[j]]
                    temporary = out/f'{doc}.tmp.npz'
                    np.savez_compressed(temporary, fingerprint=fingerprint, matrix=matrix)
                    temporary.replace(matrix_path)
                assert not np.isnan(matrix).any()
            metrics = evaluate_from_matrix(predictions, refs, matrix, threshold=0.8)
            record = {'fingerprint': fingerprint, 'doc_id': doc, 'model': name,
                      **{key: metrics[key] for key in ['hard_precision', 'hard_recall', 'hard_f1', 'num_predictions', 'num_references', 'num_aligned_predictions', 'num_aligned_references']}}
            tmp = checkpoint.with_suffix('.tmp')
            tmp.write_text(json.dumps(record, indent=2)+'\n')
            tmp.replace(checkpoint)
            results.append(record)
            print(args.method, name, doc, f"Hard F1={record['hard_f1']:.4f}", flush=True)
        assert len(results) == 60 and sum(r['num_references'] for r in results) == 1684
        summary = {'model': name, 'family': spec['family'], 'method': args.method,
                   'documents': 60, 'gold_triples': 1684, 'threshold': 0.8,
                   'macro_hard_f1': sum(r['hard_f1'] for r in results)/60,
                   'total_predictions': sum(r['num_predictions'] for r in results)}
        (method_dir/f'{name}.json').write_text(json.dumps(summary, indent=2)+'\n')
        print('MODEL_COMPLETE', json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
