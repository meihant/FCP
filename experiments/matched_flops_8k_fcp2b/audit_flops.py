"""Count actual 8k packs under an explicit matrix-FLOP convention.

Forward+backward=3 matrix forwards; checkpoint recomputation adds one body
forward. Causal QK/AV counts useful triangular products, not tile padding.
Exclude logging-only forwards, scalar ops, optimizer, communication and I/O.
Liger's dense head projects ALL hidden positions, including ignored labels.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import pickle


def read_json(path):
    """Read a JSON manifest. Input: path. Output: parsed object."""
    return json.loads(Path(path).read_text())


def digest(path):
    """Hash a source or manifest file. Input: path. Output: SHA256 hex."""
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def count_chunk(chunk):
    """Read one original pickle chunk. Output: per-pack integer sufficient statistics."""
    with open(chunk['path'], 'rb') as stream:
        stream.seek(chunk['offset'])
        rows = pickle.load(stream)
    assert len(rows) == chunk['packs']
    result = []
    for row in rows:
        lengths = row['seq_lengths']
        tokens = len(row['input_ids'])
        assert sum(lengths) == tokens == row['_training_tokens']
        assert len(row['labels']) == tokens and row['labels'][0] == -100
        result.append([tokens, sum(n * (n + 1) for n in lengths),
                       tokens - row['labels'].count(-100), row['_source_tokens'],
                       row['_source_rows'], len(lengths)])
    return result


def step_ranges(n):
    """Reproduce the public four-rank/global128 step boundaries, including uneven tails."""
    bounds = list(range(0, n, 128)) + [n]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < 4:
        bounds[-2] -= 4
    return list(zip(bounds[:-1], bounds[1:]))


def dimensions(config):
    """Derive body and head matrix sizes from the actual checkpoint config."""
    d, layers = config['hidden_size'], config['num_hidden_layers']
    q = config['num_attention_heads'] * config['head_dim']
    kv = config['num_key_value_heads'] * config['head_dim']
    body = layers * (d*q + 2*d*kv + q*d + 3*d*config['intermediate_size'])
    return dict(hidden=d, layers=layers, query_width=q, body_weights=body, vocab=config['vocab_size'])


def components(stats, dims):
    """Compute integer matrix FLOPs; all hidden positions enter the fused dense head."""
    tokens, pairs = stats[:2]
    return dict(body=8*dims['body_weights']*tokens,
                attention=8*dims['layers']*dims['query_width']*pairs,
                head=6*dims['hidden']*dims['vocab']*tokens)


def audit_method(root, method, config, out, workers, max_segments):
    """Audit each real update in a corpus prefix and cache compact, manifest-bound counts."""
    manifest_path = root / method / 'READY.json'
    manifest = read_json(manifest_path)
    assert manifest['passed']
    dims = dimensions(read_json(config))
    steps, cumulative = [], [0] * 6
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for seg in manifest['segments'][:max_segments]:
            cache = out / f'{method}_segment_{seg["segment"]}.json'
            identity = hashlib.sha256(json.dumps(seg, sort_keys=True).encode()).hexdigest()
            if cache.exists():
                saved = read_json(cache)
                assert saved['segment_identity'] == identity
                rows = saved['rows']
            else:
                rows = []
                for part in pool.map(count_chunk, seg['chunks'], chunksize=1):
                    rows.extend(part)
                cache.write_text(json.dumps(dict(segment_identity=identity, rows=rows)))
            assert len(rows) == seg['packs']
            ranges = step_ranges(len(rows))
            assert len(ranges) == seg['end_step'] - seg['start_step']
            segment_total = [sum(r[i] for r in rows) for i in range(6)]
            assert segment_total[0] == seg['training_tokens']
            assert segment_total[3] == seg['source_tokens']
            assert segment_total[4] == seg['records']
            for offset, (lo, hi) in enumerate(ranges):
                stats = [sum(r[i] for r in rows[lo:hi]) for i in range(6)]
                cumulative = [a+b for a,b in zip(cumulative, stats)]
                parts = components(cumulative, dims)
                steps.append(dict(step=seg['start_step']+offset+1, stats=cumulative[:],
                                  components=parts, flops=sum(parts.values())))
            print(method, 'segment', seg['segment'], 'step', steps[-1]['step'],
                  'FLOPs', steps[-1]['flops'], flush=True)
    receipt = dict(manifest_sha256=digest(manifest_path), config_sha256=digest(config),
                   dimensions=dims, stats_columns=['training_tokens','sum_n_times_n_plus_1',
                   'supervised_tokens','source_tokens','records','fragments'], steps=steps)
    (out / f'{method}_steps.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def main():
    """Audit the FCP anchor and Vanilla prefix; output the nearest bracketing updates."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    w, out = args.work_root, args.out
    out.mkdir(parents=True, exist_ok=True)
    fcp_model = w/'releases/doc8k_prefetch_20261204/fcp/models/FCP-SmolLM2-360M-20B-8k/checkpoints/2B'
    vanilla_model = w/'training_runs/matched_flops_8k_fcp2b/restored_anonymous_4b'
    fcp = audit_method(w/'corpora/doc8k_prefetch_20261204/fcp', 'fcp', fcp_model/'config.json', out, args.workers, 1)
    vanilla = audit_method(w/'corpora/doc8k_prefetch_20261204/vanilla', 'vanilla', vanilla_model/'config.json', out, args.workers, 3)
    fm, vm = read_json(fcp_model/'training_metadata.json'), read_json(vanilla_model/'training_metadata.json')
    anchor = fcp['steps'][-1]
    start = next(s for s in vanilla['steps'] if s['step'] == vm['step'])
    for actual, meta in [(anchor, fm), (start, vm)]:
        assert actual['step'] == meta['step']
        assert actual['stats'][0] == meta['training_tokens']
        assert actual['stats'][3] == meta['source_tokens']
        assert actual['stats'][4] == meta['records']
    target = anchor['flops']
    upper = next(s for s in vanilla['steps'] if s['flops'] >= target)
    lower = next(s for s in vanilla['steps'] if s['step'] == upper['step']-1)
    chosen = min([lower, upper], key=lambda s: abs(s['flops']-target))
    result = dict(passed=True, convention=__doc__, anchor=anchor, vanilla_4b=start,
                  vanilla_lower=lower, vanilla_upper=upper, nearest=chosen,
                  additional_steps=chosen['step']-start['step'],
                  additional_flops=chosen['flops']-start['flops'],
                  relative_difference=(chosen['flops']-target)/target,
                  source_sha256=digest(__file__),
                  old_supervised_only_head_flops=sum(anchor['components'].values())-anchor['components']['head']+6*fcp['dimensions']['hidden']*fcp['dimensions']['vocab']*anchor['stats'][2])
    assert result['additional_steps'] > 0
    (out/'RESULT.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2), flush=True)

if __name__ == '__main__':
    main()
