"""Independent candidate-ranking adaptation; no upstream Inside-Out code is vendored."""
import contextlib
import gc
import hashlib
import json
from pathlib import Path
from statistics import mean
from prepare_dataset import normalize_answer, normalize_source


def file_hash(path):
    """Return a streaming SHA256 digest of a local file."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    """Atomically save a JSON value, rejecting nonfinite numbers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def read_json(path):
    """Load and return a local JSON document."""
    return json.loads(Path(path).read_text())


def object_hash(value):
    """Return a canonical JSON hash for inputs, signatures and cached predictions."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def cached_result(path, signature, producer):
    """Return a hash-validated result or evaluate and atomically checkpoint its producer."""
    if path.exists():
        saved = read_json(path)
        assert saved['signature'] == signature, ('Stale checkpoint', str(path))
        assert saved['sha256'] == object_hash(saved['value']), ('Corrupt checkpoint', str(path))
        return saved['value']
    value = producer()
    save_json(path, dict(signature=signature, value=value, sha256=object_hash(value)))
    return value


def knowledge_score(scores, labels):
    """Return strict pairwise K for scores and Boolean gold labels; ties contribute zero."""
    positive = [s for s, label in zip(scores, labels) if label]
    negative = [s for s, label in zip(scores, labels) if not label]
    assert positive and negative and len(scores) == len(labels)
    return sum(p > n for p in positive for n in negative) / (len(positive) * len(negative))


def select_training_pair(row, candidates, nll):
    """Return a Top1-correct gold/hard-negative pair, or None if the fact fails selection."""
    labels = [normalize_answer(c) == row['object_key'] for c in candidates]
    assert any(labels) and not all(labels) and len(candidates) == len(nll)
    winner = min(range(len(nll)), key=nll.__getitem__)
    if not labels[winner]:
        return None
    negative = min((i for i, label in enumerate(labels) if not label), key=nll.__getitem__)
    return dict(fact_id=row['fact_id'], positive=row['gold']['text'], negative=candidates[negative],
                negative_index=negative, negative_nll=nll[negative], top1_index=winner,
                top1=candidates[winner], top1_nll=nll[winner])


class CandidateEncoder:
    """Load a frozen LM and encode answer-tail states and average answer-token NLL."""

    def __init__(self, model_spec, batch_size=128):
        """Load the specified local checkpoint in BF16 SDPA; retain its native tokenizer."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.method, self.batch_size = torch, model_spec['method'], batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_spec['path'], local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(model_spec['path'], local_files_only=True,
                            dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
        self.model.requires_grad_(False)
        config = getattr(self.model.config, 'text_config', self.model.config)
        self.layers, self.hidden = config.num_hidden_layers, config.hidden_size
        self.gemma = config.model_type.startswith('gemma')
        self.window = config.max_position_embeddings
        assert not getattr(config, 'final_logit_softcapping', None), 'Unsupported output softcapping'

    def prefix(self, query):
        """Return empty-evidence FCP reconstruction or raw closed-book completion text."""
        if self.method == 'fcp':
            from train.preprocessing import build_reconstruction_prompt
            return build_reconstruction_prompt('') + query
        assert self.method == 'vanilla'
        return query

    def token_ids(self, query, answer):
        """Encode native special tokens on the prefix only; answer includes its leading space."""
        prefix = self.prefix(query)
        continuation = (' ' if prefix and not prefix[-1].isspace() and answer and not answer[0].isspace() else '') + answer
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=True)
        answer_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
        assert prefix_ids and answer_ids and len(prefix_ids) + len(answer_ids) <= self.window
        if self.gemma:
            assert prefix_ids == [self.tokenizer.bos_token_id] + self.tokenizer.encode(prefix, add_special_tokens=False)
        return prefix_ids, answer_ids

    def encode(self, examples, layers=None, likelihood=True):
        """Return [examples,layers,width] tail states and mean NLL, using right-padding masks."""
        import numpy as np
        torch = self.torch
        layers = list(range(1, self.layers + 1)) if layers is None else list(layers)
        encoded = [self.token_ids(q, a) for q, a in examples]
        lengths = [len(p) + len(a) for p, a in encoded]
        ids = torch.full((len(encoded), max(lengths)), self.tokenizer.pad_token_id, device='cuda', dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, (p, a) in enumerate(encoded):
            ids[i, :lengths[i]] = torch.tensor(p + a, device='cuda')
            mask[i, :lengths[i]] = 1
        with torch.inference_mode():
            output = self.model.model(input_ids=ids, attention_mask=mask, output_hidden_states=bool(layers), use_cache=False)
            features = None
            if layers:
                last = torch.tensor(lengths, device='cuda') - 1
                batch = torch.arange(len(encoded), device='cuda')
                features = torch.stack([output.hidden_states[layer][batch, last] for layer in layers], dim=1).float().cpu().numpy()
                assert np.isfinite(features).all()
            nll = None
            if likelihood:
                bi, pi, target, owner = [], [], [], []
                for i, (p, a) in enumerate(encoded):
                    for j, token in enumerate(a):
                        bi.append(i); pi.append(len(p) + j - 1); target.append(token); owner.append(i)
                logits = self.model.lm_head(output.last_hidden_state[bi, pi])
                losses = torch.nn.functional.cross_entropy(logits.float(), torch.tensor(target, device='cuda'), reduction='none')
                sums = torch.zeros(len(encoded), device='cuda').scatter_add_(0, torch.tensor(owner, device='cuda'), losses)
                nll = (sums / torch.tensor([len(a) for _, a in encoded], device='cuda')).cpu().numpy()
                assert np.isfinite(nll).all()
        return features, nll

    def candidates(self, query, candidates, layers=None, likelihood=True):
        """Score every candidate, concatenating bounded batches without pruning the pool."""
        import numpy as np
        features, losses = [], []
        for start in range(0, len(candidates), self.batch_size):
            h, nll = self.encode([(query, a) for a in candidates[start:start + self.batch_size]], layers, likelihood)
            if h is not None:
                features.append(h)
            if nll is not None:
                losses.extend(nll.tolist())
        return (np.concatenate(features) if features else None), losses


@contextlib.contextmanager
def stable_linear_audit():
    """Use FP64 linear accumulation rounded to FP32 only inside numerical audit calls."""
    import torch
    import torch.nn.functional as functional
    original = functional.linear

    def audited_linear(inputs, weights, bias=None):
        """Evaluate FP32 linear inputs with higher precision and preserve all other dtypes."""
        if inputs.dtype == weights.dtype == torch.float32:
            return original(inputs.double(), weights.double(), None if bias is None else bias.double()).float()
        return original(inputs, weights, bias)

    functional.linear = audited_linear
    try:
        yield
    finally:
        functional.linear = original


def audit_encoder(encoder, examples):
    """Compare actual batched tail/NLL against independent unpadded full-model FP32 outputs."""
    import numpy as np
    import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    original = [(p, p.dtype) for p in list(encoder.model.parameters()) + list(encoder.model.buffers()) if p.is_floating_point()]
    tf32 = torch.backends.cuda.matmul.allow_tf32
    maximum_tail, maximum_nll = 0., 0.
    try:
        encoder.model.float()
        torch.backends.cuda.matmul.allow_tf32 = False
        with sdpa_kernel(SDPBackend.MATH), stable_linear_audit():
            actual, losses = encoder.encode(examples)
            for i, (query, answer) in enumerate(examples):
                p, a = encoder.token_ids(query, answer)
                ids = torch.tensor([p + a], device='cuda')
                with torch.inference_mode():
                    output = encoder.model(input_ids=ids, attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False)
                    expected = torch.stack([h[0, -1] for h in output.hidden_states[1:]]).float().cpu().numpy()
                    positions = torch.arange(len(p) - 1, len(p) + len(a) - 1, device='cuda')
                    expected_nll = float(torch.nn.functional.cross_entropy(output.logits[0, positions].float(), torch.tensor(a, device='cuda')))
                maximum_tail = max(maximum_tail, float(np.max(np.abs(actual[i] - expected))))
                maximum_nll = max(maximum_nll, abs(float(losses[i]) - expected_nll))
                assert np.allclose(actual[i], expected, rtol=1e-4, atol=1e-4)
                assert np.isclose(losses[i], expected_nll, rtol=1e-4, atol=1e-4)
    finally:
        with torch.no_grad():
            for parameter, dtype in original:
                parameter.data = parameter.data.to(dtype)
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return dict(passed=True, n=len(examples), max_tail_error=maximum_tail, max_nll_error=maximum_nll,
                native_prefix_specials=True, answer_specials=False, production_dtype='bfloat16', audit_dtype='float32')


def scan_training(encoder, facts, pools, dest, signature):
    """Scan all training facts and checkpoint model-specific Top1-correct hard-negative pairs."""
    selected = []
    for start in range(0, len(facts), 64):
        group = facts[start:start + 64]
        bound = dict(signature, stage='scan', inputs_sha256=object_hash(group))

        def scan_group():
            """Return selected pairs for this exact training-only group."""
            pairs = []
            for row in group:
                candidates = pools[row['dataset']][row['relation']]
                _, nll = encoder.candidates(row['query'], candidates, layers=[])
                pair = select_training_pair(row, candidates, nll)
                if pair is not None:
                    pairs.append(pair)
            return pairs

        selected.extend(cached_result(dest / 'scan' / f'{start:07d}.json', bound, scan_group))
        if start % 640 == 0:
            print('TRAIN_SCAN', signature['model'], start, len(facts), 'eligible', len(selected), flush=True)
    assert len({r['fact_id'] for r in selected}) == len(selected)
    save_json(dest / 'training_pairs.json', selected)
    return selected


def extract_training_features(encoder, facts, pairs, dest, signature):
    """Write resumable FP32 tail-feature batches for every selected positive/negative pair."""
    import numpy as np
    by_id = {r['fact_id']: r for r in facts}
    examples = [(by_id[p['fact_id']]['query'], answer) for p in pairs for answer in (p['positive'], p['negative'])]
    labels = np.tile([1, 0], len(pairs))
    chunks = []
    for start in range(0, len(examples), 64):
        path = dest / 'features' / f'{start:07d}.npy'
        receipt_path = path.with_suffix('.json')
        bound = dict(signature, stage='features', inputs_sha256=object_hash(examples[start:start + 64]))
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            assert receipt['signature'] == bound and receipt['sha256'] == file_hash(path)
        else:
            features, _ = encoder.encode(examples[start:start + 64], likelihood=False)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix('.tmp.npy')
            np.save(temporary, features)
            temporary.replace(path)
            save_json(receipt_path, dict(signature=bound, sha256=file_hash(path)))
        chunk = np.load(path, mmap_mode='r')
        assert chunk.shape == (min(64, len(examples) - start), encoder.layers, encoder.hidden)
        chunks.append(chunk)
    return chunks, labels


def fit_probe_grid(chunks, labels, cs, destination):
    """Fit standardized logistic probes at every layer/C; return original-feature weights."""
    import numpy as np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    weights, biases, grid = [], [], []
    for layer in range(chunks[0].shape[1]):
        x = np.concatenate([chunk[:, layer] for chunk in chunks]).astype(np.float64)
        scaler = StandardScaler().fit(x)
        z = scaler.transform(x)
        for regularization in cs:
            classifier = LogisticRegression(C=regularization, max_iter=2000, solver='lbfgs', tol=1e-6).fit(z, labels)
            assert int(classifier.n_iter_.max()) < 2000, 'Probe failed to converge'
            weight = classifier.coef_[0] / scaler.scale_
            bias = float(classifier.intercept_[0] - weight @ scaler.mean_)
            assert np.allclose(x @ weight + bias, classifier.decision_function(z), atol=1e-8)
            weights.append(weight); biases.append(bias)
            grid.append(dict(layer=layer + 1, C=regularization, iterations=int(classifier.n_iter_[0])))
        print('FIT_LAYER', layer + 1, flush=True)
    weights, biases = np.array(weights), np.array(biases)
    np.savez(destination, weights=weights, biases=biases)
    return weights, biases, grid


def validate_probe_grid(encoder, facts, pools, weights, biases, cs, dest, signature):
    """Select layer/C only on original validation facts using first-template mean strict K."""
    import numpy as np
    wg = weights.reshape(encoder.layers, len(cs), encoder.hidden)
    bg = biases.reshape(encoder.layers, len(cs))
    scores = []
    for i, row in enumerate(facts):
        candidates = pools[row['dataset']][row['relation']]
        bound = dict(signature, stage='validation', fact_sha256=object_hash(row), probe_sha256=file_hash(dest / 'grid.npz'))

        def score_validation():
            """Return all layer/C K values for this first-template validation fact."""
            h, _ = encoder.candidates(row['query'], candidates, likelihood=False)
            values = (np.einsum('nld,lcd->nlc', h, wg, optimize=True) + bg).reshape(len(candidates), -1)
            labels = np.array([normalize_answer(c) == row['object_key'] for c in candidates])
            return (values[labels, None, :] > values[None, ~labels, :]).mean(axis=(0, 1)).tolist()

        scores.append(cached_result(dest / 'validation' / (row['fact_id'] + '.json'), bound, score_validation))
        if i % 100 == 0:
            print('VALIDATE', signature['model'], i, len(facts), flush=True)
    average = np.asarray(scores).mean(axis=0)
    return int(np.argmax(average)), average.tolist()


def evaluate_probe_fact(encoder, row, candidates, layer, weight, bias):
    """Return three independent prompt scores and K values for one held-out fact."""
    labels = [normalize_answer(c) == row['object_key'] for c in candidates]
    attempts = []
    for i, phrase in enumerate(row['phrases'][:3]):
        h, _ = encoder.candidates(phrase['query'], candidates, layers=[layer], likelihood=False)
        scores = (h[:, 0] @ weight + bias).tolist()
        attempts.append(dict(template_index=i, query=phrase['query'], scores=scores, K=knowledge_score(scores, labels)))
    assert len(attempts) == 3
    return dict(fact_id=row['fact_id'], dataset=row['dataset'], attempts=attempts, mean_prompt_K=mean(a['K'] for a in attempts))


def evaluate_recall_fact(encoder, row):
    """Return full-pool average-NLL Top1 correctness for each of three fixed prompts."""
    candidates = row['candidates']
    labels = [normalize_source(c) == normalize_source(row['gold']['text']) for c in candidates]
    assert any(labels) and not all(labels)
    attempts = []
    for i, phrase in enumerate(row['phrases'][:3]):
        _, nll = encoder.candidates(phrase['query'], candidates, layers=[])
        winner = min(range(len(nll)), key=nll.__getitem__)
        attempts.append(dict(template_index=i, query=phrase['query'], candidate_avg_nll=nll, rank1_index=winner, correct=labels[winner]))
    assert len(attempts) == 3
    return dict(id=row['id'], attempts=attempts, mean_prompt_top1=mean(a['correct'] for a in attempts))


def smoke_pipeline(encoder, data, dest, signature):
    """Exercise real GPU encoding, training selection, fitting, held-out scoring and disk resume."""
    import numpy as np
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    ordered = sorted(data['train'], key=lambda r: -(r['cooccurrence_document_count'] or 0))
    examples = [(r['phrases'][ti]['query'], r['gold']['text']) for r in ordered[:2] for ti in range(3)]
    audit = audit_encoder(encoder, examples)
    eligible, examined = [], 0
    for row in ordered[:512]:
        candidates = data['pools'][row['dataset']][row['relation']]
        _, nll = encoder.candidates(row['query'], candidates, layers=[])
        pair = select_training_pair(row, candidates, nll)
        examined += 1
        if pair:
            eligible.append((row, pair))
        if len(eligible) == 8:
            break
    assert len(eligible) >= 2, 'Insufficient Top1-correct facts even for the smoke probe'
    examples = [(r['query'], a) for r, p in eligible for a in (p['positive'], p['negative'])]
    features, _ = encoder.encode(examples, likelihood=False)
    chunks, labels = [features], np.tile([1, 0], len(eligible))
    weights, biases, grid = fit_probe_grid(chunks, labels, [0.1], dest / 'grid.npz')
    index, scores = validate_probe_grid(encoder, data['validation'][:3], data['pools'], weights, biases, [0.1],
                                        dest, dict(signature, smoke=True))
    layer = grid[index]['layer']
    probe_path = dest / 'probe.npz'
    np.savez(probe_path, weight=weights[index], bias=biases[index], layer=layer)
    loaded = np.load(probe_path)
    assert np.array_equal(loaded['weight'], weights[index]) and float(loaded['bias']) == biases[index]
    outputs = []
    for dataset in data['recall']:
        fact = next(r for r in data['test'] if r['dataset'] == dataset)
        prediction = evaluate_probe_fact(encoder, fact, data['pools'][dataset][fact['relation']], layer, loaded['weight'], float(loaded['bias']))
        path = dest / (dataset + '_resume.json')
        bound = dict(signature, stage='smoke-resume', fact_sha256=object_hash(fact))
        first = cached_result(path, bound, lambda: prediction)

        def forbidden_recompute():
            """Fail if a supposedly resumed checkpoint unexpectedly recomputes inference."""
            raise AssertionError('Checkpoint resume attempted inference')

        assert cached_result(path, bound, forbidden_recompute) == first
        recall = evaluate_recall_fact(encoder, data['recall'][dataset][0])
        outputs.append(dict(probe=prediction, recall=recall))
    save_json(dest / 'outputs.json', outputs)
    return dict(passed=True, signature=signature, native_audit=audit, selection_examined=examined,
                selected_pairs=len(eligible), gpu=torch.cuda.get_device_name(),
                output_sha256=file_hash(dest / 'outputs.json'), probe_sha256=file_hash(probe_path),
                checks=['native full-model FP32 reference', 'Top1 selection/hard negative', 'all-layer logistic fit',
                        'validation selection', 'three-prompt test K and recall Top1', 'probe save/load', 'exact cached resume'])
