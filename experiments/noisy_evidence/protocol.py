"""Configuration, immutable artifacts and matched noisy-evidence inputs."""
import hashlib
import json
import os
import sys
from pathlib import Path
REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
DATASETS = ('nq', 'hotpotqa')
KS = (0, 5, 10, 15, 20)
METHODS = ('vanilla', 'fcp')
WINDOW = 8192
BUDGET = 32
OUTPUT = None
CONFIG_FILE = None

def configure(path):
    """Bind one stage process to its explicit config and output directory."""
    global CONFIG_FILE, OUTPUT
    CONFIG_FILE = Path(path).resolve()
    config = read_json(CONFIG_FILE)
    OUTPUT = Path(config['out']).expanduser().resolve()
    assert OUTPUT != REPOSITORY

def verify_config():
    """Reject changed protocol, source files, data or an output directory bound to another run."""
    config = read_json(CONFIG_FILE)
    assert tuple(config['datasets']) == DATASETS and tuple(config['ks']) == KS
    assert tuple(config['methods']) == METHODS
    assert config['window'] == WINDOW and config['max_new_tokens'] == BUDGET
    assert config['zero_shot'] and config['greedy'] and config['use_cache']
    assert config['candidate_k'] == 100 and config['passage_tokens'] == 100
    assert config['metric'] == 'number-aware normalized answer/alias containment'
    assert config['files'], 'Pin source files in the config before running'
    assert all((config['model_hashes'].get(m) for m in METHODS))
    assert config['extractor_hashes'] and config['reranker_content_hashes']
    required = list((REPOSITORY / 'experiments/noisy_evidence').glob('*.py'))
    required += list((REPOSITORY / 'eval').rglob('*.py'))
    assert all((str(p) in config['files'] for p in required)), 'Incomplete source binding'
    for filename, expected in config['files'].items():
        assert file_hash(filename) == expected, ('Changed pinned file', filename)
    binding = OUTPUT / 'CONFIG_BINDING.json'
    identity = dict(config_sha256=file_hash(CONFIG_FILE))
    if binding.exists():
        assert read_json(binding) == identity, 'Output directory belongs to a different config'
    else:
        write_json(binding, identity)
    ready = OUTPUT / 'INPUTS_READY.json'
    if ready.exists():
        receipt = read_json(ready)
        assert receipt['passed'] and receipt['plan_sha256'] == file_hash(CONFIG_FILE)
        for dataset, expected in receipt['runtime_hashes'].items():
            assert file_hash(OUTPUT / dataset / 'data.json') == expected
    return config

def require_stage(name):
    """Require a completed upstream stage from this exact configuration."""
    receipt = read_json(OUTPUT / name)
    assert receipt['passed'] and receipt['plan_sha256'] == file_hash(CONFIG_FILE)
    return receipt

def read_json(p):
    """Load a UTF-8 JSON artifact from disk."""
    return json.loads(Path(p).read_text())

def file_hash(p):
    """Hash a file incrementally with SHA256."""
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()

def object_hash(x):
    """Hash canonical JSON without changing string contents."""
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

def write_json(p, x):
    """Atomically publish a JSON artifact after creating its parent directory."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + '.' + str(os.getpid()) + '.tmp')
    t.write_text(json.dumps(x, ensure_ascii=False, indent=2) + '\n')
    t.replace(p)

def append_evidence(golden, hits, k):
    """Append the ranked prefix after unmodified golden evidence; K=0 is the control."""
    assert k in KS and len(hits) >= k
    return golden if k == 0 else golden + '\n\n' + '\n\n'.join((h['text'] for h in hits[:k]))

def make_variant(row, hits, k):
    """Preserve question, completion and labels while identifying one evidence variant."""
    return dict(row, context=append_evidence(row['context'], hits, k), source_id=row['source_id'] + '::wiki' + str(k), original_source_id=row['source_id'], wiki_k=k)

def deduplicate_passages(hits):
    """Keep the first occurrence of each exact passage text, without label filtering."""
    seen = set()
    out = []
    for h in hits:
        if h['text'] not in seen:
            out.append(h)
            seen.add(h['text'])
    return out

def prepare_prompt(method, row, tok):
    """Build the shared method prompt and apply the full-raw overflow fallback."""
    from eval.share import build_generation_prompt
    r = dict(row, input_overflow_fallback=False)
    text = build_generation_prompt(method, r)
    ids = tok.encode(text, add_special_tokens=True)
    if method == 'fcp' and len(ids) > WINDOW - BUDGET:
        r.update(fallback_to_raw=True, input_overflow_fallback=True)
        text = build_generation_prompt(method, r, force_raw=True)
        ids = tok.encode(text, add_special_tokens=True)
    r.update(ids=ids, prompt_sha256=hashlib.sha256(text.encode()).hexdigest())
    return r

def validate_outputs(outputs, eos):
    """Reject incomplete, over-budget or inconsistent EOS generation records."""
    for p in outputs:
        ids = p['generated_token_ids']
        assert 0 < len(ids) <= BUDGET
        if p['stop'] == 'eos':
            assert ids[-1] in eos and (not any((t in eos for t in ids[:-1])))
        else:
            assert p['stop'] == 'max_new_tokens' and len(ids) == BUDGET and (not any((t in eos for t in ids)))

def pin_config(path):
    """Hash local code/model assets into a config before its first execution."""
    config = read_json(path)
    assert not (Path(config['out']) / 'CONFIG_BINDING.json').exists(), 'Cannot repin a started run'
    files = dict(config.get('files', {}))
    for folder in ('eval', 'experiments/noisy_evidence', 'triples_extraction_pipeline', 'train'):
        for source in (REPOSITORY / folder).rglob('*'):
            if not source.is_file() or source.suffix not in ('.py', '.json', '.txt', '.jinja'):
                continue
            files[str(source)] = file_hash(source)
    config['files'] = files
    for method in METHODS:
        config['model_hashes'][method] = hash_model_directory(config['models'][method])
    config['extractor_hashes'] = hash_model_directory(config['extractor'])
    config['reranker_content_hashes'] = {str(Path(config['reranker']) / name): digest for name, digest in hash_model_directory(config['reranker']).items()}
    write_json(path, config)

def hash_model_directory(path):
    """Require real local weights and tokenizer/config before hashing checkpoint files."""
    root = Path(path)
    assert (root / 'config.json').is_file() and (root / 'tokenizer.json').is_file(), root
    weights = list(root.glob('*.safetensors'))
    assert weights and all((p.stat().st_size > 0 for p in weights)), ('Missing weights', root)
    return {p.name: file_hash(p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix in ('.json', '.safetensors', '.model', '.jinja', '.txt')}

def common_cohort(source, lengths):
    """Return one ordered population satisfying both method windows at every K."""
    good, excluded = ([], [])
    for row in source:
        bad = {method: {str(k): lengths[method][row['source_id']][str(k)] for k in KS if not 0 < lengths[method][row['source_id']][str(k)] <= WINDOW - BUDGET} for method in METHODS}
        if any(bad.values()):
            excluded.append(dict(source_id=row['source_id'], overflow=bad))
        else:
            good.append(row['source_id'])
    assert good, 'No common eligible questions'
    return (good, excluded)
