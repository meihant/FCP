"""Portable configuration and immutable inputs for golden-evidence FActScore."""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(REPOSITORY))
CONFIG = {}
MODELS = []
OUT = RESOURCES = EXTRACTOR = ANNOTATOR = NER = SCORER = None
GENERATION = dict(prompt_mode='golden-evidence-completion', max_new_tokens=128,
                  decoding_strategy='greedy', repetition_penalty=1.1,
                  no_repeat_ngram_size=0, batch_size=128, seed=42)
SCORING = dict(afg='allenai/OLMo-2-1124-7B-SFT', afv='google/gemma-3-4b-it',
               gamma=10, abstain_detection_type='generic')


def sha(path):
    """Return the SHA256 of a local file without loading it into memory."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    """Read a UTF-8 JSON artifact."""
    return json.loads(Path(path).read_text())


def save(path, value):
    """Atomically save a JSON artifact, rejecting nonfinite numbers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def configure(path):
    """Bind a stage to explicit local paths and the fixed 500-topic protocol."""
    global CONFIG, MODELS, OUT, RESOURCES, EXTRACTOR, ANNOTATOR, NER, SCORER
    CONFIG = read(Path(path).resolve())
    assert CONFIG['generation'] == GENERATION, 'Generation settings differ from the FActScore protocol'
    is_npm = CONFIG['scoring'].get('is_npm')
    if not isinstance(is_npm, bool):
        raise ValueError('scoring.is_npm must be a JSON boolean')
    assert CONFIG['scoring'] == dict(SCORING, is_npm=is_npm), 'Unexpected FActScore scoring settings'
    assert CONFIG['topics'] == 'official_all_500' and CONFIG['frequency_filter'] is None
    MODELS = CONFIG['models']
    assert MODELS and len({m['name'] for m in MODELS}) == len(MODELS)
    for m in MODELS:
        assert m['method'] in ('vanilla', 'fcp', 'kllm', 'colmlm')
        assert isinstance(m.get('retrieval_only', False), bool)
        assert not m.get('retrieval_only', False) or m['method'] == 'colmlm'
        assert m['input_mode'] in ('native', 'random_chatml', 'raw', 'guided_triples')
        assert m['input_mode'] != 'random_chatml' or m['method'] == 'fcp'
        assert m['input_mode'] not in ('raw', 'guided_triples') or m['method'] in ('vanilla', 'fcp')
        assert m['name'] and Path(m['name']).name == m['name'] and m['name'] not in ('.', '..')
        assert Path(m['path']).is_absolute()
    for key in ('output', 'resources', 'scorer', 'extractor'):
        assert Path(CONFIG[key]).is_absolute(), key
    assert CONFIG.get('extraction_mode', 'biography') in ('biography', 'query_guided')
    assert not any(m['input_mode'] == 'guided_triples' for m in MODELS) or CONFIG.get('extraction_mode') == 'query_guided'
    OUT, RESOURCES, SCORER, EXTRACTOR = [Path(CONFIG[k]) for k in ('output', 'resources', 'scorer', 'extractor')]
    assert OUT != REPOSITORY and not OUT.is_relative_to(REPOSITORY), 'Keep results outside the checkout'
    ANNOTATOR = Path(CONFIG['annotator']) if CONFIG.get('annotator') else None
    NER = Path(CONFIG['ner']) if CONFIG.get('ner') else None
    os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')


def code_identity():
    """Hash the experiment and all shared Python/config dependencies."""
    files = []
    for folder in ('experiments/factscore', 'eval', 'baseline', 'train', 'triples_extraction_pipeline'):
        files.extend(p for p in (REPOSITORY / folder).rglob('*') if p.is_file()
                     and p.suffix in ('.py', '.json', '.patch') and '__pycache__' not in p.parts)
    return {str(p.relative_to(REPOSITORY)): sha(p) for p in sorted(files)}


def directory_files(root):
    """Collect local model assets, excluding caches and version-control metadata."""
    root = Path(root)
    assert root.is_dir(), root
    return [p for p in root.rglob('*') if p.is_file()
            and not any(part.startswith('.') or part == '__pycache__' for part in p.relative_to(root).parts)]


def pin():
    """Pin local resources, shared code and exact model files before execution."""
    assert not (OUT / 'RUN_LOCK.json').exists(), 'Cannot repin an existing run'
    assert not OUT.exists() or not any(OUT.iterdir()), 'Use an empty output directory'
    from setup_scorer import verify_scorer
    verify_scorer(SCORER)
    files = []
    for m in MODELS:
        root = Path(m['path'])
        assert (root / 'config.json').exists() and (root / 'tokenizer.json').exists()
        assert list(root.glob('*.safetensors')), root
        files.extend(directory_files(root))
    files.extend(directory_files(EXTRACTOR))
    for path in CONFIG.get('evidence_tokenizers', []):
        files.extend(p for p in directory_files(path) if p.suffix != '.safetensors')
    if ANNOTATOR:
        files.extend(directory_files(ANNOTATOR))
    if NER:
        files.append(NER)
    if any(m['method'] == 'colmlm' for m in MODELS):
        vendor = Path(CONFIG['colmlm_vendor_src'])
        assert (vendor / 'lmlm').is_dir()
        files.extend(p for p in directory_files(vendor) if p.suffix == '.py')
    if any(m['input_mode'] == 'random_chatml' for m in MODELS):
        files.append(Path(CONFIG['donor_pool']))
    assets = read(RESOURCES / 'ASSETS_READY.json')
    assert assets['passed'] and assets['revisions'] == CONFIG['scorer_model_revisions']
    files.extend(directory_files(RESOURCES / 'eval_data'))
    files.extend(directory_files(RESOURCES / 'eval_data/demos'))
    files.extend(directory_files(RESOURCES / 'models'))
    files.extend(RESOURCES / n for n in ('topics.txt', 'ASSETS_READY.json', 'DATA_READY.json', 'TOPIC_RESOLUTION.json'))
    imported = CONFIG.get('prepared_inputs')
    if imported:
        files.extend(Path(imported) / n for n in ('evidence.json', 'raw_evidence.json', 'INPUTS_READY.json', 'EVIDENCE_READY.json'))
    save(OUT / 'RUN_LOCK.json', dict(config=CONFIG, code=code_identity(),
         files={str(p): sha(p) for p in sorted(set(files))}))


def verify_lock():
    """Reject mutated configuration, code, scorer or pinned data/model assets."""
    from setup_scorer import verify_scorer
    verify_scorer(SCORER)
    lock = read(OUT / 'RUN_LOCK.json')
    assert lock['config'] == CONFIG and lock['code'] == code_identity(), 'Changed config/source'
    for path, digest in lock['files'].items():
        assert sha(path) == digest, ('Changed asset', path)


def verify_inputs():
    """Require all 500 topics in official order with unmodified evidence."""
    receipt = read(OUT / 'INPUTS_READY.json')
    assert receipt['passed'] and receipt['n'] == 500
    assert receipt['data_sha256'] == sha(OUT / 'evidence.json')
    rows = read(OUT / 'evidence.json')
    assert [r['topic'] for r in rows] == (RESOURCES / 'topics.txt').read_text().splitlines()
    assert [r['source_id'] for r in rows] == [str(i) for i in range(500)]
    assert all(r['context'] and r['context_sha256'] == hashlib.sha256(r['context'].encode()).hexdigest()
               and r['completion'] == f"{r['topic']} is" for r in rows)
    if any(m['input_mode'] == 'guided_triples' for m in MODELS):
        assert receipt.get('extraction_mode') == 'query_guided', 'Expected newly prepared query-guided triples'
        extraction = read(OUT / 'QUERY_EXTRACTION_READY.json')
        assert extraction['passed'] and extraction['n'] == 500
        assert extraction['raw_sha256'] == sha(OUT / 'raw_evidence.json')
        assert extraction['extracted_sha256'] == sha(OUT / 'extracted_evidence.json')
        assert extraction['attempts_sha256'] == sha(OUT / 'extractions.json')
        extracted = read(OUT / 'extracted_evidence.json')
        assert [(r['source_id'], r['context'], r['completion'], r['triples']) for r in rows] == [
            (r['source_id'], r['context'], r['completion'], r['triples']) for r in extracted]
    return rows
