"""One immutable protocol for all four document-restored 360M baselines."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WORK = Path(os.environ.get('FCP_WORK_DIR', Path.cwd()/'fcp-work'))
ROOT = Path(os.environ.get('DOC8K_ROOT', WORK/'data'))
CHECKPOINTS = Path(os.environ.get('FCP_CHECKPOINT_ROOT', WORK/'checkpoints'))
VENDOR = HERE/'vendor/colmlm/src'
RUNTIME = json.loads(Path(os.environ['FCP_RUNTIME_CONFIG']).read_text()) if os.environ.get('FCP_RUNTIME_CONFIG') else None
METHODS = ('vanilla', 'fcp', 'colmlm', 'kllm')
WINDOW = 8192
WORLD = 8
ARCHIVE = 'meihant/AnonymousModel-mht'
REVISION = 'ae5dbe2dcc94cb47573e7ea47f2ba18e778a0faa'
RAW_REVISION = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
C = dict(model='SmolLM2-360M', initialization='random', seed=42,
         window=WINDOW, world_size=WORLD, global_batch=128,
         per_device_batch=2, gradient_accumulation=8,
         learning_rate=5e-4, warmup_steps=2000,
         scheduler='constant_with_warmup', adam_betas=[.9, .95],
         adam_epsilon=1e-8, weight_decay=.01, max_grad_norm=1.,
         parameter_dtype='bfloat16', adam_moment_dtype='bfloat16',
         target_source_tokens=20_000_000_000, save_steps=1000,
         packing='best-fit decreasing within 1000 restored-document buffers; seeded document and output-pack shuffle',
         endings='literal special <end> only at verified original-document end',
         splitting='same chunk-boundary algorithm per representation at 8192 total tokens',
         triples='ordered concatenation without deduplication; chunk-local on splits',
         attention='independent document fragments; reset positions; padding-free',
         shared_hyperparameters=True)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(b)
    return h.hexdigest()

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
    temp.replace(path)

def read(path):
    return json.loads(Path(path).read_text())

def signature():
    if RUNTIME:return RUNTIME['training_code']
    paths=list(HERE.rglob('*.py'))+list(VENDOR.rglob('*.yaml'))
    paths=[p for p in paths if 'legacy' not in p.relative_to(HERE).parts]
    return {str(p.relative_to(PROJECT)):sha(p) for p in sorted(paths)}

def data_signature():
    if RUNTIME:return RUNTIME['data_code']
    paths=[HERE/name for name in ['config.py','restore.py','prepare.py','protocol.py','special_tokens.py','fcp_format.py']]
    paths += [VENDOR/'lmlm/colmlm/tokenizer_utils.py']
    return {str(p.relative_to(PROJECT)):sha(p) for p in sorted(paths)}

def tokenizer_identity():
    if RUNTIME:
        identity=RUNTIME['tokenizer_identity']
        assert all(sha(ROOT/'tokenizer'/n)==h for n,h in identity['files'].items())
        return identity
    return dict(files={name:sha(ROOT/'tokenizer'/name) for name in
                      ['tokenizer.json','tokenizer_config.json']},
                native_sha256=sha(ROOT/'native/tokenizer.json'),window=WINDOW,
                reusable_model_sizes=['135M','360M','1.7B'])
