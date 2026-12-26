"""Complete FCP corpus download, document restoration, tokenization and 8k packing."""
import hashlib
import json
import os
from pathlib import Path
import random
import difflib
import re
from bisect import bisect_left, insort
from collections import deque
import argparse
import concurrent.futures
import time
import urllib.request
import bisect
import contextlib
import gzip
import itertools
import pickle
import sys
import subprocess
import shutil
import multiprocessing
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
if str(HERE) in sys.path:
    sys.path.remove(str(HERE))
sys.path.insert(0, str(PROJECT))
WORK = Path(os.environ.get('FCP_WORK_DIR', Path.cwd() / 'fcp-work'))
ROOT = Path(os.environ.get('DOC8K_ROOT', WORK / 'data'))
CHECKPOINTS = Path(os.environ.get('FCP_CHECKPOINT_ROOT', WORK / 'checkpoints'))
COLMLM_REPOSITORY = 'https://github.com/lil-lab/Co-LMLM.git'
COLMLM_REVISION = '5c69b338c8259bd35db6f58397406aa74e0beba1'

def verify_colmlm_without_git(source):
    """Check the revision and tracked source files in a container without Git.

    Input: the pinned checkout's src directory. Raise on a mismatch.
    """
    from dulwich.object_store import iter_tree_contents
    from dulwich.objects import Blob
    from dulwich.repo import Repo

    with Repo(str(source.parent)) as repo:
        head = repo.head()
        if head.decode() != COLMLM_REVISION:
            raise ValueError('Use the pinned Co-LMLM revision: ' + COLMLM_REVISION)
        _, tree = repo[repo[head].tree][b'src']
        for entry in iter_tree_contents(repo.object_store, tree):
            path = source / os.fsdecode(entry.path)
            if (path.is_symlink() or not path.is_file()
                    or bool(path.stat().st_mode & 0o100) != bool(entry.mode & 0o100)
                    or Blob.from_string(path.read_bytes()).id != entry.sha):
                raise ValueError(f'Modified Co-LMLM source: {path}')


def resolve_colmlm_source(source=None, verify=True):
    """Resolve the immutable upstream dependency without copying it into FCP.

    Inputs: optional source directory; verify controls Git identity checks.
    Outputs: absolute upstream src path; raises on missing or modified code.
    """
    work = Path(os.environ.get('FCP_WORK_DIR', Path.cwd() / 'fcp-work'))
    source = Path(source or os.environ.get('FCP_COLMLM_SRC', work / 'dependencies/Co-LMLM/src')).resolve()
    if verify:
        if shutil.which('git') is None:
            verify_colmlm_without_git(source)
        else:
            root = source.parent
            revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
            if revision != COLMLM_REVISION:
                raise ValueError('Use the pinned Co-LMLM revision: ' + COLMLM_REVISION)
            subprocess.run(['git', '-C', str(root), 'diff', '--exit-code', COLMLM_REVISION, '--', 'src'], check=True, stdout=subprocess.DEVNULL)
        if not (source / 'lmlm/colmlm/trainer.py').is_file():
            raise FileNotFoundError(source)
    return source
VENDOR = resolve_colmlm_source(verify=False)
RUNTIME = json.loads(Path(os.environ['FCP_RUNTIME_CONFIG']).read_text()) if os.environ.get('FCP_RUNTIME_CONFIG') else None
METHODS = ('fcp',)
FCP_SPECIAL_TOKENS = ('[Start]', '[Mid-SR]', '[Mid-RO]', '[End]')
WINDOW = 8192
WORLD = 4
ARCHIVE = 'meihant/AnonymousModel-mht'
REVISION = 'ae5dbe2dcc94cb47573e7ea47f2ba18e778a0faa'
RAW_REVISION = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
C = dict(model='SmolLM2-360M', initialization='random', seed=42, window=WINDOW, world_size=WORLD, global_batch=128, per_device_batch=32, gradient_accumulation=1, learning_rate=0.0005, warmup_steps=1000, scheduler='constant_with_warmup', adam_betas=[0.9, 0.95], adam_epsilon=1e-08, weight_decay=0.01, max_grad_norm=1.0, parameter_dtype='bfloat16', adam_moment_dtype='bfloat16', target_source_tokens=20000000000, save_steps=1000, packing='best-fit decreasing within 1000 restored-document buffers; seeded document and output-pack shuffle', endings='literal special <end> only at verified original-document end', splitting='same chunk-boundary algorithm per representation at 8192 total tokens', triples='ordered concatenation without deduplication; chunk-local on splits', attention='independent document fragments; reset positions; padding-free', shared_hyperparameters=True)

def hash_file(path):
    """Hash file.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()

def write_json(path, value):
    """Write json.

Inputs: path, value
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
    temp.replace(path)

def read_json(path):
    """Read json.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    return json.loads(Path(path).read_text())

def get_training_code_identity():
    """Identify FCP training code and explicitly configured extensions.

    Inputs: optional pinned runtime or caller-provided extra code paths.
    Outputs: repository-relative paths mapped to SHA-256 hashes.
    """
    if RUNTIME:
        return RUNTIME['training_code']
    paths = list(HERE.glob('*.py')) + [PROJECT / 'train/requirements.txt',
                                      PROJECT / 'requirement_train.txt']
    paths += [PROJECT / name for name in json.loads(os.environ.get('FCP_EXTRA_CODE_PATHS', '[]'))]
    for path in paths:
        if not path.resolve().is_relative_to(PROJECT.resolve()):
            raise ValueError('Configured code paths must remain within the repository')
    return {str(path.relative_to(PROJECT)): hash_file(path) for path in sorted(set(paths))}

def get_preprocessing_code_identity():
    """Identify the corpus implementation. Inputs: runtime/configured extensions. Outputs: immutable file hashes."""
    return RUNTIME['data_code'] if RUNTIME else get_training_code_identity()

def get_tokenizer_identity():
    """Get tokenizer identity.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Return the computed result; invalid inputs raise an exception."""
    if RUNTIME:
        identity = RUNTIME['tokenizer_identity']
        assert all((hash_file(ROOT / 'tokenizer' / n) == h for n, h in identity['files'].items()))
        return identity
    protocol = read_json(ROOT / 'protocol.json') if (ROOT / 'protocol.json').exists() else {}
    if 'tokenizer' in protocol:
        identity = protocol['tokenizer']
        assert all(hash_file(ROOT / 'tokenizer' / name) == digest for name, digest in identity['files'].items())
        counter = identity.get('source_counter_sha256', identity.get('native_sha256'))
        assert counter == hash_file(ROOT / 'native/tokenizer.json')
        return identity
    return dict(files={name: hash_file(ROOT / 'tokenizer' / name) for name in ['tokenizer.json', 'tokenizer_config.json']}, native_sha256=hash_file(ROOT / 'native/tokenizer.json'), window=WINDOW, reusable_model_sizes=['135M', '360M', '1.7B'])
DEFAULT_HYPERPARAMETERS = dict(C)

def configure_training_paths():
    """Bind paths after CLI parsing; spawned workers inherit the same environment.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    global ROOT, CHECKPOINTS, WORK, RUNTIME, WORLD
    WORK = Path(os.environ.get('FCP_WORK_DIR', Path.cwd() / 'fcp-work'))
    ROOT = Path(os.environ.get('DOC8K_ROOT', WORK / 'data'))
    CHECKPOINTS = Path(os.environ.get('FCP_CHECKPOINT_ROOT', WORK / 'checkpoints'))
    RUNTIME = read_json(os.environ['FCP_RUNTIME_CONFIG']) if os.environ.get('FCP_RUNTIME_CONFIG') else None
    C.clear()
    C.update(DEFAULT_HYPERPARAMETERS)
    if (ROOT / 'protocol.json').exists():
        protocol = read_json(ROOT / 'protocol.json')
        C.update({key: protocol[key] for key in DEFAULT_HYPERPARAMETERS if key in protocol})
    if RUNTIME:
        C.update(RUNTIME['hyperparameters'])
    WORLD = C['world_size']
    if C['global_batch'] != WORLD * C['per_device_batch'] * C['gradient_accumulation']:
        raise ValueError('Global batch must equal GPUs times per-device batch times accumulation')
    resolve_colmlm_source(VENDOR)
    configure_import_paths()
CHATML_TEMPLATE = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

def strip_whitespace(text):
    """Strip whitespace.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    return re.sub('\\s+', '', text)

def match_source_prefix(source, raw):
    """Exact non-whitespace alignment, including split UTF-8 replacement bytes.

Inputs: source, raw
Outputs: Return the computed result; invalid inputs raise an exception.

Exact non-whitespace alignment, including split UTF-8 replacement bytes.

Replacement characters can only consume non-ASCII raw characters, never
arbitrary words. Full-document verification below also checks edit spans."""
    if raw.startswith(source):
        return len(source)
    if '�' not in source:
        return None
    pieces = re.split('�+', source)
    pattern = re.escape(pieces[0])
    for i, piece in enumerate(pieces[1:], 1):
        wildcard = '[^\\x00-\\x7f]' if i == len(pieces) - 1 and (not piece) else '[^\\x00-\\x7f]{0,4}'
        pattern += wildcard + re.escape(piece)
    m = re.match(pattern, raw)
    return m.end() if m else None

def map_normalized_boundaries(source, target):
    """Map every normalized source boundary; reject semantic/fuzzy repairs.

Inputs: source, target
Outputs: Return the computed result; invalid inputs raise an exception."""
    if source == target:
        return list(range(len(source) + 1))
    result = [None] * (len(source) + 1)
    for tag, a, b, c, d in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
        if tag != 'equal':
            assert tag in ('replace', 'delete') and source[a:b] and (set(source[a:b]) == {'�'}), (tag, source[a:b], target[c:d])
            assert d - c <= 4 and all((ord(x) > 127 for x in target[c:d])), (source[a:b], target[c:d])
        for i in range(a, b + 1):
            result[i] = c + ((i - a) * (d - c) // (b - a) if b > a else 0)
    assert all((x is not None for x in result)) and result[-1] == len(target)
    return result

def locate_source_span(source, raw, offset=0):
    """Verify every retained character; allow only raw deletions and UTF-8 repairs.

Inputs: source, raw, offset
Outputs: Return the computed result; invalid inputs raise an exception.

Verify every retained character; allow only raw deletions and UTF-8 repairs.

Try repeated anchors in order, validating the ENTIRE candidate interval.
A short suffix can occur earlier in the same document: that occurrence is
not an endpoint unless all source text aligns without word substitutions."""
    where = raw.find(source, offset)
    if where >= 0:
        return (where, where + len(source), [(where, where + len(source))])
    end = match_source_prefix(source, raw[offset:])
    if end is not None:
        return (offset, offset + end, [(offset, offset + end)])
    core = source.strip('�')
    if len(core) < 64:
        return None
    anchor = core[:16]
    candidates = []
    if offset < len(raw) and raw[offset] == core[0]:
        candidates.append((offset, 1))
    start = raw.find(anchor, offset)
    while start >= 0 and len(candidates) < 33:
        candidates.append((start, len(anchor)))
        start = raw.find(anchor, start + 1)
    for start, anchored in candidates:
        end = start + anchored
        for character in core[anchored:]:
            position = raw.find(character, end)
            if position < 0:
                end = None
                break
            end = position + 1
        if end is None:
            return None
        if source.endswith('�') and end < len(raw) and (ord(raw[end]) > 127):
            end += 1
        target = raw[start:end]
        ranges = []
        valid = True
        for tag, a, b, c, d in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
            if tag == 'insert':
                continue
            if tag != 'equal':
                if not (tag in ('replace', 'delete') and source[a:b] and (set(source[a:b]) == {'�'}) and (d - c <= 4) and all((ord(x) > 127 for x in target[c:d]))):
                    valid = False
                    break
            if d > c:
                if ranges and ranges[-1][1] == start + c:
                    ranges[-1] = (ranges[-1][0], start + d)
                else:
                    ranges.append((start + c, start + d))
        if valid and ranges:
            selected = ''.join((raw[a:b] for a, b in ranges))
            map_normalized_boundaries(source, selected)
            return (start, end, ranges)
    return None

def map_character_boundaries(text):
    """Non-whitespace boundary -> raw character boundary; separators stay left.

Inputs: text
Outputs: Return the computed result; invalid inputs raise an exception."""
    positions = [i for i, x in enumerate(text) if not x.isspace()]
    return [0] + [positions[i] for i in range(1, len(positions))] + [len(text)] if positions else [0]

def transfer_annotation_spans(source, target, spans):
    """Transfer annotation spans.

Inputs: source, target, spans
Outputs: Return the computed result; invalid inputs raise an exception."""
    mapping = map_normalized_boundaries(strip_whitespace(source), strip_whitespace(target))
    boundaries = map_character_boundaries(target)
    out = []
    for a, b, replacement in spans:
        lo, hi = (len(strip_whitespace(source[:a])), len(strip_whitespace(source[:b])))
        start, end = (boundaries[mapping[lo]], boundaries[mapping[hi]])
        while start < end and target[start].isspace():
            start += 1
        while end > start and target[end - 1].isspace():
            end -= 1
        assert start < end, (a, b, replacement)
        out.append((start, end, replacement))
    return out

def split_aligned_document_chunks(units, encode_fragment, capacity=8192, document_end=True):
    """Split an original document only between aligned source and annotation chunks.

Inputs: units: ordered source chunks; encode_fragment: representation encoder; capacity: token budget; document_end: verified final boundary.
Outputs: Yield encoded fragment, its matching source chunks and whether it contains the real document end.

Keep source/triple units together and reuse each accepted encoding.

Never tokenize a completed fragment a second time just to emit it.
Oversized indivisible source units still stop instead of truncating facts."""
    current = []
    accepted = None
    for i, unit in enumerate(units):
        last = i == len(units) - 1 and document_end
        candidate = current + [unit]
        encoded = encode_fragment(candidate, last)
        if len(encoded['input_ids']) <= capacity:
            current, accepted = (candidate, encoded)
            continue
        if current:
            yield (accepted, current, False)
        current = [unit]
        accepted = encode_fragment(current, last)
        assert len(accepted['input_ids']) <= capacity, ('single annotation unit overflow; no safe triple split', unit['source_row'], len(accepted['input_ids']))
    if current:
        yield (accepted, current, document_end)

def pack_best_fit_decreasing(lengths, capacity=8192):
    """Pack fragment lengths into capacity-bounded best-fit-decreasing bins.

Inputs: lengths: serialized fragment token counts; capacity: maximum tokens per pack.
Outputs: List of bins containing every original fragment index exactly once."""
    bins, available, spaces = ([], [], {})
    for i in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        n = lengths[i]
        assert 1 < n <= capacity
        pos = bisect_left(available, n)
        if pos == len(available):
            target, space = ([], capacity)
            bins.append(target)
        else:
            space = available[pos]
            target = spaces[space].popleft()
            if not spaces[space]:
                del spaces[space]
                available.pop(pos)
        target.append(i)
        remaining = space - n
        if remaining:
            if remaining not in spaces:
                spaces[remaining] = deque()
                insort(available, remaining)
            spaces[remaining].append(target)
    return bins

def get_distributed_step_ranges(n, batch=128, world=None):
    """Get distributed step ranges.

Inputs: n, batch, world
Outputs: Return the computed result; invalid inputs raise an exception."""
    world = WORLD if world is None else world
    assert n >= world
    bounds = list(range(0, n, batch)) + [n]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < world:
        bounds[-2] -= world
    return list(zip(bounds, bounds[1:]))

def download_verified_file(url, path, digest=None):
    """Download verified file.

Inputs: url, path, digest
Outputs: Return the computed result; invalid inputs raise an exception."""
    path = Path(path)
    receipt = path.with_name(path.name + '.download.json')
    if path.exists() and receipt.exists():
        r = read_json(receipt)
        if r['url'] == url and r['bytes'] == path.stat().st_size and (not digest or r['sha256'] == digest):
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.download')
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as source, temp.open('wb') as out:
                while True:
                    block = source.read(8 * 1024 ** 2)
                    if not block:
                        break
                    out.write(block)
            actual = hash_file(temp)
            if digest and actual != digest:
                raise ValueError(('download checksum', path, actual, digest))
            temp.replace(path)
            write_json(receipt, dict(url=url, bytes=path.stat().st_size, sha256=actual))
            print('RESTORED', path, path.stat().st_size, flush=True)
            return path
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))

def download_archive_file(name, digest=None):
    """Download archive file.

Inputs: name, digest
Outputs: Return the computed result; invalid inputs raise an exception."""
    return download_verified_file(f'https://huggingface.co/{ARCHIVE}/resolve/{REVISION}/{name}', ROOT / 'archive' / name, digest)

def get_training_special_tokens():
    """List this workflow's required structural markers without importing other methods.

    Inputs: optional JSON marker list supplied by an external caller.
    Outputs: FCP's triple/chat/end markers by default, or the caller's independent marker set.
    """
    default = ['<end>', '<|im_start|>', '<|im_end|>'] + list(FCP_SPECIAL_TOKENS)
    tokens = json.loads(os.environ['FCP_STRUCTURAL_TOKENS']) if 'FCP_STRUCTURAL_TOKENS' in os.environ else default
    if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens) or '<end>' not in tokens:
        raise ValueError('Structural markers must be a JSON list of strings including <end>')
    return list(dict.fromkeys(tokens))


def validate_training_special_tokens(tokenizer):
    """Reject tokenizers that split or omit required structural markers.

    Inputs: loaded training tokenizer; it is never modified by validation.
    Outputs: marker-to-ID mapping; raise before preprocessing/training on invalid assets.
    """
    vocabulary = tokenizer.get_vocab()
    specials = set(tokenizer.all_special_tokens)
    identities = {}
    for marker in get_training_special_tokens():
        token_id = vocabulary.get(marker)
        if (token_id is None or marker not in specials
                or tokenizer.encode(marker, add_special_tokens=False) != [token_id]):
            raise ValueError(f'Training marker {marker!r} must be one registered special token; '
                             'build a new tokenizer and regenerate the corpus before training')
        identities[marker] = token_id
    if len(set(identities.values())) != len(identities):
        raise ValueError('Training structural markers must have distinct token IDs')
    return identities


def register_training_special_tokens(tokenizer):
    """Append missing structural tokens while preserving all existing token IDs.

    Inputs: native or previously expanded tokenizer to configure in memory.
    Outputs: validated marker-to-ID mapping; caller saves into a new corpus directory.
    """
    before = tokenizer.get_vocab()
    existing = list(getattr(tokenizer, 'additional_special_tokens', None) or tokenizer.all_special_tokens)
    tokens = list(dict.fromkeys(existing + get_training_special_tokens()))
    tokenizer.add_special_tokens({'additional_special_tokens': tokens})
    after = tokenizer.get_vocab()
    if any(after.get(token) != token_id for token, token_id in before.items()):
        raise ValueError('Registering training tokens must preserve existing vocabulary IDs')
    return validate_training_special_tokens(tokenizer)


def initialize_training_assets(tokenizer_model=None):
    """Initialize training assets.

Inputs: optional target tokenizer Hub ID or local directory; source counting remains SmolLM2.
Outputs: verified source manifests, target tokenizer, architecture and protocol files."""
    for name in ['FCP-20B/readable/manifest.json', 'FCP-20B/source2b/source_READY.json']:
        download_archive_file('datasets/' + name)
    native = ROOT / 'native'
    api = download_verified_file('https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-360M', ROOT / 'native_api.json')
    info = read_json(api)
    for entry in info['siblings']:
        name = entry['rfilename']
        if name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'added_tokens.json', 'vocab.json', 'merges.txt']:
            download_verified_file(f"https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/{info['sha']}/{name}", native / name)
    from transformers import AutoConfig, AutoTokenizer
    target = tokenizer_model or str(native)
    tok = AutoTokenizer.from_pretrained(target)
    base_tokenizer_sha256 = hashlib.sha256(tok.backend_tokenizer.to_str().encode()).hexdigest()
    register_training_special_tokens(tok)
    tok.eos_token = '<end>'
    if not tokenizer_model:
        tok.pad_token = '<|endoftext|>'
    elif tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.model_max_length = WINDOW
    tok.save_pretrained(ROOT / 'tokenizer')
    cfg = AutoConfig.from_pretrained(target).to_dict() if tokenizer_model else read_json(native / 'config.json')
    cfg.update(max_position_embeddings=WINDOW, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=False)
    write_json(ROOT / 'architecture/config.json', cfg)
    selected = dict(C)
    if tokenizer_model:
        selected['model'] = cfg.get('_name_or_path', tokenizer_model)
    compatible = ['135M', '360M', '1.7B'] if not tokenizer_model else [str(tokenizer_model)]
    identity = dict(files={name: hash_file(ROOT / 'tokenizer' / name) for name in ['tokenizer.json', 'tokenizer_config.json']},
                    source_counter_sha256=hash_file(native / 'tokenizer.json'), window=WINDOW,
                    reusable_models=compatible, base_tokenizer_sha256=base_tokenizer_sha256)
    write_json(ROOT / 'protocol.json', dict(selected, archive=ARCHIVE, revision=REVISION, native_revision=info['sha'], tokenizer=identity))
    C.update(selected)
    print('BOOTSTRAP_READY', flush=True)

def download_source_shard(index, methods=METHODS):
    """Download a verified FCP source shard and optional caller-owned annotations.

    Inputs: source shard index and selected representation name.
    Outputs: no return value; download only missing or unverified archive files.
    """
    manifest = read_json(ROOT / 'archive/datasets/FCP-20B/readable/manifest.json')
    item = next(record for record in manifest['files'] if record['path'] == f'data/train-{index:05d}.jsonl.gz')
    download_archive_file('datasets/FCP-20B/readable/' + item['path'], item['sha256'])
    for method in methods:
        adapter = load_preprocessing_adapter(method)
        if hasattr(adapter, 'download_source_annotations'):
            adapter.download_source_annotations(index)

def download_original_documents(max_index=None):
    """Recover only the raw parquet prefix covering the original 200k-row shards.

Inputs: max_index
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    import pyarrow.parquet as pq
    api = read_json(download_verified_file(f'https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/revision/{RAW_REVISION}', ROOT / 'raw_api.json'))
    names = [x['rfilename'] for x in api['siblings'] if x['rfilename'].startswith('data/') and x['rfilename'].endswith('.parquet')]
    names.sort(key=lambda s: [int(x) if x.isdigit() else x for x in re.split('(\\d+)', s)])
    budget = read_json(ROOT / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    last = max((s['shard'] for s in budget['shards'] if s['start_row'] < budget['rows'])) if max_index is None else max_index
    entries, offset = ([], 0)
    for name in names:
        path = download_verified_file(f'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{RAW_REVISION}/{name}', ROOT / 'raw' / name)
        n = pq.ParquetFile(path).metadata.num_rows
        entries.append(dict(path=str(path), start=offset, end=offset + n, sha256=read_json(path.with_name(path.name + '.download.json'))['sha256']))
        offset += n
        write_json(ROOT / 'raw_progress.json', dict(rows=offset, files=entries))
        if offset >= (last + 1) * 200000:
            break
    assert offset >= (last + 1) * 200000
    write_json(ROOT / 'raw_READY.json', dict(passed=True, rows=offset, files=entries, revision=RAW_REVISION))

def iter_json_lines(path):
    """Iter json lines.

Inputs: path
Outputs: Yield the processed records in source order."""
    with gzip.open(path, 'rt') as f:
        for line in f:
            yield json.loads(line)

def iter_source_rows(index, tok, methods=METHODS):
    """Iter source rows.

Inputs: index, tok, methods
Outputs: Yield the processed records in source order."""
    if len(methods) != 1:
        raise ValueError('Select exactly one input representation per task')
    yield from load_preprocessing_adapter(methods[0]).iter_source_chunks(index, tok)

def iter_original_documents(index):
    """Iter original documents.

Inputs: index
Outputs: Yield the processed records in source order."""
    import pyarrow.parquet as pq
    inventory = ROOT / 'raw_READY.json'
    if not inventory.exists():
        inventory = ROOT / 'raw_progress.json'
    spec = read_json(inventory)
    lo, hi = (index * 200000, (index + 1) * 200000)
    assert spec['rows'] >= hi
    for item in spec['files']:
        if item['end'] <= lo or item['start'] >= hi:
            continue
        pf = pq.ParquetFile(item['path'])
        offset = item['start']
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if offset + n > lo and offset < hi:
                tab = pf.read_row_group(rg, columns=['text', 'id'], use_threads=False)
                for j, row in enumerate(tab.slice(max(0, lo - offset), min(n, hi - offset) - max(0, lo - offset)).to_pylist(), max(lo, offset)):
                    if strip_whitespace(row['text']):
                        yield dict(doc_id=row['id'], raw_row=j, text=row['text'].strip(), normalized=strip_whitespace(row['text']))
            offset += n

def restore_original_documents(index, source, audit):
    """Align archived source chunks to verified original document intervals.

Inputs: index: source shard; source: ordered archived chunks; audit: mutable integrity counters.
Outputs: Yield original document metadata, matching chunks and verified document-end status.

Join only proven contiguous source intervals; never invent missing text.

Some archived extractions omitted a chunk or a document tail. Such selected
intervals retain their verified document identity but do not receive an end
token unless they actually reach the raw document's final character."""
    raw = iter(iter_original_documents(index))
    buffer = deque()
    pending = []
    start = cursor = 0
    combined = ''

    def fill():
        """Fill.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
        while len(buffer) < 64:
            r = next(raw, None)
            if r is None:
                break
            buffer.append(r)

    def interval():
        """Interval.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Return the computed result; invalid inputs raise an exception."""
        d = dict(buffer[0])
        bounds = map_character_boundaries(d['text'])
        d['text'] = ''.join((d['text'][bounds[a]:bounds[b]] for r in pending for a, b in r['_raw_ranges']))
        d['normalized'] = strip_whitespace(d['text'])
        d['original_start'] = start
        d['original_end'] = cursor
        map_normalized_boundaries(combined, d['normalized'])
        return d

    def locate(s, d, offset=0):
        """Locate.

Inputs: s, d, offset
Outputs: Return the computed result; invalid inputs raise an exception."""
        return locate_source_span(s, d['normalized'], offset)
    fill()
    for row in source:
        s = strip_whitespace(row['original'])
        pos = locate(s, buffer[0], cursor) if buffer else None
        if pos is None:
            candidates = [(i, locate(s, d)) for i, d in enumerate(buffer) if i > 0]
            candidates = [(i, p) for i, p in candidates if p is not None]
            assert candidates, ('unmapped source chunk', index, row['source_row'], s[:160])
            if pending:
                audit['incomplete_source_fragments'] += 1
                yield (interval(), pending, False)
                pending = []
                combined = ''
            chosen, pos = candidates[0]
            for _ in range(chosen):
                buffer.popleft()
            start = cursor = 0
        if pending and pos[0] != cursor:
            audit['incomplete_source_fragments'] += 1
            yield (interval(), pending, False)
            pending = []
            combined = ''
        if not pending:
            start = pos[0]
        row['_raw_ranges'] = pos[2]
        if len(pos[2]) > 1:
            audit['source_internal_gap_rows'] = audit.get('source_internal_gap_rows', 0) + 1
        pending.append(row)
        combined += s
        cursor = pos[1]
        if cursor == len(buffer[0]['normalized']):
            doc = interval()
            audit['complete_documents'] += int(start == 0)
            audit['verified_document_ends'] += 1
            yield (doc, pending, True)
            buffer.popleft()
            pending = []
            combined = ''
            start = cursor = 0
            fill()
    if pending:
        audit['budget_partial_documents'] += 1
        yield (interval(), pending, False)

def restore_chunk_text(doc, units):
    """Restore chunk text.

Inputs: doc, units
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    joined = ''.join((strip_whitespace(r['original']) for r in units))
    mapping = map_normalized_boundaries(joined, doc['normalized'])
    bounds = map_character_boundaries(doc['text'])
    offset = 0
    for r in units:
        end = offset + len(strip_whitespace(r['original']))
        r['text'] = doc['text'][bounds[mapping[offset]]:bounds[mapping[end]]]
        assert r['text'].strip(), ('empty restored chunk', r['source_row'])
        offset = end
    assert ''.join((r['text'] for r in units)) == doc['text']

class DocumentContentTokenizer:
    """Encode literal <end> text as ordinary tokens while retaining structural token IDs."""

    def __init__(self, tokenizer):
        """Configure content encoding. Inputs: shared tokenizer. Outputs: a transparent tokenizer wrapper."""
        object.__setattr__(self, '_original', tokenizer)
        object.__setattr__(self, '_end_id', tokenizer.convert_tokens_to_ids('<end>'))
        literal = tokenizer.encode('<', add_special_tokens=False) + tokenizer.encode('end>', add_special_tokens=False)
        if self._end_id in literal:
            raise ValueError('Literal document-end spelling must use ordinary tokens')
        object.__setattr__(self, '_literal_ids', literal)

    def __getattr__(self, name):
        """Preserve tokenizer metadata. Inputs: attribute name. Outputs: original attribute."""
        return getattr(self._original, name)

    def __setattr__(self, name, value):
        """Forward temporary tokenizer settings. Inputs: attribute/value. Outputs: updated original tokenizer."""
        setattr(self._original, name, value)

    def __call__(self, text, **kwargs):
        """Escape reserved endings before masks are built. Inputs: text or text batch. Outputs: aligned encodings."""
        if kwargs.get('return_tensors'):
            raise ValueError('Training preprocessing expects list encodings, not tensors')
        texts = text if isinstance(text, (list, tuple)) else [text]
        if all('<end>' not in value for value in texts):
            return self._original(text, **kwargs)
        settings = dict(kwargs)
        truncate = settings.pop('truncation', False)
        maximum = settings.pop('max_length', None)
        encoded = self._original(text, truncation=False, **settings)
        batched = isinstance(text, (list, tuple))
        count = len(text) if batched else 1
        result = {key: [] for key in encoded}
        for index in range(count):
            row = {key: value[index] if batched else value for key, value in encoded.items()}
            expanded = {key: [] for key in row}
            for position, token in enumerate(row['input_ids']):
                replacements = self._literal_ids if token == self._end_id else [token]
                for key, values in row.items():
                    if key == 'input_ids':
                        expanded[key].extend(replacements)
                    elif key == 'special_tokens_mask' and token == self._end_id:
                        expanded[key].extend([0] * len(replacements))
                    else:
                        expanded[key].extend([values[position]] * len(replacements))
            if truncate and maximum is not None:
                expanded = {key: values[:maximum] for key, values in expanded.items()}
            for key in result:
                result[key].append(expanded[key])
        return result if batched else {key: value[0] for key, value in result.items()}

    def encode(self, text, **kwargs):
        """Encode content with no reserved end ID. Inputs: text/options. Outputs: token ID list."""
        kwargs.setdefault('return_attention_mask', False)
        return self(text, **kwargs)['input_ids']


def document_content_tokenizer(tokenizer):
    """Protect literal end spellings. Inputs: original or wrapped tokenizer. Outputs: reusable content tokenizer."""
    if isinstance(tokenizer, DocumentContentTokenizer):
        return tokenizer
    return DocumentContentTokenizer(tokenizer)


def document_bos_prefix(tokenizer):
    """Return the native fragment prefix. Inputs: tokenizer. Outputs: BOS IDs or an empty list."""
    bos = getattr(tokenizer, 'bos_token_id', None)
    if bos is None:
        return []
    # Fast tokenizers may store the BOS policy only in their postprocessor.
    prefix = tokenizer.encode('', add_special_tokens=True)
    return [bos] if prefix and prefix[0] == bos else []


def encode_causal_sample(ids, prefix=0):
    """Encode causal sample.

Inputs: ids, prefix
Outputs: Return the computed result; invalid inputs raise an exception."""
    labels = [-100] * prefix + ids[prefix:]
    labels[0] = -100
    return dict(input_ids=ids, labels=labels, fact_start_label_mask=[0] * len(ids), answer_content_mask=[0] * len(ids), rest_mask=[int(x != -100) for x in labels], fact_positions=[], fact_to_question_idx=[], question_input_ids=[], question_attention_masks=[], question_fact_q_positions=[])

def encode_aligned_fragment(units, tok, ending, method):
    """Encode aligned fragment.

Inputs: units, tok, ending, method
Outputs: Return the computed result; invalid inputs raise an exception."""
    sample = load_preprocessing_adapter(method).encode_document_fragment(units, tok, ending)
    assert len(sample['input_ids']) == len(sample['labels']) and any((x != -100 for x in sample['labels'][1:]))
    assert sample['input_ids'].count(tok.convert_tokens_to_ids('<end>')) == int(ending)
    return sample

def pack_document_fragments(samples):
    """Pack document fragments.

Inputs: samples
Outputs: Yield the processed records in source order."""
    fields = ['input_ids', 'labels', 'fact_start_label_mask', 'answer_content_mask', 'rest_mask']
    for members in pack_best_fit_decreasing([len(s['input_ids']) for s in samples], WINDOW):
        out = {k: [] for k in fields + ['seq_lengths', 'fact_positions', 'fact_to_question_idx', 'question_input_ids', 'question_attention_masks', 'question_fact_q_positions', 'question_seq_lengths']}
        out.update(_source_rows=0, _source_tokens=0, _training_tokens=0, _ends=0, _fragments=[])
        qcount = qoffset = offset = 0
        for i in members:
            s = samples[i]
            n = len(s['input_ids'])
            assert s['labels'][0] == -100
            for k in fields:
                out[k].extend(s[k])
            out['seq_lengths'].append(n)
            out['fact_positions'].extend((p + offset for p in s['fact_positions']))
            out['fact_to_question_idx'].extend((p + qcount if p >= 0 else -1 for p in s['fact_to_question_idx']))
            for q, p in zip(s['question_input_ids'], s['question_fact_q_positions']):
                out['question_input_ids'].extend(q)
                out['question_seq_lengths'].append(len(q))
                out['question_fact_q_positions'].append(p + qoffset)
                qoffset += len(q)
            qcount += len(s['question_input_ids'])
            offset += n
            for k in ['_source_rows', '_source_tokens', '_ends']:
                out[k] += s[k]
            out['_fragments'].append(s['_fragment'])
        out['_training_tokens'] = offset
        assert offset <= WINDOW and sum(out['seq_lengths']) == offset
        yield out

def get_prepared_shard_directory(index, limit=0, method=None):
    """Get prepared shard directory.

Inputs: index, limit, method
Outputs: Return the computed result; invalid inputs raise an exception."""
    root = ROOT / ('pilot' if limit else 'prepared')
    if method:
        root = root / method
    return root / f'{index:03d}'

def prepare_training_shard(index, limit=0, method=None):
    """Prepare training shard.

Inputs: index, limit, method
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    methods = (method,) if method else METHODS
    started = time.monotonic()
    started_code = get_preprocessing_code_identity()
    from transformers import AutoTokenizer
    download_source_shard(index, methods)
    tok = document_content_tokenizer(AutoTokenizer.from_pretrained(ROOT / 'tokenizer', local_files_only=True))
    native = AutoTokenizer.from_pretrained(ROOT / 'native', local_files_only=True)
    budget = read_json(ROOT / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    sm = budget['shards'][index]
    bounds = [s['end_row'] for s in budget['segments']]
    root = get_prepared_shard_directory(index, limit, method)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'READY.json').exists():
        old = read_json(root / 'READY.json')
        if limit and old['code'] != get_preprocessing_code_identity():
            (root / 'READY.json').replace(root / 'READY.previous.json')
        else:
            assert old['code'] == get_preprocessing_code_identity()
            return
    audit = dict(complete_documents=0, budget_partial_documents=0, raw_documents_without_source=0, source_rows=0, source_tokens=0, fragments_by_method={m: 0 for m in methods}, split_documents_by_method={m: 0 for m in methods}, incomplete_source_fragments=0, verified_document_ends=0)
    buffers = {m: [] for m in methods}
    chunks = {m: [] for m in methods}
    segment = None
    buffered_docs = flush_index = 0
    buffered_ids = set()
    with contextlib.ExitStack() as stack:
        files = {m: stack.enter_context((root / (m + '.pkl.partial')).open('wb')) for m in methods}
        proof = stack.enter_context(gzip.open(root / 'documents.jsonl.gz', 'wt', compresslevel=1))

        def flush():
            """Flush.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
            nonlocal buffered_docs, flush_index
            if not buffered_docs:
                return
            order = list(dict.fromkeys((s['_fragment']['raw_row'] for s in buffers[methods[0]])))
            rng = random.Random(C['seed'] + index * 1000003 + flush_index)
            rng.shuffle(order)
            positions = {d: i for i, d in enumerate(order)}
            for m in methods:
                if not buffers[m]:
                    continue
                buffers[m].sort(key=lambda s: positions[s['_fragment']['raw_row']])
                packs = list(pack_document_fragments(buffers[m]))
                rng.shuffle(packs)
                pos = files[m].tell()
                pickle.dump(packs, files[m], protocol=5)
                chunks[m].append(dict(path=str(root / (m + '.pkl')), offset=pos, packs=len(packs), segment=segment, records=sum((r['_source_rows'] for r in packs)), source_tokens=sum((r['_source_tokens'] for r in packs)), training_tokens=sum((r['_training_tokens'] for r in packs)), ends=sum((r['_ends'] for r in packs))))
                buffers[m].clear()
            buffered_docs = 0
            buffered_ids.clear()
            flush_index += 1
        selected_rows = itertools.islice(iter_source_rows(index, native, methods), min(sm['rows'], budget['rows'] - sm['start_row']))
        for doc, units, end in restore_original_documents(index, selected_rows, audit):
            if doc['raw_row'] not in buffered_ids and len(buffered_ids) == 1000:
                flush()
            current = bisect.bisect_right(bounds, sm['start_row'] + units[0]['source_row'])
            if segment is not None and current != segment:
                flush()
            segment = current
            restore_chunk_text(doc, units)
            adapter = load_preprocessing_adapter(method)
            if hasattr(adapter, 'restore_chunk_annotations'):
                adapter.restore_chunk_annotations(units, audit)
            parts = {m: [] for m in methods}
            for m in methods:
                for encoded, group, terminal in split_aligned_document_chunks(units, lambda g, e: encode_aligned_fragment(g, tok, e, m), WINDOW, end):
                    fragment = dict(doc_id=doc['doc_id'], raw_row=doc['raw_row'], source_shard=index, source_rows=[r['source_row'] for r in group], document_end=terminal, triples_sha256=hashlib.sha256('\n'.join((r['facts'] for r in group)).encode()).hexdigest(), text_sha256=hashlib.sha256(''.join((r['text'] for r in group)).encode()).hexdigest())
                    parts[m].append(fragment)
                    encoded.update(_source_rows=len(group), _source_tokens=sum((r['source_tokens'] for r in group)), _ends=int(terminal), _fragment=fragment)
                    buffers[m].append(encoded)
                assert sum((p['document_end'] for p in parts[m])) == int(end), m
                assert [i for p in parts[m] for i in p['source_rows']] == [r['source_row'] for r in units], m
                audit['fragments_by_method'][m] += len(parts[m])
                audit['split_documents_by_method'][m] += int(len(parts[m]) > 1)
            audit['source_rows'] += len(units)
            audit['source_tokens'] += sum((r['source_tokens'] for r in units))
            buffered_ids.add(doc['raw_row'])
            buffered_docs = len(buffered_ids)
            proof.write(json.dumps(dict(doc_id=doc['doc_id'], parts=parts), ensure_ascii=False) + '\n')
            if audit['source_rows'] % 10000 < len(units):
                print('PREPARING', index, audit, flush=True)
            if limit and audit['source_rows'] >= limit:
                break
        flush()
    for m in methods:
        (root / (m + '.pkl.partial')).replace(root / (m + '.pkl'))
    for m in methods:
        assert sum((c['ends'] for c in chunks[m])) == audit['verified_document_ends'], m
    if not limit:
        assert audit['source_rows'] == min(sm['rows'], budget['rows'] - sm['start_row'])
    assert get_preprocessing_code_identity() == started_code, 'Preprocessing code changed during the run'
    write_json(root / 'READY.json', dict(passed=True, index=index, pilot=bool(limit), audit=audit, chunks=chunks, code=started_code, seconds=time.monotonic() - started, tokenizer=get_tokenizer_identity(), files={m: hash_file(root / (m + '.pkl')) for m in methods}))
    print('PREPARED', index, audit, flush=True)

def finalize_training_corpus(method=None):
    """Finalize training corpus.

Inputs: method
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    methods = (method,) if method else METHODS
    budget = read_json(ROOT / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    reports = [read_json(get_prepared_shard_directory(s['shard'], 0, method) / 'READY.json') for s in budget['shards'] if s['start_row'] < budget['rows']]
    for r in reports:
        assert r['passed'] and r['code'] == get_preprocessing_code_identity()
        for m in methods:
            assert hash_file(get_prepared_shard_directory(r['index'], 0, method) / (m + '.pkl')) == r['files'][m]
    assert sum((r['audit']['source_rows'] for r in reports)) == budget['rows']
    for m in methods:
        chunks = [c for r in reports for c in r['chunks'][m]]
        segments = []
        step = 0
        for i in range(10):
            selected = [c for c in chunks if c['segment'] == i]
            n = sum((c['packs'] for c in selected))
            nsteps = len(get_distributed_step_ranges(n))
            segments.append(dict(segment=i, packs=n, start_step=step, end_step=step + nsteps, chunks=selected, records=sum((c['records'] for c in selected)), source_tokens=sum((c['source_tokens'] for c in selected)), training_tokens=sum((c['training_tokens'] for c in selected)), ends=sum((c['ends'] for c in selected))))
            step += nsteps
        identity = get_tokenizer_identity()
        compatible = {key: identity[key] for key in ['reusable_models', 'reusable_model_sizes'] if key in identity}
        write_json(ROOT / m / 'READY.json', dict(passed=True, method=m, code=get_preprocessing_code_identity(), segments=segments, total_steps=step, records=budget['rows'], hyperparameters=C, tokenizer=identity, **compatible))
    write_json(ROOT / (f'{method}_DATA_READY.json' if method else 'DATA_READY.json'), dict(passed=True, code=get_preprocessing_code_identity(), rows=budget['rows'], audits=[r['audit'] for r in reports]))
REPOSITORY = PROJECT

def load_preprocessing_adapter(method):
    """Select FCP's own implementation or an explicitly configured caller adapter.

    Inputs: representation label and optional FCP_CORPUS_ADAPTER module name.
    Outputs: module exposing source reading and fragment encoding functions.
    """
    name = os.environ.get('FCP_CORPUS_ADAPTER')
    if name:
        import importlib
        return importlib.import_module(name)
    if method != 'fcp':
        raise ValueError('A non-FCP caller must configure its own corpus adapter')
    return sys.modules[__name__]

def configure_import_paths():
    """Configure import paths.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    for path in [str(PROJECT), str(VENDOR)]:
        while path in sys.path:
            sys.path.remove(path)
    sys.path[:0] = [str(PROJECT), str(VENDOR)]

def verify_pinned_runtime(path):
    """Verify pinned runtime.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    spec = json.loads(Path(path).read_text())
    assert spec['hyperparameters']['window'] == 8192 and spec['hyperparameters']['world_size'] > 0
    for name, expected in spec['public_files'].items():
        file = (REPOSITORY / name).resolve()
        assert file.is_relative_to(REPOSITORY), name
        assert hash_file(file) == expected, ('Published runtime differs from pinned code', name)
    os.environ['FCP_RUNTIME_CONFIG'] = str(Path(path).resolve())
    os.environ['DOC8K_ROOT'] = spec['data_root']
    os.environ['FCP_CHECKPOINT_ROOT'] = spec['checkpoint_root']
    return spec

def prepare_shard_worker(item):
    """Prepare shard worker.

Inputs: item
Outputs: Return the computed result; invalid inputs raise an exception."""
    configure_training_paths()
    index, method, limit = item
    prepare_training_shard(index, limit, method)
    return index

def preprocess_training_corpus(method='fcp'):
    """Run verified downloads, document restoration, aligned tokenization and 8k packing.

Inputs: method: input representation selected by its public entrypoint.
Outputs: No return value; write packed shards and integrity receipts under the configured work directory."""
    parser = argparse.ArgumentParser(description=f'{method}: download, restore, tokenize and best-fit pack to 8192')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--tokenizer-model', help='Target tokenizer Hub ID/local directory for a new corpus; source-token counting stays SmolLM2')
    parser.add_argument('--stage', choices=['all', 'download', 'prepare', 'finalize'], default='all')
    parser.add_argument('--shards', help='Comma-separated source shard indices')
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args()
    assert args.workers >= 1 and args.limit >= 0
    os.environ.pop('FCP_RUNTIME_CONFIG', None)
    os.environ['DOC8K_ROOT'] = str(args.output_dir.resolve())
    configure_training_paths()
    if args.stage in ['all', 'download']:
        if not (ROOT / 'protocol.json').exists():
            initialize_training_assets(args.tokenizer_model)
    from transformers import AutoTokenizer
    validate_training_special_tokens(AutoTokenizer.from_pretrained(ROOT / 'tokenizer', local_files_only=True))
    budget = read_json(ROOT / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    full = [s['shard'] for s in budget['shards'] if s['start_row'] < budget['rows']]
    indices = [int(x) for x in args.shards.split(',')] if args.shards else full
    assert indices and len(indices) == len(set(indices)) and all((i in full for i in indices))
    if args.stage in ['all', 'download']:
        if not (ROOT / 'raw_READY.json').exists() or read_json(ROOT / 'raw_READY.json')['rows'] < (max(indices) + 1) * 200000:
            download_original_documents(max_index=max(indices))
        for index in indices:
            download_source_shard(index, (method,))
    if args.stage in ['all', 'prepare']:
        context = multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(indices)), mp_context=context) as pool:
            for index in pool.map(prepare_shard_worker, [(i, method, args.limit) for i in indices]):
                print('PREPARED_PUBLIC_SHARD', method, index, flush=True)
    if args.stage in ['all', 'finalize']:
        if args.limit:
            assert 0 in indices, 'GPU smoke requires pilot shard 0'
            report = read_json(get_prepared_shard_directory(0, args.limit, method) / 'READY.json')
            assert report['passed']
            write_json(ROOT / f'{method}_PILOT_READY.json', report)
        else:
            assert indices == full, 'Full finalization requires all retained source shards'
            finalize_training_corpus(method)


def normalize_facts(facts: str) -> str:
    """Normalize facts.

Inputs: facts
Outputs: Return the computed result; invalid inputs raise an exception."""
    facts = str(facts).strip()
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    if len(lines) > 1:
        return '\n'.join(lines)
    facts = facts.replace('[End]', '[End]\n')
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    return '\n'.join(lines)

def build_user_content(facts: str) -> str:
    """Build user content.

Inputs: facts
Outputs: Return the computed result; invalid inputs raise an exception."""
    return f'Reconstruct the original passage from the following factual triples.\n\nRequirements:\n1. Preserve all factual content expressed by the triples.\n2. Produce a fluent and coherent natural-language passage.\n3. Do not add facts that are not supported by the triples.\n4. Do not output the triples themselves.\n\nFactual triples:\n{facts}'

def build_reconstruction_prompt(facts):
    """Build the FCP reconstruction instruction and assistant prefix.

Inputs: facts: ordered serialized factual triples, including duplicates.
Outputs: ChatML prompt string with no document-end token."""
    return '<|im_start|>user\n' + build_user_content(facts) + '<|im_end|>\n<|im_start|>assistant\n'

def iter_source_chunks(shard_index, native_tokenizer):
    """Read archived source chunks and attach this method's matching annotations.

Inputs: shard_index: archive shard number; native_tokenizer: original source tokenizer.
Outputs: Yield source chunks in original order with preserved text, annotations and source-token counts."""
    path = ROOT / 'archive/datasets/FCP-20B/readable/data' / f'train-{shard_index:05d}.jsonl.gz'
    marker = '<|im_end|>\n<|im_start|>assistant\n'
    for row_index, record in enumerate(iter_json_lines(path)):
        assert (record['source_shard'], record['source_row']) == (shard_index, row_index)
        assert marker in record['text'], 'Archived FCP prompt was truncated'
        prefix = record['text'].split(marker, 1)[0]
        assert 'Factual triples:\n' in prefix
        text = record['original_text']
        yield dict(source_row=row_index, original=text, facts=prefix.split('Factual triples:\n', 1)[1], annotated=None, anonymized=None, source_tokens=len(native_tokenizer.encode(text.strip(), add_special_tokens=False)))

def encode_document_fragment(chunks, tokenizer, document_end):
    """Encode the method-specific representation of an aligned document fragment.

Inputs: chunks: ordered source and annotation chunks; tokenizer: shared tokenizer; document_end: verified final boundary.
Outputs: Training sample containing token IDs, masked labels and aligned annotation metadata."""
    tokenizer = document_content_tokenizer(tokenizer)
    triples = '\n'.join((chunk['facts'] for chunk in chunks))
    prefix = document_bos_prefix(tokenizer) + tokenizer.encode(build_reconstruction_prompt(triples), add_special_tokens=False)
    text = tokenizer.encode(''.join((chunk['text'] for chunk in chunks)), add_special_tokens=False)
    ending = [tokenizer.convert_tokens_to_ids('<end>')] if document_end else []
    return encode_causal_sample(prefix + text + ending, len(prefix))

def preprocess_fcp_corpus():
    """Preprocess fcp corpus.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    os.environ.pop('FCP_CORPUS_ADAPTER', None)
    os.environ.pop('FCP_STRUCTURAL_TOKENS', None)
    preprocess_training_corpus('fcp')

if __name__ == '__main__':
    preprocess_fcp_corpus()
