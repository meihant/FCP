#!/usr/bin/env python3
"""FCP preprocessing and reusable baseline pipeline: download, restore, tokenize, split and pack."""

import hashlib
import json
import os
from pathlib import Path
import random
import string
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
import heapq
import itertools
import pickle
import sys
import multiprocessing

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
WORK = Path(os.environ.get('FCP_WORK_DIR', Path.cwd()/'fcp-work'))
ROOT = Path(os.environ.get('DOC8K_ROOT', WORK/'data'))
CHECKPOINTS = Path(os.environ.get('FCP_CHECKPOINT_ROOT', WORK/'checkpoints'))
VENDOR = PROJECT/'third_party/colmlm/src'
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
    paths=list(HERE.glob('*.py'))+list((PROJECT/'baseline').rglob('*.py'))
    paths+=list(VENDOR.rglob('*.py'))+list(VENDOR.rglob('*.yaml'))
    return {str(p.relative_to(PROJECT)):sha(p) for p in sorted(paths)}

def data_signature():
    if RUNTIME:return RUNTIME['data_code']
    paths=[HERE/'preprocessing.py',VENDOR/'lmlm/colmlm/tokenizer_utils.py']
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

DEFAULT_HYPERPARAMETERS = dict(C)

def configure():
    """Bind paths after CLI parsing; spawned workers inherit the same environment."""
    global ROOT, CHECKPOINTS, WORK, RUNTIME
    WORK=Path(os.environ.get('FCP_WORK_DIR',Path.cwd()/'fcp-work'))
    ROOT=Path(os.environ.get('DOC8K_ROOT',WORK/'data'))
    CHECKPOINTS=Path(os.environ.get('FCP_CHECKPOINT_ROOT',WORK/'checkpoints'))
    RUNTIME=read(os.environ['FCP_RUNTIME_CONFIG']) if os.environ.get('FCP_RUNTIME_CONFIG') else None
    C.clear();C.update(DEFAULT_HYPERPARAMETERS)
    if RUNTIME:C.update(RUNTIME['hyperparameters'])
    setup_paths()


TYPES=sorted(['EVENT','FAC','GPE','LANGUAGE','LAW','LOC','NORP','ORG','PERSON','PRODUCT','WORK_OF_ART'])
rng=random.Random(42);identifiers=[]
while len(identifiers)<100:
    token=''.join(rng.choice(string.ascii_uppercase+string.digits) for _ in range(10))
    if token not in identifiers:identifiers.append(token)
KLLM_SPECIAL_TOKENS=tuple('<'+x+'>' for x in TYPES)+tuple('<KID_'+x+'>' for x in identifiers)


def normalize_facts(facts: str) -> str:
    facts = str(facts).strip()

    # Keep one triple per line if the input already has lines.
    lines = [x.strip() for x in facts.splitlines() if x.strip()]

    if len(lines) > 1:
        return "\n".join(lines)

    # If all triples are concatenated, make [End] a line boundary.
    facts = facts.replace("[End]", "[End]\n")
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    return "\n".join(lines)

def build_user_content(facts: str) -> str:
    return (
        "Reconstruct the original passage from the following factual triples.\n\n"
        "Requirements:\n"
        "1. Preserve all factual content expressed by the triples.\n"
        "2. Produce a fluent and coherent natural-language passage.\n"
        "3. Do not add facts that are not supported by the triples.\n"
        "4. Do not output the triples themselves.\n\n"
        "Factual triples:\n"
        f"{facts}"
    )

CHATML_TEMPLATE = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

def prompt(facts):
    return "<|im_start|>user\n"+build_user_content(facts)+"<|im_end|>\n<|im_start|>assistant\n"


FACT = re.compile(r'<FACT(?:\s+q="(.*?)")?(?:\s+a="(.*?)")?\s*>(.*?)</FACT>', re.S)
KID = re.compile(r'<([A-Z_]+)> (<KID_[A-Z0-9]+>)')

def norm(text):
    return re.sub(r'\s+', '', text)

def prefix_end(source, raw):
    """Exact non-whitespace alignment, including split UTF-8 replacement bytes.

    Replacement characters can only consume non-ASCII raw characters, never
    arbitrary words. Full-document verification below also checks edit spans.
    """
    if raw.startswith(source):
        return len(source)
    if '\ufffd' not in source:
        return None
    pieces = re.split('\ufffd+', source)
    pattern = re.escape(pieces[0])
    for i, piece in enumerate(pieces[1:], 1):
        # A token boundary can bisect ONE Unicode code point. Consuming four
        # characters at a trailing replacement would skip the next chunk.
        wildcard = r'[^\x00-\x7f]' if i == len(pieces)-1 and not piece else r'[^\x00-\x7f]{0,4}'
        pattern += wildcard + re.escape(piece)
    m = re.match(pattern, raw)
    return m.end() if m else None

def normalized_boundary_map(source, target):
    """Map every normalized source boundary; reject semantic/fuzzy repairs."""
    if source == target:
        return list(range(len(source) + 1))
    result = [None] * (len(source) + 1)
    for tag, a, b, c, d in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
        if tag != 'equal':
            assert tag in ('replace', 'delete') and source[a:b] and set(source[a:b]) == {'\ufffd'}, (tag, source[a:b], target[c:d])
            assert d-c <= 4 and all(ord(x) > 127 for x in target[c:d]), (source[a:b], target[c:d])
        for i in range(a, b+1):
            result[i] = c + ((i-a) * (d-c) // (b-a) if b>a else 0)
    assert all(x is not None for x in result) and result[-1] == len(target)
    return result

def locate_source(source, raw, offset=0):
    """Verify every retained character; allow only raw deletions and UTF-8 repairs.

    Try repeated anchors in order, validating the ENTIRE candidate interval.
    A short suffix can occur earlier in the same document: that occurrence is
    not an endpoint unless all source text aligns without word substitutions.
    """
    where = raw.find(source, offset)
    if where >= 0:
        return where, where + len(source), [(where, where + len(source))]
    end = prefix_end(source, raw[offset:])
    if end is not None:
        return offset, offset + end, [(offset, offset + end)]
    core = source.strip('\ufffd')
    if len(core) < 64:
        return None
    anchor = core[:16]
    candidates = []
    # The first short formula/table cell can itself contain an omission.
    # Try the already verified document cursor before the longer anchor.
    if offset < len(raw) and raw[offset] == core[0]:
        candidates.append((offset, 1))
    start = raw.find(anchor, offset)
    while start >= 0 and len(candidates) < 33:
        candidates.append((start, len(anchor)))
        start = raw.find(anchor, start + 1)
    for start, anchored in candidates:
        # Find the earliest possible endpoint for an insertion-only alignment.
        # The archived suffix itself may span deleted raw text (e.g. "Op.|Op."
        # across omitted table rows), so it need not be a contiguous anchor.
        end = start + anchored
        for character in core[anchored:]:
            position = raw.find(character, end)
            if position < 0:
                end = None
                break
            end = position + 1
        if end is None:
            return None
        if source.endswith('\ufffd') and end < len(raw) and ord(raw[end]) > 127:
            end += 1
        target = raw[start:end]
        ranges = []
        valid = True
        for tag, a, b, c, d in difflib.SequenceMatcher(None, source, target, autojunk=False).get_opcodes():
            if tag == 'insert':
                continue
            if tag != 'equal':
                if not (tag in ('replace', 'delete') and source[a:b] and set(source[a:b]) == {'\ufffd'}
                        and d-c <= 4 and all(ord(x) > 127 for x in target[c:d])):
                    valid = False
                    break
            if d > c:
                if ranges and ranges[-1][1] == start+c:
                    ranges[-1] = (ranges[-1][0], start+d)
                else:
                    ranges.append((start+c, start+d))
        if valid and ranges:
            selected = ''.join(raw[a:b] for a, b in ranges)
            normalized_boundary_map(source, selected)
            return start, end, ranges
    return None

def char_boundaries(text):
    """Non-whitespace boundary -> raw character boundary; separators stay left."""
    positions = [i for i, x in enumerate(text) if not x.isspace()]
    return [0] + [positions[i] for i in range(1, len(positions))] + [len(text)] if positions else [0]

def transfer_spans(source, target, spans):
    mapping = normalized_boundary_map(norm(source), norm(target))
    boundaries = char_boundaries(target)
    out = []
    for a, b, replacement in spans:
        lo, hi = len(norm(source[:a])), len(norm(source[:b]))
        start, end = boundaries[mapping[lo]], boundaries[mapping[hi]]
        # Leave external whitespace outside the replaced annotation span.
        while start < end and target[start].isspace(): start += 1
        while end > start and target[end-1].isspace(): end -= 1
        assert start < end, (a, b, replacement)
        out.append((start, end, replacement))
    return out

def restore_colmlm(original, annotated, raw, audit=None):
    # Raw/source identity is independently checked even if archived FACT markup
    # is malformed. Never train on text introduced by a broken annotation.
    normalized_boundary_map(norm(original), norm(raw))
    try:
        return _restore_colmlm(original, annotated, raw, audit)
    except AssertionError:
        if audit is None:
            raise
        audit['colmlm_malformed_markup_fallback_rows'] = audit.get('colmlm_malformed_markup_fallback_rows', 0) + 1
        return raw

def _restore_colmlm(original, annotated, raw, audit=None):
    # The archived annotator sometimes leaked its temporary fact identifiers.
    # Remove only this reserved marker, then verify the entire body alignment.
    repaired = re.sub(r'\d+<FACT_ID>', '', annotated)
    if audit is not None and repaired != annotated:
        audit['colmlm_marker_repair_rows'] = audit.get('colmlm_marker_repair_rows', 0) + 1
    annotated = repaired
    pieces, spans, cursor, length = [], [], 0, 0
    for m in FACT.finditer(annotated):
        before = annotated[cursor:m.start()]
        pieces += [before, m[3]]
        length += len(before)
        opening = m[0][:m[0].index('>')+1]
        spans.append((length, length+len(m[3]), opening))
        length += len(m[3]); cursor = m.end()
    pieces.append(annotated[cursor:]); clean = ''.join(pieces)
    normalized_boundary_map(norm(clean), norm(original))
    try:
        transferred = transfer_spans(clean, raw, spans)
    except AssertionError:
        # A split UTF-8 character can belong to two adjacent FACT spans. Their
        # unique semantic boundary is unrecoverable; retain the exact raw body
        # as NTP instead of assigning a fabricated fact span.
        normalized_boundary_map(norm(clean), norm(raw))
        if audit is not None:
            audit['colmlm_corrupt_span_fallback_rows'] = audit.get('colmlm_corrupt_span_fallback_rows', 0) + 1
        return raw
    out, cursor = [], 0
    for start, end, opening in transferred:
        out += [raw[cursor:start], opening, raw[start:end], '</FACT>']; cursor = end
    out.append(raw[cursor:])
    return ''.join(out)

def recover_kllm_spans(original, anonymized):
    """Invert saved placeholders with exact literal anchors; verify round trip."""
    matches = list(KID.finditer(anonymized))
    parts, cursor = [], 0
    for m in matches:
        parts += [re.escape(anonymized[cursor:m.start()]), '(.+?)']; cursor = m.end()
    parts.append(re.escape(anonymized[cursor:]))
    matched = re.fullmatch(''.join(parts), original, flags=re.S)
    assert matched is not None, 'KLLM annotation does not align to source'
    spans = [(matched.start(i+1), matched.end(i+1), m[1]) for i, m in enumerate(matches)]
    rebuilt, cursor = [], 0
    for (start, end, _), m in zip(spans, matches):
        rebuilt += [original[cursor:start], m[0]]; cursor = end
    assert ''.join(rebuilt) + original[cursor:] == anonymized
    return spans

def restore_kllm(original, anonymized, raw):
    """Preserve archived substitutions, including ambiguous adjacent mentions.

    Only the whole replacement block is transferred: no inferred mention
    boundaries or new entity linking are used to change archived identifiers.
    """
    matches=list(KID.finditer(anonymized))
    blocks=[]
    for m in matches:
        if blocks and not anonymized[blocks[-1][1]:m.start()].strip():
            blocks[-1]=(blocks[-1][0],m.end())
        else:blocks.append((m.start(),m.end()))
    pattern=[];cursor=0
    for a,b in blocks:
        pattern += [re.escape(anonymized[cursor:a]),'(.+?)'];cursor=b
    pattern.append(re.escape(anonymized[cursor:]))
    match=re.fullmatch(''.join(pattern),original,re.S)
    assert match is not None,'KLLM literal anchors differ from source'
    spans=[(match.start(i+1),match.end(i+1),anonymized[a:b]) for i,(a,b) in enumerate(blocks)]
    out=[];cursor=0
    for a,b,replacement in transfer_spans(original,raw,spans):
        out += [raw[cursor:a],replacement];cursor=b
    out.append(raw[cursor:])
    return ''.join(out)

def split_units(units, render, capacity=8192, document_end=True):
    """Keep source/triple units together and reuse each accepted encoding.

    Never tokenize a completed fragment a second time just to emit it.
    Oversized indivisible source units still stop instead of truncating facts.
    """
    current = []
    accepted = None
    for i, unit in enumerate(units):
        last = i == len(units)-1 and document_end
        candidate = current + [unit]
        encoded = render(candidate, last)
        if len(encoded['input_ids']) <= capacity:
            current, accepted = candidate, encoded
            continue
        if current:
            yield accepted, current, False
        current = [unit]
        accepted = render(current, last)
        assert len(accepted['input_ids']) <= capacity, ('single annotation unit overflow; no safe triple split', unit['source_row'], len(accepted['input_ids']))
    if current:
        yield accepted, current, document_end

def bfd(lengths, capacity=8192):
    bins, available, spaces = [], [], {}
    for i in sorted(range(len(lengths)), key=lambda j: -lengths[j]):
        n = lengths[i]
        assert 1 < n <= capacity
        pos = bisect_left(available, n)
        if pos == len(available):
            target, space = [], capacity
            bins.append(target)
        else:
            space = available[pos]; target = spaces[space].popleft()
            if not spaces[space]: del spaces[space]; available.pop(pos)
        target.append(i); remaining = space-n
        if remaining:
            if remaining not in spaces: spaces[remaining] = deque(); insort(available, remaining)
            spaces[remaining].append(target)
    return bins

def step_ranges(n, batch=128, world=8):
    assert n >= world
    bounds = list(range(0, n, batch)) + [n]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < world:
        bounds[-2] -= world
    return list(zip(bounds, bounds[1:]))


def fetch(url, path, digest=None):
    path = Path(path)
    receipt = path.with_name(path.name + '.download.json')
    if path.exists() and receipt.exists():
        r = read(receipt)
        if r['url'] == url and r['bytes'] == path.stat().st_size and (not digest or r['sha256'] == digest):
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.download')
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as source, temp.open('wb') as out:
                while True:
                    block = source.read(8 * 1024**2)
                    if not block:
                        break
                    out.write(block)
            actual = sha(temp)
            if digest and actual != digest:
                raise ValueError(('download checksum', path, actual, digest))
            temp.replace(path)
            save(receipt, dict(url=url, bytes=path.stat().st_size, sha256=actual))
            print('RESTORED', path, path.stat().st_size, flush=True)
            return path
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))

def archive(name, digest=None):
    return fetch(f'https://huggingface.co/{ARCHIVE}/resolve/{REVISION}/{name}', ROOT / 'archive' / name, digest)

def bootstrap():
    for name in ['FCP-20B/readable/manifest.json', 'FCP-20B/source2b/source_READY.json',
                 'Co-LMLM-20B/manifest.json', 'KLLM-20B/manifest.json']:
        archive('datasets/' + name)
    native = ROOT / 'native'
    api = fetch('https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-360M', ROOT / 'native_api.json')
    info = read(api)
    for entry in info['siblings']:
        name = entry['rfilename']
        if name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                    'added_tokens.json', 'vocab.json', 'merges.txt']:
            fetch(f'https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/{info["sha"]}/{name}', native / name)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(native, local_files_only=True)
    tok.add_special_tokens({'additional_special_tokens': ['<end>', '<FACT>', '</FACT>', '<FACT-q>',
                             '<|im_start|>', '<|im_end|>'] + list(KLLM_SPECIAL_TOKENS)})
    tok.eos_token = '<end>'
    tok.pad_token = '<|endoftext|>'
    tok.save_pretrained(ROOT / 'tokenizer')
    cfg = read(native / 'config.json')
    cfg.update(max_position_embeddings=WINDOW, eos_token_id=tok.eos_token_id,
               pad_token_id=tok.pad_token_id, use_cache=False)
    save(ROOT / 'architecture/config.json', cfg)
    save(ROOT / 'protocol.json', dict(C, archive=ARCHIVE, revision=REVISION,
         native_revision=info['sha'], tokenizer_sha256=sha(ROOT / 'tokenizer/tokenizer.json')))
    print('BOOTSTRAP_READY', flush=True)

def shard(index, methods=METHODS):
    fcp = read(ROOT / 'archive/datasets/FCP-20B/readable/manifest.json')
    item = next(x for x in fcp['files'] if x['path'] == f'data/train-{index:05d}.jsonl.gz')
    tasks = [('datasets/FCP-20B/readable/' + item['path'], item['sha256'])]
    for method, parts, total in [('Co-LMLM', 8, 784), ('KLLM', 4, 392)]:
        if {'Co-LMLM':'colmlm','KLLM':'kllm'}[method] not in methods:continue
        manifest = read(ROOT / f'archive/datasets/{method}-20B/manifest.json')
        wanted = {f'data/train-{index * parts + i:05d}-of-{total:05d}.jsonl.gz' for i in range(parts)}
        items = [x for x in manifest['files'] if x['path'] in wanted]
        assert len(items) == parts
        tasks += [(f'datasets/{method}-20B/' + x['path'], x['sha256']) for x in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x: archive(*x), tasks))

def raw(max_index=None):
    """Recover only the raw parquet prefix covering the original 200k-row shards."""
    import pyarrow.parquet as pq
    api = read(fetch(f'https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/revision/{RAW_REVISION}', ROOT / 'raw_api.json'))
    names = [x['rfilename'] for x in api['siblings'] if x['rfilename'].startswith('data/') and x['rfilename'].endswith('.parquet')]
    names.sort(key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', s)])
    budget = read(ROOT / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    last = max(s['shard'] for s in budget['shards'] if s['start_row'] < budget['rows']) if max_index is None else max_index
    entries, offset = [], 0
    for name in names:
        path = fetch(f'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{RAW_REVISION}/{name}', ROOT / 'raw' / name)
        n = pq.ParquetFile(path).metadata.num_rows
        entries.append(dict(path=str(path), start=offset, end=offset+n, sha256=read(path.with_name(path.name+'.download.json'))['sha256']))
        offset += n
        save(ROOT / 'raw_progress.json', dict(rows=offset, files=entries))
        if offset >= (last + 1) * 200000:
            break
    assert offset >= (last + 1) * 200000
    save(ROOT / 'raw_READY.json', dict(passed=True, rows=offset, files=entries, revision=RAW_REVISION))


def rows(path):
    with gzip.open(path, 'rt') as f:
        for line in f: yield json.loads(line)

def source_rows(index, tok, methods=METHODS):
    base = ROOT / 'archive/datasets'
    def merged(method, parts, total):
        streams = [rows(base / f'{method}-20B/data/train-{index*parts+i:05d}-of-{total:05d}.jsonl.gz') for i in range(parts)]
        return iter(heapq.merge(*streams, key=lambda r: r['source_row']))
    col = merged('Co-LMLM', 8, 784) if 'colmlm' in methods else iter(())
    kllm = merged('KLLM', 4, 392) if 'kllm' in methods else iter(())
    c, k = next(col, None), next(kllm, None)
    for j, f in enumerate(rows(base / f'FCP-20B/readable/data/train-{index:05d}.jsonl.gz')):
        assert (f['source_shard'], f['source_row']) == (index, j)
        original = f['original_text']
        if 'kllm' in methods:
            assert k and (k['source_shard'], k['source_row']) == (index, j) and k['original_text'] == original
        annotated = None
        if c and c['source_row'] == j:
            assert c['source_shard'] == index and c['text'] == original
            annotated = c['annotated_text']; c = next(col, None)
        else:
            assert c is None or c['source_row'] > j
        marker = '<|im_end|>\n<|im_start|>assistant\n'
        assert marker in f['text'], 'Archived FCP prefix was truncated'
        prefix = f['text'].split(marker, 1)[0]
        assert 'Factual triples:\n' in prefix
        facts = prefix.split('Factual triples:\n', 1)[1]
        yield dict(source_row=j, original=original, facts=facts, annotated=annotated,
                   anonymized=k['text'] if k else None, source_tokens=len(tok.encode(original.strip(), add_special_tokens=False)))
        k = next(kllm, None)

def raw_documents(index):
    import pyarrow.parquet as pq
    inventory = ROOT / 'raw_READY.json'
    if not inventory.exists(): inventory = ROOT / 'raw_progress.json'
    spec = read(inventory)
    lo, hi = index*200000, (index+1)*200000
    assert spec['rows'] >= hi
    for item in spec['files']:
        if item['end'] <= lo or item['start'] >= hi: continue
        pf = pq.ParquetFile(item['path']); offset = item['start']
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            if offset+n > lo and offset < hi:
                tab = pf.read_row_group(rg, columns=['text', 'id'], use_threads=False)
                for j, row in enumerate(tab.slice(max(0, lo-offset), min(n, hi-offset)-max(0, lo-offset)).to_pylist(), max(lo, offset)):
                    if norm(row['text']):
                        yield dict(doc_id=row['id'], raw_row=j, text=row['text'].strip(), normalized=norm(row['text']))
            offset += n

def documents(index, source, audit):
    """Join only proven contiguous source intervals; never invent missing text.

    Some archived extractions omitted a chunk or a document tail. Such selected
    intervals retain their verified document identity but do not receive an end
    token unless they actually reach the raw document's final character.
    """
    raw=iter(raw_documents(index));buffer=deque();pending=[];start=cursor=0;combined=''
    def fill():
        while len(buffer)<64:
            r=next(raw,None)
            if r is None:break
            buffer.append(r)
    def interval():
        d=dict(buffer[0]);bounds=char_boundaries(d['text'])
        d['text']=''.join(d['text'][bounds[a]:bounds[b]] for r in pending for a,b in r['_raw_ranges'])
        d['normalized']=norm(d['text']);d['original_start']=start;d['original_end']=cursor
        normalized_boundary_map(combined,d['normalized'])
        return d
    def locate(s,d,offset=0):
        return locate_source(s,d['normalized'],offset)
    fill()
    for row in source:
        s=norm(row['original'])
        pos=locate(s,buffer[0],cursor) if buffer else None
        if pos is None:
            candidates=[(i,locate(s,d)) for i,d in enumerate(buffer) if i>0]
            candidates=[(i,p) for i,p in candidates if p is not None]
            assert candidates,('unmapped source chunk',index,row['source_row'],s[:160])
            if pending:
                audit['incomplete_source_fragments']+=1
                yield interval(),pending,False
                pending=[];combined=''
            chosen,pos=candidates[0]
            for _ in range(chosen):buffer.popleft()
            start=cursor=0
        if pending and pos[0]!=cursor:
            audit['incomplete_source_fragments']+=1
            yield interval(),pending,False
            pending=[];combined=''
        if not pending:start=pos[0]
        row['_raw_ranges']=pos[2]
        if len(pos[2])>1:audit['source_internal_gap_rows']=audit.get('source_internal_gap_rows',0)+1
        pending.append(row);combined+=s;cursor=pos[1]
        if cursor==len(buffer[0]['normalized']):
            doc=interval()
            audit['complete_documents']+=int(start==0)
            audit['verified_document_ends']+=1
            yield doc,pending,True
            buffer.popleft();pending=[];combined='';start=cursor=0;fill()
    if pending:
        audit['budget_partial_documents']+=1
        yield interval(),pending,False

def restore_units(doc, units):
    joined=''.join(norm(r['original']) for r in units)
    mapping=normalized_boundary_map(joined,doc['normalized'])
    bounds=char_boundaries(doc['text']); offset=0
    for r in units:
        end=offset+len(norm(r['original']))
        r['text']=doc['text'][bounds[mapping[offset]]:bounds[mapping[end]]]
        assert r['text'].strip(), ('empty restored chunk',r['source_row'])
        offset=end
    assert ''.join(r['text'] for r in units)==doc['text']

def plain_sample(ids, prefix=0):
    labels=[-100]*prefix+ids[prefix:]
    labels[0]=-100
    return dict(input_ids=ids,labels=labels,fact_start_label_mask=[0]*len(ids),
                answer_content_mask=[0]*len(ids),rest_mask=[int(x!=-100) for x in labels],
                fact_positions=[],fact_to_question_idx=[],question_input_ids=[],
                question_attention_masks=[],question_fact_q_positions=[])

def render(units, tok, ending, method):
    """Only the representation differs; all methods use split_units and BFD."""
    suffix=[tok.convert_tokens_to_ids('<end>')] if ending else []
    if method in ('vanilla','fcp'):
        body=tok.encode(''.join(r['text'] for r in units),add_special_tokens=False)
        prefix=[]
        if method=='fcp':
            facts='\n'.join(r['facts'] for r in units)  # NO deduplication
            prefix=tok.encode(prompt(facts),add_special_tokens=False)
        s=plain_sample(prefix+body+suffix,len(prefix))
    elif method=='kllm':
        anonymous=''.join(r['kllm_text'] for r in units)
        s=plain_sample(tok.encode(anonymous,add_special_tokens=False)+suffix)
    else:
        assert method=='colmlm'
        from lmlm.colmlm.tokenizer_utils import tokenize_sample
        annotated=''.join(r['col_text'] for r in units)
        old_eos=tok.eos_token;tok.eos_token=None
        try:
            sample=tokenize_sample(annotated,'',tok,tok.convert_tokens_to_ids('<FACT>'),
                tok.convert_tokens_to_ids('</FACT>'),tok.convert_tokens_to_ids('<FACT-q>'),
                max_seq_length=10_000_000,max_question_length=128)
        finally:tok.eos_token=old_eos
        s={k:list(getattr(sample,k)) for k in ['input_ids','labels','fact_start_label_mask','answer_content_mask','rest_mask','fact_positions']}
        s['question_input_ids']=[];s['question_attention_masks']=[];s['question_fact_q_positions']=[];s['fact_to_question_idx']=[]
        for i,q in enumerate(sample.question_input_ids):
            s['fact_to_question_idx'].append(len(s['question_input_ids']) if q else -1)
            if q:
                s['question_input_ids'].append(q);s['question_attention_masks'].append(sample.question_attention_masks[i]);s['question_fact_q_positions'].append(sample.question_fact_q_positions[i])
        s['input_ids']+=suffix;s['labels']+=suffix
        for k in ['fact_start_label_mask','answer_content_mask']:s[k]+=[0]*len(suffix)
        s['rest_mask']+=[1]*len(suffix);s['labels'][0]=-100;s['rest_mask'][0]=0
    assert len(s['input_ids'])==len(s['labels']) and any(x!=-100 for x in s['labels'][1:]),method
    assert s['input_ids'].count(tok.convert_tokens_to_ids('<end>'))==int(ending),method
    return s

def pack_samples(samples):
    fields=['input_ids','labels','fact_start_label_mask','answer_content_mask','rest_mask']
    for members in bfd([len(s['input_ids']) for s in samples],WINDOW):
        out={k:[] for k in fields+['seq_lengths','fact_positions','fact_to_question_idx','question_input_ids','question_attention_masks','question_fact_q_positions','question_seq_lengths']}
        out.update(_source_rows=0,_source_tokens=0,_training_tokens=0,_ends=0,_fragments=[])
        qcount=qoffset=offset=0
        for i in members:
            s=samples[i];n=len(s['input_ids']);assert s['labels'][0]==-100
            for k in fields:out[k].extend(s[k])
            out['seq_lengths'].append(n)
            out['fact_positions'].extend(p+offset for p in s['fact_positions'])
            out['fact_to_question_idx'].extend(p+qcount if p>=0 else -1 for p in s['fact_to_question_idx'])
            for q,p in zip(s['question_input_ids'],s['question_fact_q_positions']):
                out['question_input_ids'].extend(q);out['question_seq_lengths'].append(len(q));out['question_fact_q_positions'].append(p+qoffset);qoffset+=len(q)
            qcount+=len(s['question_input_ids']);offset+=n
            for k in ['_source_rows','_source_tokens','_ends']:out[k]+=s[k]
            out['_fragments'].append(s['_fragment'])
        out['_training_tokens']=offset
        assert offset<=WINDOW and sum(out['seq_lengths'])==offset
        yield out

def shard_root(index,limit=0,method=None):
    root=ROOT/('pilot' if limit else 'prepared')
    if method:root=root/method
    return root/f'{index:03d}'

def prepare(index,limit=0,method=None):
    methods=(method,) if method else METHODS
    started=time.monotonic()
    started_code=data_signature()
    from transformers import AutoTokenizer
    shard(index,methods)
    tok=AutoTokenizer.from_pretrained(ROOT/'tokenizer',local_files_only=True)
    native=AutoTokenizer.from_pretrained(ROOT/'native',local_files_only=True)
    budget=read(ROOT/'archive/datasets/FCP-20B/source2b/source_READY.json')
    sm=budget['shards'][index];bounds=[s['end_row'] for s in budget['segments']]
    root=shard_root(index,limit,method);root.mkdir(parents=True,exist_ok=True)
    if (root/'READY.json').exists():
        old=read(root/'READY.json')
        if limit and old['code']!=data_signature():
            (root/'READY.json').replace(root/'READY.previous.json')
        else:
            assert old['code']==data_signature();return
    audit=dict(complete_documents=0,budget_partial_documents=0,raw_documents_without_source=0,
               source_rows=0,source_tokens=0,colmlm_plain_fallback_rows=0,fragments_by_method={m:0 for m in methods},split_documents_by_method={m:0 for m in methods},
               incomplete_source_fragments=0,verified_document_ends=0)
    buffers={m:[] for m in methods};chunks={m:[] for m in methods};segment=None
    buffered_docs=flush_index=0
    buffered_ids=set()
    with contextlib.ExitStack() as stack:
        files={m:stack.enter_context((root/(m+'.pkl.partial')).open('wb')) for m in methods}
        proof=stack.enter_context(gzip.open(root/'documents.jsonl.gz','wt',compresslevel=1))
        def flush():
            nonlocal buffered_docs,flush_index
            if not buffered_docs:return
            # Bound length sorting to 1000 ORIGINAL documents. Shuffle the
            # documents and output bins, so short residual packs do not form a
            # predictable suffix in each buffer or at the end of the corpus.
            order=list(dict.fromkeys(s['_fragment']['raw_row'] for s in buffers[methods[0]]))
            rng=random.Random(C['seed']+index*1_000_003+flush_index)
            rng.shuffle(order);positions={d:i for i,d in enumerate(order)}
            for m in methods:
                if not buffers[m]:continue
                buffers[m].sort(key=lambda s:positions[s['_fragment']['raw_row']])
                packs=list(pack_samples(buffers[m]));rng.shuffle(packs)
                pos=files[m].tell();pickle.dump(packs,files[m],protocol=5)
                chunks[m].append(dict(path=str(root/(m+'.pkl')),offset=pos,packs=len(packs),segment=segment,
                    records=sum(r['_source_rows'] for r in packs),source_tokens=sum(r['_source_tokens'] for r in packs),
                    training_tokens=sum(r['_training_tokens'] for r in packs),ends=sum(r['_ends'] for r in packs)))
                buffers[m].clear()
            buffered_docs=0;buffered_ids.clear();flush_index+=1
        selected_rows=itertools.islice(source_rows(index,native,methods),min(sm['rows'],budget['rows']-sm['start_row']))
        for doc,units,end in documents(index,selected_rows,audit):
            if doc['raw_row'] not in buffered_ids and len(buffered_ids)==1000:flush()
            current=bisect.bisect_right(bounds,sm['start_row']+units[0]['source_row'])
            if segment is not None and current!=segment:flush()
            segment=current;restore_units(doc,units)
            for r in units:
                if 'colmlm' in methods:r['col_text']=restore_colmlm(r['original'],r['annotated'],r['text'],audit) if r['annotated'] is not None else r['text']
                if 'colmlm' in methods:audit['colmlm_plain_fallback_rows']+=int(r['annotated'] is None)
                if 'kllm' in methods:r['kllm_text']=restore_kllm(r['original'],r['anonymized'],r['text'])
            parts={m:[] for m in methods}
            for m in methods:
                for encoded,group,terminal in split_units(units,lambda g,e:render(g,tok,e,m),WINDOW,end):
                    fragment=dict(doc_id=doc['doc_id'],raw_row=doc['raw_row'],source_shard=index,
                        source_rows=[r['source_row'] for r in group],document_end=terminal,
                        triples_sha256=hashlib.sha256('\n'.join(r['facts'] for r in group).encode()).hexdigest(),
                        text_sha256=hashlib.sha256(''.join(r['text'] for r in group).encode()).hexdigest())
                    parts[m].append(fragment)
                    encoded.update(_source_rows=len(group),_source_tokens=sum(r['source_tokens'] for r in group),_ends=int(terminal),_fragment=fragment)
                    buffers[m].append(encoded)
                assert sum(p['document_end'] for p in parts[m])==int(end),m
                assert [i for p in parts[m] for i in p['source_rows']]==[r['source_row'] for r in units],m
                audit['fragments_by_method'][m]+=len(parts[m])
                audit['split_documents_by_method'][m]+=int(len(parts[m])>1)
            audit['source_rows']+=len(units);audit['source_tokens']+=sum(r['source_tokens'] for r in units)
            buffered_ids.add(doc['raw_row']);buffered_docs=len(buffered_ids)
            proof.write(json.dumps(dict(doc_id=doc['doc_id'],parts=parts),ensure_ascii=False)+'\n')
            if audit['source_rows']%10000<len(units):print('PREPARING',index,audit,flush=True)
            if limit and audit['source_rows']>=limit:break
        flush()
    for m in methods:(root/(m+'.pkl.partial')).replace(root/(m+'.pkl'))
    for m in methods:
        assert sum(c['ends'] for c in chunks[m])==audit['verified_document_ends'],m
    if not limit:assert audit['source_rows']==min(sm['rows'],budget['rows']-sm['start_row'])
    assert data_signature()==started_code,'Preprocessing code changed during the run'
    save(root/'READY.json',dict(passed=True,index=index,pilot=bool(limit),audit=audit,chunks=chunks,
         code=started_code,seconds=time.monotonic()-started,tokenizer=tokenizer_identity(),files={m:sha(root/(m+'.pkl')) for m in methods}))
    print('PREPARED',index,audit,flush=True)

def finalize(method=None):
    methods=(method,) if method else METHODS
    budget=read(ROOT/'archive/datasets/FCP-20B/source2b/source_READY.json')
    reports=[read(shard_root(s['shard'],0,method)/'READY.json') for s in budget['shards'] if s['start_row']<budget['rows']]
    for r in reports:
        assert r['passed'] and r['code']==data_signature()
        for m in methods:assert sha(shard_root(r['index'],0,method)/(m+'.pkl'))==r['files'][m]
    assert sum(r['audit']['source_rows'] for r in reports)==budget['rows']
    for m in methods:
        chunks=[c for r in reports for c in r['chunks'][m]];segments=[];step=0
        for i in range(10):
            selected=[c for c in chunks if c['segment']==i];n=sum(c['packs'] for c in selected)
            nsteps=len(step_ranges(n));segments.append(dict(segment=i,packs=n,start_step=step,end_step=step+nsteps,
              chunks=selected,records=sum(c['records'] for c in selected),source_tokens=sum(c['source_tokens'] for c in selected),
              training_tokens=sum(c['training_tokens'] for c in selected),ends=sum(c['ends'] for c in selected)))
            step+=nsteps
        save(ROOT/m/'READY.json',dict(passed=True,method=m,code=data_signature(),segments=segments,total_steps=step,records=budget['rows'],hyperparameters=C,tokenizer=tokenizer_identity(),reusable_model_sizes=['135M','360M','1.7B']))
    save(ROOT/(f'{method}_DATA_READY.json' if method else 'DATA_READY.json'),dict(passed=True,code=data_signature(),rows=budget['rows'],audits=[r['audit'] for r in reports]))


REPOSITORY=PROJECT

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def setup_paths():
    # Resolve FCP modules before dependency modules in parent and spawned workers.
    for path in [str(HERE),str(VENDOR)]:
        while path in sys.path:sys.path.remove(path)
    sys.path[:0]=[str(HERE),str(VENDOR)]

def verify_runtime(path):
    spec=json.loads(Path(path).read_text())
    assert spec['hyperparameters']['window']==8192 and spec['hyperparameters']['world_size']==8
    for name,expected in spec['public_files'].items():
        file=(REPOSITORY/name).resolve()
        assert file.is_relative_to(REPOSITORY),name
        assert digest(file)==expected,('Published runtime differs from pinned code',name)
    os.environ['FCP_RUNTIME_CONFIG']=str(Path(path).resolve())
    os.environ['DOC8K_ROOT']=spec['data_root']
    os.environ['FCP_CHECKPOINT_ROOT']=spec['checkpoint_root']
    return spec

def prepare_worker(item):
    setup_paths()
    index,method,limit=item
    # Parent download stage finishes before workers start; no concurrent downloads.
    prepare(index,limit,method)
    return index

def preprocessing_main(method='fcp'):
    parser=argparse.ArgumentParser(description=f'{method}: download, restore, tokenize and best-fit pack to 8192')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--stage',choices=['all','download','prepare','finalize'],default='all')
    parser.add_argument('--shards',help='Comma-separated source shard indices')
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=1)
    args=parser.parse_args()
    assert args.workers>=1 and args.limit>=0
    os.environ.pop('FCP_RUNTIME_CONFIG',None)
    os.environ['DOC8K_ROOT']=str(args.output_dir.resolve())
    configure()
    if args.stage in ['all','download']:
        if not (ROOT/'protocol.json').exists():bootstrap()
    budget=read(ROOT/'archive/datasets/FCP-20B/source2b/source_READY.json')
    full=[s['shard'] for s in budget['shards'] if s['start_row']<budget['rows']]
    indices=[int(x) for x in args.shards.split(',')] if args.shards else full
    assert indices and len(indices)==len(set(indices)) and all(i in full for i in indices)
    if args.stage in ['all','download']:
        if not (ROOT/'raw_READY.json').exists() or read(ROOT/'raw_READY.json')['rows']<(max(indices)+1)*200000:raw(max_index=max(indices))
        for index in indices:shard(index,(method,))
    if args.stage in ['all','prepare']:
        context=multiprocessing.get_context('spawn')
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers,len(indices)),mp_context=context) as pool:
            for index in pool.map(prepare_worker,[(i,method,args.limit) for i in indices]):
                print('PREPARED_PUBLIC_SHARD',method,index,flush=True)
    if args.stage in ['all','finalize']:
        if args.limit:
            assert 0 in indices,'GPU smoke requires pilot shard 0'
            report=read(shard_root(0,args.limit,method)/'READY.json');assert report['passed']
            save(ROOT/f'{method}_PILOT_READY.json',report)
        else:
            assert indices==full,'Full finalization requires all retained source shards'
            finalize(method)

if __name__=='__main__':preprocessing_main()
