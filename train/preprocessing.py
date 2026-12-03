#!/usr/bin/env python3
"""Download pinned FCP/FineWeb data, restore documents, and pack FCP at 8192.

Run from any directory: python train/preprocessing.py --help.
Only trusted, locally generated pickle blocks should be passed to train.py.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import os
import pickle
import random
import re
import time
import urllib.request
from pathlib import Path

from _format import prompt
from _packing import bfd, documents, restore_units, split_units

ARCHIVE = 'meihant/AnonymousModel-mht'
REVISION = 'ae5dbe2dcc94cb47573e7ea47f2ba18e778a0faa'
RAW_REVISION = '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9'
MODEL = 'HuggingFaceTB/SmolLM2-360M'
MODEL_REVISION = 'f8027fd0eaeea54caa13c31d31b9fdc459c38b49'
WINDOW = 8192
SEED = 42
BUFFER_DOCUMENTS = 1000


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def protocol():
    here = Path(__file__).resolve().parent
    return dict(archive=ARCHIVE, revision=REVISION, raw_revision=RAW_REVISION,
                model=MODEL, model_revision=MODEL_REVISION, window=WINDOW,
                seed=SEED, buffer_documents=BUFFER_DOCUMENTS,
                code={name: sha(here / name) for name in
                      ['preprocessing.py', '_packing.py', '_format.py']})


def fetch(url, path, digest=None):
    """Atomic download with receipts; verify an existing payload before reuse."""
    path = Path(path)
    receipt = path.with_name(path.name + '.download.json')
    if path.exists() and receipt.exists():
        old = read(receipt)
        if old['url'] == url and old['bytes'] == path.stat().st_size:
            if sha(path) == (digest or old['sha256']):
                return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.download')
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as response, temp.open('wb') as f:
                while block := response.read(8 * 1024**2):
                    f.write(block)
            actual = sha(temp)
            if digest and actual != digest:
                raise ValueError(f'Checksum mismatch: {path}')
            temp.replace(path)
            save(receipt, dict(url=url, bytes=path.stat().st_size, sha256=actual))
            print('Downloaded', path, flush=True)
            return path
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2**attempt, 30))


def archive(root, name, digest=None):
    return fetch(f'https://huggingface.co/{ARCHIVE}/resolve/{REVISION}/{name}',
                 root / 'archive' / name, digest)


def shared_special_tokens():
    """Same ordered vocabulary additions as the four-baseline experiment."""
    types = sorted(['PERSON', 'NORP', 'FAC', 'ORG', 'GPE', 'LOC', 'PRODUCT',
                    'EVENT', 'WORK_OF_ART', 'LAW', 'LANGUAGE'])
    rng = random.Random(SEED)
    identifiers = []
    while len(identifiers) < 100:
        value = ''.join(rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789') for _ in range(10))
        if value not in identifiers:
            identifiers.append(value)
    return (['<end>', '<FACT>', '</FACT>', '<FACT-q>', '<|im_start|>', '<|im_end|>']
            + [f'<{label}>' for label in types] + [f'<KID_{value}>' for value in identifiers])


def bootstrap(root):
    from transformers import AutoTokenizer
    for name in ['readable/manifest.json', 'source2b/source_READY.json']:
        archive(root, 'datasets/FCP-20B/' + name)
    for name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']:
        fetch(f'https://huggingface.co/{MODEL}/resolve/{MODEL_REVISION}/{name}', root / 'native' / name)
    tok = AutoTokenizer.from_pretrained(root / 'native', local_files_only=True)
    tok.add_special_tokens({'additional_special_tokens': shared_special_tokens()})
    tok.eos_token = '<end>'
    tok.pad_token = '<|endoftext|>'
    tok.save_pretrained(root / 'tokenizer')
    cfg = read(root / 'native/config.json')
    cfg.update(max_position_embeddings=WINDOW, eos_token_id=tok.eos_token_id,
               pad_token_id=tok.pad_token_id, use_cache=False)
    save(root / 'architecture/config.json', cfg)
    save(root / 'protocol.json', protocol())


def raw_download(root, last_shard):
    """Download only the raw prefix needed for the requested source shards."""
    import pyarrow.parquet as pq
    if (root / 'raw_READY.json').exists():
        inventory = read(root / 'raw_READY.json')
        if inventory['revision'] == RAW_REVISION and inventory['rows'] >= (last_shard + 1) * 200000:
            return
    api = read(fetch(f'https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/revision/{RAW_REVISION}',
                     root / 'raw_api.json'))
    names = [x['rfilename'] for x in api['siblings']
             if x['rfilename'].startswith('data/') and x['rfilename'].endswith('.parquet')]
    names.sort(key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', s)])
    entries, offset = [], 0
    for name in names:
        path = fetch(f'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{RAW_REVISION}/{name}',
                     root / 'raw' / name)
        count = pq.ParquetFile(path).metadata.num_rows
        entries.append(dict(path=str(path), start=offset, end=offset + count,
                            sha256=read(path.with_name(path.name + '.download.json'))['sha256']))
        offset += count
        if offset >= (last_shard + 1) * 200000:
            break
    assert offset >= (last_shard + 1) * 200000
    save(root / 'raw_READY.json', dict(rows=offset, files=entries, revision=RAW_REVISION))


def source_rows(root, index, native, count):
    manifest = read(root / 'archive/datasets/FCP-20B/readable/manifest.json')
    entry = next(x for x in manifest['files'] if x['path'] == f'data/train-{index:05d}.jsonl.gz')
    path = archive(root, 'datasets/FCP-20B/readable/' + entry['path'], entry['sha256'])
    with gzip.open(path, 'rt') as f:
        for j, line in enumerate(itertools.islice(f, count)):
            row = json.loads(line)
            assert (row['source_shard'], row['source_row']) == (index, j)
            marker = '<|im_end|>\n<|im_start|>assistant\n'
            assert marker in row['text'], 'Archived FCP prompt was truncated'
            prefix = row['text'].split(marker, 1)[0]
            assert 'Factual triples:\n' in prefix
            yield dict(source_row=j, original=row['original_text'],
                       facts=prefix.split('Factual triples:\n', 1)[1],
                       source_tokens=len(native.encode(row['original_text'].strip(), add_special_tokens=False)))


def render(units, tok, ending):
    # Ordered concatenation: repeated triples are training data, not a set.
    facts = '\n'.join(row['facts'] for row in units)
    prefix = tok.encode(prompt(facts), add_special_tokens=False)
    body = tok.encode(''.join(row['text'] for row in units), add_special_tokens=False)
    suffix = [tok.eos_token_id] if ending else []
    ids = prefix + body + suffix
    assert ids.count(tok.eos_token_id) == int(ending), 'Reserved <end> occurs inside source text'
    return dict(input_ids=ids, labels=[-100] * len(prefix) + body + suffix)


def pack_samples(samples, rng):
    packs = []
    for members in bfd([len(s['input_ids']) for s in samples], WINDOW):
        pack = dict(input_ids=[], labels=[], seq_lengths=[], fragments=[],
                    source_rows=0, source_tokens=0)
        for i in members:
            sample = samples[i]
            for key in ['input_ids', 'labels']:
                pack[key].extend(sample[key])
            pack['seq_lengths'].append(len(sample['input_ids']))
            pack['fragments'].append(sample['fragment'])
            pack['source_rows'] += len(sample['fragment']['source_rows'])
            pack['source_tokens'] += sample['source_tokens']
        assert len(pack['input_ids']) <= WINDOW
        packs.append(pack)
    # Shuffle bins AFTER BFD as well, avoiding a short-pack suffix per buffer.
    rng.shuffle(packs)
    return packs


def prepare(root, index, limit=0):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(root / 'tokenizer', local_files_only=True)
    native = AutoTokenizer.from_pretrained(root / 'native', local_files_only=True)
    budget = read(root / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    shard = next(s for s in budget['shards'] if s['shard'] == index)
    count = min(shard['rows'], budget['rows'] - shard['start_row'])
    assert count > 0
    folder = root / ('pilot' if limit else 'prepared') / f'{index:03d}'
    folder.mkdir(parents=True, exist_ok=True)
    ready = folder / 'READY.json'
    if ready.exists():
        old = read(ready)
        assert old['protocol'] == protocol(), 'Use a new output directory after code/protocol changes'
        assert sha(folder / 'fcp.pkl') == old['sha256']
        return
    audit = dict(complete_documents=0, verified_document_ends=0, incomplete_source_fragments=0,
                 budget_partial_documents=0, source_rows=0, source_tokens=0, fragments=0, split_documents=0)
    buffers, chunks, doc_ids = [], [], set()
    flush_index = 0
    with (folder / 'fcp.pkl.partial').open('wb') as output, gzip.open(folder / 'documents.jsonl.gz', 'wt') as proof:
        def flush():
            nonlocal flush_index
            if not buffers:
                return
            rng = random.Random(SEED + index * 1000003 + flush_index)
            rng.shuffle(buffers)
            packs = pack_samples(buffers, rng)
            offset = output.tell()
            pickle.dump(packs, output, protocol=5)
            chunks.append(dict(path=f'{folder.relative_to(root)}/fcp.pkl', offset=offset, packs=len(packs),
                               source_rows=sum(p['source_rows'] for p in packs),
                               source_tokens=sum(p['source_tokens'] for p in packs)))
            buffers.clear()
            doc_ids.clear()
            flush_index += 1
        source = source_rows(root, index, native, count)
        for doc, units, end in documents(root, index, source, audit):
            # Count original document IDs, including disconnected intervals once.
            if doc['raw_row'] not in doc_ids and len(doc_ids) == BUFFER_DOCUMENTS:
                flush()
            doc_ids.add(doc['raw_row'])
            restore_units(doc, units)
            parts = []
            for sample, group, terminal in split_units(units, lambda g, e: render(g, tok, e), WINDOW, end):
                fragment = dict(doc_id=doc['doc_id'], raw_row=doc['raw_row'], source_shard=index,
                                source_rows=[r['source_row'] for r in group], document_end=terminal,
                                text_sha256=hashlib.sha256(''.join(r['text'] for r in group).encode()).hexdigest(),
                                triples_sha256=hashlib.sha256('\n'.join(r['facts'] for r in group).encode()).hexdigest())
                sample.update(fragment=fragment, source_tokens=sum(r['source_tokens'] for r in group))
                buffers.append(sample)
                parts.append(fragment)
            assert [i for p in parts for i in p['source_rows']] == [r['source_row'] for r in units]
            assert sum(p['document_end'] for p in parts) == int(end)
            audit['source_rows'] += len(units)
            audit['source_tokens'] += sum(r['source_tokens'] for r in units)
            audit['fragments'] += len(parts)
            audit['split_documents'] += int(len(parts) > 1)
            proof.write(json.dumps(dict(doc_id=doc['doc_id'], parts=parts), ensure_ascii=False) + '\n')
            if audit['source_rows'] % 10000 < len(units):
                print('Preprocessing', index, audit, flush=True)
            if limit and audit['source_rows'] >= limit:
                break  # Finish the current original document before pilot stop.
        flush()
    (folder / 'fcp.pkl.partial').replace(folder / 'fcp.pkl')
    assert limit or audit['source_rows'] == count
    save(ready, dict(passed=True, shard=index, pilot=bool(limit), protocol=protocol(),
                     chunks=chunks, audit=audit, sha256=sha(folder / 'fcp.pkl')))
    print('Prepared', index, audit, flush=True)


def finalize(root, indices, pilot=False):
    reports = [read(root / ('pilot' if pilot else 'prepared') / f'{i:03d}' / 'READY.json') for i in indices]
    for report in reports:
        assert report['passed'] and report['protocol'] == protocol()
        assert report['pilot'] == pilot
        assert sha(root / report['chunks'][0]['path']) == report['sha256']
    chunks = [c for report in reports for c in report['chunks']]
    save(root / ('PILOT_READY.json' if pilot else 'READY.json'),
         dict(passed=True, pilot=pilot, method='fcp', protocol=protocol(), chunks=chunks,
              packs=sum(c['packs'] for c in chunks), source_rows=sum(c['source_rows'] for c in chunks),
              source_tokens=sum(c['source_tokens'] for c in chunks),
              audits=[r['audit'] for r in reports], tokenizer='tokenizer', architecture='architecture',
              tokenizer_sha256={name:sha(root / 'tokenizer' / name) for name in
                                ['tokenizer.json','tokenizer_config.json']},
              reusable_model_sizes=['SmolLM2-135M','SmolLM2-360M','SmolLM2-1.7B'],
              payload_sha256={r['chunks'][0]['path']: r['sha256'] for r in reports}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--stage', choices=['all', 'download', 'prepare', 'finalize'], default='all')
    parser.add_argument('--shards', help='Comma-separated source shard IDs; default: all retained 20B shards')
    parser.add_argument('--limit', type=int, default=0, help='Pilot source rows per shard, rounded up to a document boundary')
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if args.stage in ['all', 'download']:
        bootstrap(root)
    budget = read(root / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    selected = ([int(i) for i in args.shards.split(',')] if args.shards else
                [s['shard'] for s in budget['shards'] if s['start_row'] < budget['rows']])
    assert selected and len(selected) == len(set(selected)) and selected == sorted(selected)
    if args.stage in ['all', 'download']:
        raw_download(root, max(selected))
        manifest = read(root / 'archive/datasets/FCP-20B/readable/manifest.json')
        for index in selected:
            entry = next(x for x in manifest['files'] if x['path'] == f'data/train-{index:05d}.jsonl.gz')
            archive(root, 'datasets/FCP-20B/readable/' + entry['path'], entry['sha256'])
    if args.stage in ['all', 'prepare']:
        for index in selected:
            prepare(root, index, args.limit)
    if args.stage in ['all', 'finalize']:
        finalize(root, selected, bool(args.limit))


if __name__ == '__main__':
    main()
