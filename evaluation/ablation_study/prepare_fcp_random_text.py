"""Build a documented, stratified donor pool from the existing training corpus."""
import argparse
import gzip
import hashlib
import json
import random
import sqlite3
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fcp_random_text import pack_ids, text_hash


def main():
    """Run prepare fcp random text using explicit command-line inputs."""
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--scan-per-shard', type=int, default=2048)
    ap.add_argument('--keep-per-shard', type=int, default=256)
    ap.add_argument('--corpus-manifest', type=Path, help='Optional frozen shard size manifest')
    ap.add_argument('--min-documents', type=int, default=10000)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assert not args.output.exists()
    partial = args.output.with_suffix('.partial.sqlite')
    assert not partial.exists()
    tokenizer = Tokenizer.from_file(str(args.tokenizer / 'tokenizer.json'))
    special = {t['id'] for t in json.loads((args.tokenizer / 'tokenizer.json').read_text())['added_tokens'] if t['special']}
    files = sorted(args.corpus.glob('*.jsonl.gz'))
    if not files:
        raise ValueError('No compressed JSONL shards found')
    if args.corpus_manifest:
        old = json.loads(args.corpus_manifest.read_text())
        sizes = {Path(r['path']).name: r['bytes'] for r in old['shards']}
        assert {p.name for p in files} == set(sizes)
        assert all(p.stat().st_size == sizes[p.name] for p in files)
    db = sqlite3.connect(str(partial))
    db.execute('CREATE TABLE docs (id INTEGER PRIMARY KEY, source TEXT, line INTEGER, text_hash TEXT UNIQUE, text TEXT, ntokens INTEGER, tokens BLOB)')
    n = 0
    sources = []
    for shard, path in enumerate(files):
        rng = random.Random(42 + shard)
        reservoir = []
        seen = 0
        with gzip.open(str(path), 'rt', encoding='utf-8') as f:
            for line, raw in enumerate(f):
                if line >= args.scan_per_shard:
                    break
                row = json.loads(raw)
                text = str(row.get('text', '')).strip()
                if not text:
                    continue
                item = (line, text)
                seen += 1
                if len(reservoir) < args.keep_per_shard:
                    reservoir.append(item)
                else:
                    j = rng.randrange(seen)
                    if j < len(reservoir):
                        reservoir[j] = item
        encodings = tokenizer.encode_batch([text for _, text in reservoir], add_special_tokens=False)
        for (line, text), encoded in zip(reservoir, encodings):
            ids = encoded.ids
            if not ids or any(i in special for i in ids):
                continue
            cursor = db.execute('INSERT OR IGNORE INTO docs VALUES (NULL,?,?,?,?,?,?)',
                               (str(path), line, text_hash(text), text, len(ids), pack_ids(ids)))
            n += cursor.rowcount
        db.commit()
        sources.append(dict(path=str(path), bytes=path.stat().st_size, scanned=seen))
        print('POOL', shard + 1, '/', len(files), 'documents', n, flush=True)
    db.execute('CREATE INDEX lengths ON docs(ntokens,id)')
    db.commit()
    count, tokens, max_tokens = db.execute('SELECT COUNT(*),SUM(ntokens),MAX(ntokens) FROM docs').fetchone()
    assert count > args.min_documents and max_tokens > 0
    db.close()
    partial.rename(args.output)
    metadata = dict(documents=count, tokens=tokens, max_document_tokens=max_tokens,
                    policy=f'seed-42 reservoir of {args.keep_per_shard} documents from first {args.scan_per_shard} rows of each of {len(files)} training shards; not uniform over full corpus; continuous token windows from different nonduplicate donors, joined by newlines when a slot exceeds available document lengths; exact token-length matching',
                    tokenizer_sha256=hashlib.sha256((args.tokenizer / 'tokenizer.json').read_bytes()).hexdigest(),
                    pool_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(), sources=sources)
    args.output.with_suffix('.manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({k:v for k,v in metadata.items() if k != 'sources'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
