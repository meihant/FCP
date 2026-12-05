"""Recover real facts for the same donor articles used by RandomText."""
import argparse
import ast
import gzip
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from fcp_random_text import pack_ids, text_hash
from fcp_random_triple import POLICY


def main():
    """Run prepare fcp random triple using explicit command-line inputs."""
    from tokenizers import Tokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument('--text-pool', type=Path, required=True)
    ap.add_argument('--tokenizer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--min-documents', type=int, default=10000)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix('.partial.sqlite')
    assert not args.output.exists() and not partial.exists()
    metadata = json.loads(args.text_pool.with_suffix('.manifest.json').read_text())
    assert hashlib.sha256(args.text_pool.read_bytes()).hexdigest() == metadata['pool_sha256']
    tokenizer_sha = hashlib.sha256((args.tokenizer / 'tokenizer.json').read_bytes()).hexdigest()
    assert tokenizer_sha == metadata['tokenizer_sha256']
    tok = Tokenizer.from_file(str(args.tokenizer / 'tokenizer.json'))
    tree = ast.parse((ROOT / 'train_smollm2_ours.py').read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'normalize_facts')
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'original_normalize_facts', 'exec'), namespace)
    normalize_facts = namespace['normalize_facts']
    src = sqlite3.connect(args.text_pool.resolve().as_uri() + '?mode=ro', uri=True)
    sources = src.execute('SELECT DISTINCT source FROM docs ORDER BY source').fetchall()
    db = sqlite3.connect(str(partial))
    # text_hash identifies the donor ARTICLE; text/tokens contain its FACTS.
    db.execute('CREATE TABLE docs (id INTEGER PRIMARY KEY, source TEXT, line INTEGER, text_hash TEXT UNIQUE, text TEXT, ntokens INTEGER, tokens BLOB)')
    count, empty = 0, 0
    for source_index, (source,) in enumerate(sources):
        selected = {line: (i, digest) for i, line, digest in src.execute(
            'SELECT id,line,text_hash FROM docs WHERE source=?', (source,))}
        found = set()
        with gzip.open(source, 'rt', encoding='utf-8') as stream:
            for line, raw in enumerate(stream):
                if line > max(selected):
                    break
                if line not in selected:
                    continue
                row = json.loads(raw)
                i, digest = selected[line]
                assert text_hash(row['text']) == digest
                found.add(line)
                facts = normalize_facts(row.get('facts', ''))
                ids = tok.encode(facts, add_special_tokens=False).ids
                if not ids:
                    empty += 1
                    continue
                db.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?)',
                           (i, source, line, digest, facts, len(ids), pack_ids(ids)))
                count += 1
        assert found == set(selected)
        db.commit()
        print('TRIPLE_POOL', source_index + 1, '/', len(sources), 'documents', count, flush=True)
    stats = db.execute('SELECT COUNT(*),SUM(ntokens),MAX(ntokens) FROM docs').fetchone()
    assert stats[0] == count and count > args.min_documents
    db.close()
    src.close()
    partial.rename(args.output)
    result = dict(documents=count, tokens=stats[1], max_document_tokens=stats[2],
                  empty_facts_skipped=empty, payload='normalized real facts from donor article',
                  identity='text_hash is hash of original donor article, not hash of its facts',
                  policy=POLICY, donor_selection=metadata['policy'].split(';')[0],
                  text_pool=str(args.text_pool), text_pool_sha256=metadata['pool_sha256'],
                  tokenizer_sha256=tokenizer_sha,
                  pool_sha256=hashlib.sha256(args.output.read_bytes()).hexdigest())
    args.output.with_suffix('.manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
