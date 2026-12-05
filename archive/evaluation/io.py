"""Portable JSONL input/output and content fingerprints for experiment artifacts."""
import gzip
import hashlib
import json
from pathlib import Path


def read_jsonl(path):
    """Yield JSON objects from a UTF-8 plain or gzip-compressed JSONL file."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows):
    """Write records atomically and create the destination's parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def write_json(path, value):
    """Write an indented, finite JSON value to a caller-selected destination."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def sha256(path):
    """Compute a file's SHA-256 without loading the entire file into memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def unique_ids(rows):
    """Reject missing or repeated record IDs before pairing model predictions."""
    ids = [str(row['id']) for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate record IDs')
    return ids
