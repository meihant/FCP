"""Streaming corpus I/O, deterministic shards, and provenance fingerprints."""
from contextlib import contextmanager
import gzip
import hashlib
import io
import json
from pathlib import Path
import subprocess


def sha256(path):
    """Return the SHA-256 of a file without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    """Yield objects from plain or gzip JSONL, rejecting malformed records."""
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for index, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f'{path}:{index}: blank record')
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path}:{index}: expected a JSON object')
            yield row


@contextmanager
def atomic_jsonl(path):
    """Yield a text writer; publish only on success, with deterministic gzip headers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as raw:
            if path.suffix == '.gz':
                with gzip.GzipFile(filename='', mode='wb', fileobj=raw, mtime=0) as compressed:
                    with io.TextIOWrapper(compressed, encoding='utf-8', newline='\n') as stream:
                        yield stream
            else:
                with io.TextIOWrapper(raw, encoding='utf-8', newline='\n') as stream:
                    yield stream
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_row(stream, row):
    """Write one finite JSON object to an open text stream."""
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def write_jsonl(path, rows):
    """Atomically write an iterable of records and return its count."""
    count = 0
    with atomic_jsonl(path) as stream:
        for row in rows:
            write_row(stream, row)
            count += 1
    return count


def write_json(path, value):
    """Atomically save JSON metadata, creating its parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def file_record(path, root, records):
    """Describe a completed shard with a relative path, count, size, and checksum."""
    path = Path(path)
    return dict(path=path.relative_to(root).as_posix(), records=records,
                bytes=path.stat().st_size, sha256=sha256(path))


def checked_file(root, record):
    """Resolve a manifest file inside root and verify its size and checksum."""
    root = Path(root).resolve()
    path = (root / record['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Manifest path escapes its artifact directory')
    if path.stat().st_size != record['bytes'] or sha256(path) != record['sha256']:
        raise ValueError(f'Checksum mismatch: {record["path"]}')
    return path


def code_identity():
    """Record the Git commit and actual source hashes, including uncommitted edits."""
    root = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    paths = sorted(Path(__file__).parent.glob('*.py'))
    paths.extend(root / 'eval' / name for name in
                 ('triple_parsing.py', 'query_guided_triple_extraction_pipeline.py'))
    return dict(commit=commit, files={p.relative_to(root).as_posix(): sha256(p) for p in paths})
