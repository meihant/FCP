"""Reuse input-bound FCP extraction results, including completed empty results."""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import uuid

from eval.share import EVALUATION_ROOT, hash_file, read_json


def _digest(value):
    """Hash a canonical JSON value for cache identity and corruption checks."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _input(row):
    """Bind evidence, original query and completion without using reference labels."""
    return {key: row.get(key, '') for key in ('source_id', 'context', 'question', 'completion')}


def _policy():
    """Invalidate extraction caches when the extractor implementation or policy changes."""
    return dict(version=1, implementation=hash_file(EVALUATION_ROOT / 'query_guided_triple_extraction_pipeline.py'),
                parser=hash_file(EVALUATION_ROOT / 'triple_parsing.py'),
                extraction=read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['extraction'])


def _model(extractor):
    """Record the local extractor's configuration and weight identity, without loading it."""
    if extractor is None:
        return None
    from eval.generation import get_model_identity
    return get_model_identity(extractor)


def _read(folder, extractor):
    """Validate a cache snapshot; absent files are misses and corrupt caches fail closed."""
    path = Path(folder) / 'triples.json'
    if not path.exists():
        return dict(policy=_policy(), model=_model(extractor), entries={})
    envelope = read_json(path)
    data = envelope['data']
    if _digest(data) != envelope['sha256'] or data['policy'] != _policy():
        raise ValueError('FCP triple cache is corrupt or uses a different extraction policy')
    if extractor is not None and data['model'] != _model(extractor):
        raise ValueError('FCP triple cache belongs to a different extractor')
    return data


def load_cached_triples(rows, folder, *, extractor=None, reuse_triples=True):
    """Return copied records with matching triples; miss/None triggers later extraction.

    Empty strings are hits. Disabling reuse ignores both supplied and disk triples.
    The cache contains no answers, aliases or evaluation labels.
    """
    rows = [dict(row) for row in rows]
    if not reuse_triples:
        for row in rows:
            for key in ('triples', 'fallback_to_raw', 'extraction_failed', 'extraction_recovered',
                        'extraction_failure_reasons', 'output_exhausted', '_pipeline_extraction'):
                row.pop(key, None)
        return rows
    entries = _read(folder, extractor)['entries'] if folder is not None else {}
    for row in rows:
        if row.get('triples') is None:
            row.pop('triples', None)
        elif not isinstance(row.get('triples'), str):
            raise ValueError('Cached triples must be a string or None')
        if 'triples' in row:
            continue
        entry = entries.get(_digest(_input(row)))
        if entry is not None:
            if entry['input'] != _input(row) or not isinstance(entry['triples'], str):
                raise ValueError('Invalid FCP triple cache entry')
            row['triples'] = entry['triples']
    return rows


def save_cached_triples(rows, answers, folder, *, extractor):
    """Atomically merge extracted results and their audits without overwriting other inputs."""
    if folder is None:
        return
    if len(rows) != len(answers):
        raise ValueError('Extraction cache rows/results differ')
    updates = {}
    for row, answer in zip(rows, answers):
        if answer.get('reused_triples') or 'extraction' not in answer:
            continue
        if not isinstance(answer.get('triples'), str):
            raise ValueError('Extracted result has no string triples')
        updates[_digest(_input(row))] = dict(input=_input(row), triples=answer['triples'],
                                            extraction=answer['extraction'])
    if not updates:
        return
    if extractor is None:
        raise ValueError('Saving extracted triples requires extractor identity')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'cache.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = _read(folder, extractor)
        data['entries'].update(updates)
        temporary = folder / ('.triples-' + uuid.uuid4().hex + '.json')
        try:
            temporary.write_text(json.dumps(dict(data=data, sha256=_digest(data)), ensure_ascii=False))
            temporary.replace(folder / 'triples.json')
        finally:
            temporary.unlink(missing_ok=True)
