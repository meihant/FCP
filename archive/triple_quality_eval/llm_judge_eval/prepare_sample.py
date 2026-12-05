"""Freeze existing triple-quality inputs without extracting new triples or selecting on scores."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from triples_extraction_pipeline.corpus_io import read_jsonl, sha256, write_json, write_jsonl

TRIPLE = re.compile(r'\[Start\](.*?)\[Mid-SR\](.*?)\[Mid-RO\](.*?)\[End\]', re.S)


def prepare_rows(rows):
    """Preserve frozen response/stratum fields; render new valid triples with the original rule."""
    seen = set()
    for index, raw in enumerate(rows):
        row = dict(raw)
        for field in ('facts', 'text'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'Empty/non-string {field} at row {index}; supply a frozen nonempty selection')
        triples = [tuple(x.strip() for x in triple) for triple in TRIPLE.findall(row['facts'])]
        if any(not all(triple) for triple in triples):
            raise ValueError(f'Empty triple field at row {index}')
        malformed = not triples or bool(TRIPLE.sub('', row['facts']).strip())
        if 'response' not in row:
            row['response'] = (row['facts'] if malformed else
                               '\n'.join(f'{s} {r.replace("_", " ")} {o}.' for s, r, o in triples))
        if not isinstance(row['response'], str) or not row['response'].strip():
            raise ValueError(f'Empty judge response at row {index}')
        row.setdefault('user_input', 'Extract all factual information as subject-relation-object triples.')
        if not isinstance(row['user_input'], str):
            raise ValueError('user_input must be a string')
        row.setdefault('id', hashlib.sha256(f'{index}:{row["text"]}:{row["facts"]}'.encode()).hexdigest()[:20])
        if not isinstance(row['id'], str) or not re.fullmatch(r'[A-Za-z0-9_-]+', row['id']) or row['id'] in seen:
            raise ValueError('Sample IDs must be unique filesystem-safe strings')
        seen.add(row['id'])
        row.setdefault('triple_count', len(triples))
        row.setdefault('unique_triple_count', len(set(triples)))
        row.setdefault('word_count', len(row['text'].split()))
        row.setdefault('format_warning', 'nonempty_malformed_output_retained_verbatim' if malformed else None)
        yield row


def main():
    """Validate and freeze caller-selected records for both judges to consume identically."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--input-sha256', help='Required identity when reproducing a frozen experiment')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    digest = sha256(args.input)
    if args.input_sha256 and args.input_sha256 != digest:
        raise ValueError('Input checksum mismatch')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    target = args.output_dir / 'sample.jsonl'
    count = write_jsonl(target, prepare_rows(read_jsonl(args.input)))
    if not count:
        raise ValueError('No selected passages')
    write_json(args.output_dir / 'manifest.json', dict(records=count, input_sha256=digest,
        sample_sha256=sha256(target), preparation_sha256=sha256(__file__),
        selection='All supplied rows in input order; no score selection or triple deduplication',
        response='Existing frozen response retained; otherwise original triple-to-prose rendering'))
    print(f'Prepared {count} passages')


if __name__ == '__main__':
    main()
