"""Assemble verified facts/text shards and optionally publish a Hugging Face dataset."""
import argparse
import json
from pathlib import Path
from triples_extraction_pipeline.corpus_io import (
    checked_file, code_identity, file_record, read_jsonl, sha256, write_json, write_jsonl)
from triples_extraction_pipeline.triple_extraction import normalize_triples


def validate_record(row):
    """Validate serialized triples and a nonempty passage without rewriting or deduplicating."""
    if not isinstance(row.get('text'), str) or not row['text'].strip():
        raise ValueError('Missing or empty text')
    normalize_triples(row.get('facts'))
    return dict(facts=row['facts'], text=row['text'])


def dataset_card(manifest):
    """Render a Hub-loadable dataset card from measured release counts and source identity."""
    source = manifest['source']['source']
    return f'''---
language:
- en
task_categories:
- text-generation
tags:
- fcp
- fact-conditional-pretraining
configs:
- config_name: default
  data_files:
  - split: train
    path: data/*.jsonl.gz
  features:
  - name: facts
    dtype: string
  - name: text
    dtype: string
---

# FCP pretraining corpus

This release contains **{manifest['records']:,} passage records in {len(manifest['files'])} gzip JSONL shards**.
Each row has exactly two string fields: `facts` (serialized triples) and `text`
(the passage to reconstruct). One row is an extraction chunk, not necessarily
one original document. Order and repeated triples are preserved.

```json
{{"facts":"[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]George Orwell[End]","text":"Nineteen Eighty-Four was written by George Orwell."}}
```

Source: [{source['dataset']}](https://huggingface.co/datasets/{source['dataset']}/tree/{source['revision']}),
configuration `{source['config']}`, split `{source['split']}`, commit `{source['revision']}`.
The source selection and extraction settings are recorded in `manifest.json`,
along with code identity, SHA-256 checksums, compressed sizes, and record counts.
This is a newly generated corpus, not a byte-identical reproduction of the historical 20B release.
Record count is measured; no unmeasured token-budget claim is made.

```python
from datasets import load_dataset
rows = load_dataset("YOUR_ORG/YOUR_DATASET", revision="PUBLISHED_COMMIT_SHA",
                    split="train", streaming=True)
print(next(iter(rows)))
```

FCP uses triples as conditioning and computes reconstruction loss on the passage.
Tokenizer-specific training examples and packs are produced separately by `train/`.
Source passages and model weights retain their upstream terms and attribution;
model-generated triples may contain errors. See the linked source dataset card.
'''


def assemble_corpus(source_dir, extraction_dir, output_dir):
    """Require every source shard to have successful matching extraction before packaging."""
    source_dir, extraction_dir, output_dir = map(Path, [source_dir, extraction_dir, output_dir])
    source_path = source_dir / 'manifest.json'
    source = json.loads(source_path.read_text())
    if source['stage'] != 'source' or source['status'] != 'complete' or not source['files']:
        raise ValueError('Incomplete source manifest')
    expected = {f'train-{i:05d}.json' for i in range(len(source['files']))}
    actual = {p.name for p in (extraction_dir / 'manifests').glob('*.json')}
    if actual != expected:
        raise ValueError(f'Extraction shard coverage mismatch: missing={expected-actual}, extra={actual-expected}')
    receipts = []
    settings = None
    extractor_code = None
    source_hash = sha256(source_path)
    for index, entry in enumerate(source['files']):
        checked_file(source_dir, entry)
        receipt = json.loads((extraction_dir / 'manifests' / f'train-{index:05d}.json').read_text())
        if (receipt['stage'] != 'extraction' or receipt['status'] != 'complete'
                or receipt['shard_index'] != index or receipt['source_manifest_sha256'] != source_hash
                or receipt['source_file'] != entry):
            raise ValueError(f'Failed, stale, or mismatched extraction shard {index}')
        counts = receipt['counts']
        if (counts['errors'] != 0 or counts['successes'] != counts['chunks'] or not counts['chunks']
                or counts['documents'] != entry['records']
                or receipt['output']['records'] != counts['successes'] or receipt['errors']['records'] != 0):
            raise ValueError(f'Incomplete extraction counts in shard {index}')
        errors = checked_file(extraction_dir, receipt['errors'])
        if next(read_jsonl(errors), None) is not None:
            raise ValueError(f'Unresolved extraction errors in shard {index}')
        checked_file(extraction_dir, receipt['output'])
        if settings is not None and (settings != receipt['settings'] or extractor_code != receipt['code']):
            raise ValueError('Extraction settings or source code differ between shards')
        settings, extractor_code = receipt['settings'], receipt['code']
        receipts.append(receipt)
    if source['records'] != sum(entry['records'] for entry in source['files']):
        raise ValueError('Source total does not match its shards')
    output_dir.mkdir(parents=True, exist_ok=False)
    files = []
    for index, receipt in enumerate(receipts):
        path = extraction_dir / receipt['output']['path']

        def public_rows():
            """Project ordered intermediate rows to the two-column public corpus schema."""
            previous_document, previous_chunk = -1, -1
            count = 0
            for row in read_jsonl(path):
                doc, chunk = row['document_index'], row['chunk_index']
                expected_position = ((previous_document, previous_chunk + 1)
                                     if doc == previous_document else (previous_document + 1, 0))
                if (doc, chunk) != expected_position:
                    raise ValueError(f'Missing, repeated, or reordered extraction chunk in shard {index}')
                previous_document, previous_chunk = doc, chunk
                count += 1
                yield validate_record(row)
            if count != receipt['counts']['successes'] or previous_document + 1 != receipt['counts']['documents']:
                raise ValueError(f'Record coverage mismatch in shard {index}')

        target = output_dir / 'data' / f'train-{index:05d}.jsonl.gz'
        count = write_jsonl(target, public_rows())
        files.append(file_record(target, output_dir, count))
    manifest = dict(stage='release', status='complete', schema={'facts': 'string', 'text': 'string'},
                    split='train', records=sum(item['records'] for item in files), files=files,
                    source=source, source_manifest_sha256=source_hash, extraction=receipts,
                    settings=settings, code=code_identity(), deduplication=False)
    write_json(output_dir / 'manifest.json', manifest)
    (output_dir / 'README.md').write_text(dataset_card(manifest), encoding='utf-8')
    return manifest


def validate_release(release_dir):
    """Check all public rows and reject missing, extra, corrupted, or miscounted shards."""
    release_dir = Path(release_dir)
    manifest = json.loads((release_dir / 'manifest.json').read_text())
    if manifest['stage'] != 'release' or manifest['status'] != 'complete' or not manifest['files']:
        raise ValueError('Incomplete release manifest')
    expected = {item['path'] for item in manifest['files']}
    actual = {p.relative_to(release_dir).as_posix() for p in (release_dir / 'data').rglob('*') if p.is_file()}
    if actual != expected or len(expected) != len(manifest['files']):
        raise ValueError('Release contains unlisted or missing data files')
    total = 0
    for entry in manifest['files']:
        path = checked_file(release_dir, entry)
        count = 0
        for row in read_jsonl(path):
            if set(row) != {'facts', 'text'}:
                raise ValueError('Public rows must contain exactly facts and text')
            validate_record(row)
            count += 1
        if count != entry['records']:
            raise ValueError(f'Record count mismatch: {entry["path"]}')
        total += count
    if total != manifest['records']:
        raise ValueError('Total record count mismatch')
    if (release_dir / 'README.md').read_text() != dataset_card(manifest):
        raise ValueError('Dataset card differs from the verified release metadata')
    return manifest


def upload_corpus(release_dir, repo_id, receipt_path, private=False, api=None):
    """Upload only validated release files and save the resulting immutable Hub commit."""
    release_dir = Path(release_dir)
    if Path(receipt_path).resolve().is_relative_to(release_dir.resolve()):
        raise ValueError('Store the upload receipt outside the immutable release directory')
    manifest = validate_release(release_dir)
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type='dataset', private=private, exist_ok=True)
    expected = {entry['path'] for entry in manifest['files']}
    remote = {p for p in api.list_repo_files(repo_id=repo_id, repo_type='dataset') if p.startswith('data/')}
    if remote - expected:
        raise ValueError('Target contains other data shards; use a new dataset repository')
    commit = api.upload_folder(repo_id=repo_id, repo_type='dataset', folder_path=release_dir,
                               allow_patterns=sorted(expected | {'README.md', 'manifest.json'}),
                               commit_message='Publish verified FineWeb facts/text pretraining corpus')
    receipt = dict(repo_id=repo_id, revision=commit.oid, url=commit.commit_url,
                   manifest_sha256=sha256(release_dir / 'manifest.json'), records=manifest['records'])
    write_json(receipt_path, receipt)
    return receipt


def main():
    """Assemble, validate, or explicitly upload a complete pretraining dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--source-dir', required=True, type=Path)
    assemble.add_argument('--extraction-dir', required=True, type=Path)
    assemble.add_argument('--output-dir', required=True, type=Path)
    validate = commands.add_parser('validate')
    validate.add_argument('--release-dir', required=True, type=Path)
    upload = commands.add_parser('upload')
    upload.add_argument('--release-dir', required=True, type=Path)
    upload.add_argument('--repo-id', required=True)
    upload.add_argument('--receipt', required=True, type=Path)
    upload.add_argument('--private', action='store_true')
    args = parser.parse_args()
    if args.command == 'assemble':
        result = assemble_corpus(args.source_dir, args.extraction_dir, args.output_dir)
        print(f'Assembled {result["records"]} records in {len(result["files"])} shards')
    elif args.command == 'validate':
        result = validate_release(args.release_dir)
        print(f'Validated {result["records"]} records')
    else:
        print(json.dumps(upload_corpus(args.release_dir, args.repo_id, args.receipt, args.private), indent=2))


if __name__ == '__main__':
    main()
