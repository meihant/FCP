"""Stream a pinned FineWeb sample into ordered source JSONL shards."""
import argparse
from itertools import islice
from pathlib import Path
from triples_extraction_pipeline.corpus_io import code_identity, file_record, write_json, write_jsonl


def sample_rows(rows, output, source, max_documents=1000, documents_per_shard=200000):
    """Save a deterministic prefix of source rows and return a completed manifest."""
    if max_documents != -1 and max_documents <= 0:
        raise ValueError('max_documents must be positive or -1 for the whole split')
    if documents_per_shard <= 0:
        raise ValueError('documents_per_shard must be positive')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    selected = rows if max_documents == -1 else islice(rows, max_documents)

    def records():
        """Keep upstream identity and source order without filtering or deduplication."""
        for index, row in enumerate(selected):
            if not isinstance(row.get('text'), str) or not row['text'].strip():
                raise ValueError(f'Empty or non-string text at source row {index}')
            yield dict(id=str(row.get('id', index)), source_row=index, text=row['text'])

    iterator = iter(records())
    files = []
    total = 0
    while True:
        first = next(iterator, None)
        if first is None:
            break

        def shard_rows():
            """Yield one bounded shard from the shared source iterator."""
            yield first
            yield from islice(iterator, documents_per_shard - 1)

        path = output / 'data' / f'fineweb-{len(files):05d}.jsonl.gz'
        count = write_jsonl(path, shard_rows())
        files.append(file_record(path, output, count))
        total += count
    if not total:
        raise ValueError('Source selection produced no documents')
    manifest = dict(stage='source', status='complete', source=source, records=total, files=files,
                    selection=dict(policy='ordered prefix; no shuffle, filter or deduplication',
                                   max_documents=max_documents, documents_per_shard=documents_per_shard),
                    code=code_identity())
    write_json(output / 'manifest.json', manifest)
    return manifest


def main():
    """Resolve an immutable Hub revision and stream the selected FineWeb configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', default='HuggingFaceFW/fineweb-edu')
    parser.add_argument('--config', default='sample-10BT')
    parser.add_argument('--revision', default='main')
    parser.add_argument('--split', default='train')
    parser.add_argument('--max-documents', type=int, default=1000)
    parser.add_argument('--documents-per-shard', type=int, default=200000)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    from datasets import load_dataset
    from huggingface_hub import HfApi
    revision = HfApi().dataset_info(args.dataset, revision=args.revision).sha
    rows = load_dataset(args.dataset, args.config, revision=revision, split=args.split, streaming=True)
    source = dict(dataset=args.dataset, config=args.config, split=args.split, revision=revision)
    manifest = sample_rows(rows, args.output_dir, source, args.max_documents, args.documents_per_shard)
    print(f'Saved {manifest["records"]} documents in {len(manifest["files"])} shards; revision={revision}')


if __name__ == '__main__':
    main()
