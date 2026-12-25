"""Cache official fact-span annotations independently of the answer checkpoint."""
import json

from eval import share
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records, load_benchmark_arguments


def annotation_folder(root, dataset):
    """Accept either one completed dataset or the shared annotation root."""
    return root if (root / 'READY.json').is_file() else root / dataset / 'colmlm'


def vendor_identity(source):
    """Record the Python sources used for annotation and retrieval."""
    return {str(p.relative_to(source)): share.hash_file(p) for p in sorted(source.rglob('*.py'))}


def read_annotations(folder, args, rows, receipt):
    """Verify the dataset, annotator, code and exact evidence before returning aligned text."""
    proof = share.representation_receipt(folder, args, receipt)
    if args.annotator_model and proof['annotator'] != share.get_model_identity(args.annotator_model):
        raise ValueError('Co-LMLM annotations use another annotator')
    if args.vendor_src and proof['vendor'] != vendor_identity(args.vendor_src):
        raise ValueError('Co-LMLM annotation source changed')
    index = share.representation_index(folder, proof)
    if len(index) != len(rows) or index.keys() != {r['source_id'] for r in rows}:
        raise ValueError('Co-LMLM annotation IDs do not match the dataset')
    texts = []
    for row in rows:
        item = index[row['source_id']]
        if item['context_sha256'] != share.hash_json(row['context']) or not isinstance(item['annotated_text'], str):
            raise ValueError('Co-LMLM annotation does not match the evidence')
        texts.append(item['annotated_text'])
    return texts


def prepare_annotations(args, datasets, load_annotator, *, loader=None):
    """Inspect caches or annotate missing datasets with a single official span model."""
    root = args.representations
    if root and len(datasets) > 1 and (root / 'READY.json').is_file():
        raise ValueError('Use a cache root for multiple datasets')
    annotator = None
    for dataset in datasets:
        args.dataset = dataset
        public, receipt = (loader or load_benchmark_arguments)(args, dataset)
        rows = build_runtime_records(public, receipt['completion_version'])
        folder = annotation_folder(root, dataset) if root else None
        cached = 0
        if folder and (folder / 'READY.json').is_file():
            cached = len(read_annotations(folder, args, rows, receipt))
        print(json.dumps(dict(dataset=dataset, records=len(rows), cached=cached,
                              missing=len(rows) - cached, required_gpus=1)), flush=True)
        if args.plan or cached == len(rows):
            continue
        if not args.vendor_src or not args.annotator_model:
            raise ValueError('Missing annotations require --vendor-src and --annotator-model')
        if annotator is None:
            annotator = load_annotator(args.vendor_src, args.annotator_model)
        from baseline.colmlm.retrieval import annotate_contexts
        records = []
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            texts = annotate_contexts(annotator, [r['context'] for r in batch],
                                      [dataset + ':' + r['source_id'] for r in batch])
            records.extend(dict(source_id=r['source_id'], context_sha256=share.hash_json(r['context']),
                                annotated_text=text) for r, text in zip(batch, texts, strict=True))
        share.write_json(folder / 'rows.json', records)
        share.write_json(folder / 'READY.json', dict(
            passed=True, dataset=dataset, method='colmlm', n=len(rows),
            data_sha256=receipt['data_sha256'], sha256=share.hash_file(folder / 'rows.json'),
            annotator=share.get_model_identity(args.annotator_model), vendor=vendor_identity(args.vendor_src)))
        print(f'{dataset}: saved {len(records)} annotations to {folder}', flush=True)
