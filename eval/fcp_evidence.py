"""Completion-guided evidence preparation and prompt construction for FCP."""
import json
from pathlib import Path

from eval.factoid_qa_eval.prepare_dataset import build_runtime_records, load_benchmark_arguments
from eval.query_guided_triple_extraction_pipeline import QueryGuidedTripleExtractor
from eval.share import EVALUATION_ROOT, read_json, representation_receipt, representation_index
from eval.triple_cache import load_cached_triples, save_cached_triples
from train.preprocessing import build_reconstruction_prompt


def completion_extraction_input(row):
    """Pass only evidence, the answer prefix and routing IDs to the existing extractor."""
    if not isinstance(row.get('completion'), str) or not row['completion'].strip():
        raise ValueError('FCP extraction requires a nonempty completion')
    return {key: row[key] for key in ('source_id', 'context', 'completion',
                                      '_pipeline_position', '_pipeline_triples_reused') if key in row}


def build_prompt(row, *, force_raw=False):
    """Use the reconstruction template with triples or fall back to the whole evidence."""
    triples = row.get('triples') or ''
    if force_raw or row.get('fallback_to_raw') or not triples.strip():
        return build_reconstruction_prompt('') + row['context'] + '\n\n' + row['completion']
    return build_reconstruction_prompt(triples) + row['completion']


def prepare_inputs(rows, tokenizer, budget, window):
    """Encode FCP prompts. Retry overflowing triples with raw evidence without truncation."""
    prepared = []
    for source in rows:
        row = dict(source, input_overflow_fallback=False)
        ids = tokenizer.encode(build_prompt(row), add_special_tokens=True)
        if len(ids) > window - budget:
            row.update(fallback_to_raw=True, input_overflow_fallback=True)
            ids = tokenizer.encode(build_prompt(row, force_raw=True), add_special_tokens=True)
        if not 0 < len(ids) <= window - budget:
            raise AssertionError((row['source_id'], 'input overflow: no truncation or item dropping'))
        prepared.append(dict(row, ids=ids))
    return prepared


def load_evidence_representations(args, rows, receipt, out=None):
    """Join only completed extractions whose source and completion policy match."""
    folder = args.representations if getattr(args, 'reuse_triples', True) else None
    if folder is None:
        return rows, None
    proof = representation_receipt(folder, args, receipt)
    policy = read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['extraction']
    if proof.get('chunk_tokenizer_sha256') != policy['chunk_tokenizer_sha256']:
        raise ValueError('FCP representations use an older chunk tokenizer')
    if proof.get('extraction_cue') != 'completion':
        raise ValueError('Use a completion-guided cache or run with --extractor')
    if proof.get('merge_policy') != policy['merge_policy']:
        raise ValueError('FCP representations use an older merge policy')
    index = representation_index(folder, proof)
    selected = []
    for row in rows:
        rep = index.get(row['source_id'], row)
        for key in ('context', 'completion', 'target', 'answers', 'required_alias_groups'):
            if rep[key] != row[key]:
                raise ValueError('FCP input mismatch: ' + key)
        selected.append(dict(rep, completion_version=receipt['completion_version']))
    return selected, None


def prepare_evidence(args, rows, receipt):
    """Exclude original questions before both triple-cache lookup and extraction."""
    selected, _ = load_evidence_representations(args, rows, receipt)
    return [{key: value for key, value in row.items() if key != 'question'} for row in selected]


def cache_folder(root, dataset):
    """Accept a cache root or a single existing dataset cache."""
    root = Path(root).expanduser()
    return root if (root / 'triples.json').is_file() else root / dataset


def load_triples(args, rows, receipt):
    """Join only completion-guided triples and reject incomplete evaluation inputs."""
    rows = prepare_evidence(args, rows, receipt)
    rows = load_cached_triples(rows, cache_folder(args.triple_cache, args.dataset),
                               extractor=args.extractor, reuse_triples=args.reuse_triples)
    missing = sum(row.get('triples') is None for row in rows)
    if missing:
        raise ValueError(f'{args.dataset}: {missing} missing triples. Run --prepare-only with --extractor first.')
    return rows


def prepare_triples(args, datasets, *, loader=None):
    """Prepare all selected datasets with one extractor, keeping completed empty results."""
    if len(datasets) > 1 and (args.triple_cache / 'triples.json').is_file():
        raise ValueError('Use a cache root with a subdirectory per dataset.')
    extractor = None
    try:
        for dataset in datasets:
            public, receipt = (loader or load_benchmark_arguments)(args, dataset)
            rows = build_runtime_records(public, receipt['completion_version'])
            inputs = [completion_extraction_input(row) for row in rows]
            folder = cache_folder(args.triple_cache, dataset)
            cached = load_cached_triples(inputs, folder, extractor=args.extractor,
                                         reuse_triples=args.reuse_triples)
            pending = [row for row in cached if row.get('triples') is None]
            print(json.dumps(dict(dataset=dataset, records=len(rows), cached=len(rows)-len(pending),
                                  missing=len(pending), required_gpus=1)), flush=True)
            if args.plan or not pending:
                continue
            if args.extractor is None:
                raise ValueError('Set FCP_EXTRACTOR or pass --extractor to extract missing triples.')
            if extractor is None:
                extractor = QueryGuidedTripleExtractor(args.extractor)
                extractor.load_resident(batch_size=args.extraction_batch_size)
            extracted, attempts, mapping, _ = extractor.extract_batch(pending)
            if [r['source_id'] for r in extracted] != [r['source_id'] for r in pending]:
                raise ValueError('Missing or reordered extraction results')
            answers = []
            for row in extracted:
                keys = mapping[row['source_id']]
                audit = dict(chunk_ids=keys, attempts={key: attempts[key] for key in keys})
                answers.append(dict(triples=row['triples'], extraction=audit))
            save_cached_triples(pending, answers, folder, extractor=args.extractor)
            print(f'{dataset}: saved {len(answers)} extractions to {folder}', flush=True)
    finally:
        if extractor is not None:
            extractor.close()
