"""Extract corpus shards from a pinned FineWeb source manifest."""
import argparse
import asyncio
import json
from pathlib import Path
from triples_extraction_pipeline.corpus_io import (
    atomic_jsonl, checked_file, code_identity, file_record, read_jsonl, sha256, write_json, write_row)
from triples_extraction_pipeline.text2fact_high_recall import EXTRACTION_SAMPLING, VLLMBatchGenerator
from triples_extraction_pipeline.triple_extraction import normalize_triples


def chunk_text_by_sentence(text, tokenizer, max_tokens=512, segmenter=None):
    """Yield sentence-aware chunks, checking the token count of each joined passage."""
    if max_tokens <= 0:
        raise ValueError('max_tokens must be positive')
    text = text.strip()
    if not text:
        raise ValueError('Empty source text')
    if len(tokenizer.encode(text, add_special_tokens=False)) <= max_tokens:
        yield text
        return
    if segmenter is None:
        import pysbd
        segmenter = pysbd.Segmenter(language='en', clean=False)
    current = ''
    for sentence in segmenter.segment(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        token_ids = tokenizer.encode(sentence, add_special_tokens=False)
        if len(token_ids) > max_tokens:
            if current:
                yield current
                current = ''
            for start in range(0, len(token_ids), max_tokens):
                part = tokenizer.decode(token_ids[start:start + max_tokens], skip_special_tokens=True).strip()
                if not part or len(tokenizer.encode(part, add_special_tokens=False)) > max_tokens:
                    raise ValueError('Token-split round trip exceeds the limit or produces empty text')
                yield part
        else:
            joined = current + ' ' + sentence if current else sentence
            if len(tokenizer.encode(joined, add_special_tokens=False)) > max_tokens:
                yield current
                current = sentence
            else:
                current = joined
    if current:
        yield current


async def extract_shard(source_dir, source_manifest, shard_index, output_dir, generator,
                        tokenizer, settings, batch_size=64, max_tokens=512, overwrite=False):
    """Extract one complete source shard, preserving identity and recording every failure."""
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    output_dir = Path(output_dir)
    entry = source_manifest['files'][shard_index]
    source = checked_file(source_dir, entry)
    stem = f'train-{shard_index:05d}'
    receipt = output_dir / 'manifests' / (stem + '.json')
    target = output_dir / 'data' / (stem + '.jsonl.gz')
    errors = output_dir / 'errors' / (stem + '.jsonl.gz')
    if not overwrite and any(p.exists() for p in [receipt, target, errors]):
        raise FileExistsError(f'{stem} exists; inspect it before using --overwrite')
    receipt.unlink(missing_ok=True)
    counts = dict(documents=0, chunks=0, successes=0, errors=0)
    batch = []
    with atomic_jsonl(target) as fout, atomic_jsonl(errors) as ferr:
        async def flush_batch():
            """Persist all results in order, refusing incomplete or mismatched batches."""
            if not batch:
                return
            results = await generator([item['text'] for item in batch])
            if len(results) != len(batch):
                raise ValueError('Extraction backend returned an incomplete batch')
            for item, result in zip(batch, results):
                if result.get('text') != item['text']:
                    raise ValueError('Extraction backend changed source passage order')
                if 'error' not in result:
                    try:
                        normalize_triples(result.get('facts'))
                    except ValueError as error:
                        result = dict(result, error=str(error))
                if 'error' in result:
                    write_row(ferr, dict(result, **item))
                    counts['errors'] += 1
                else:
                    write_row(fout, dict(result, **item))
                    counts['successes'] += 1
            batch.clear()

        for document_index, row in enumerate(read_jsonl(source)):
            counts['documents'] += 1
            for chunk_index, text in enumerate(chunk_text_by_sentence(row['text'], tokenizer, max_tokens)):
                batch.append(dict(source_id=row['id'], source_row=row['source_row'],
                                  document_index=document_index, chunk_index=chunk_index, text=text))
                counts['chunks'] += 1
                if len(batch) >= batch_size:
                    await flush_batch()
            if counts['documents'] % 1000 == 0:
                print(stem, counts, flush=True)
        await flush_batch()
    if counts['documents'] != entry['records'] or not counts['chunks']:
        raise ValueError('Source count mismatch or empty extraction')
    manifest = dict(stage='extraction', status='complete' if not counts['errors'] else 'failed',
                    shard_index=shard_index, source_manifest_sha256=sha256(Path(source_dir) / 'manifest.json'),
                    source_file=entry, counts=counts, settings=settings, code=code_identity(),
                    output=file_record(target, output_dir, counts['successes']),
                    errors=file_record(errors, output_dir, counts['errors']))
    write_json(receipt, manifest)
    return manifest


async def main():
    """Process all source shards or one array-worker shard with a pinned Qwen tokenizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--shard-index', type=int)
    parser.add_argument('--model', default='Qwen/Qwen3-8B')
    parser.add_argument('--model-revision', required=True, help='Same immutable Hub revision served by vLLM')
    parser.add_argument('--api-url', default='http://127.0.0.1:8000')
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--max-tokens-per-chunk', type=int, default=512)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--max-concurrency', type=int, default=64)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    from huggingface_hub import HfApi
    revision = HfApi().model_info(args.model, revision=args.model_revision).sha
    if revision != args.model_revision:
        raise ValueError('--model-revision must be the immutable commit SHA used by the server')
    manifest = json.loads((args.source_dir / 'manifest.json').read_text())
    if manifest['stage'] != 'source' or manifest['status'] != 'complete':
        raise ValueError('Source manifest is incomplete')
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=revision)
    generator = VLLMBatchGenerator(args.api_url, args.model, tokenizer=tokenizer,
                                    max_new_tokens=args.max_new_tokens, max_concurrency=args.max_concurrency)
    settings = dict(model=args.model, model_revision=revision, tokenizer=args.model,
                    tokenizer_revision=revision, max_tokens_per_chunk=args.max_tokens_per_chunk,
                    max_new_tokens=args.max_new_tokens, enable_thinking=False,
                    training_deduplication=False, parser='eval.triple_parsing.parse_triples_with_audit',
                    **EXTRACTION_SAMPLING)
    indices = [args.shard_index] if args.shard_index is not None else range(len(manifest['files']))
    failed = False
    for index in indices:
        if index < 0 or index >= len(manifest['files']):
            raise ValueError('shard-index is outside the source manifest')
        result = await extract_shard(args.source_dir, manifest, index, args.output_dir, generator,
                                     tokenizer, settings, args.batch_size, args.max_tokens_per_chunk, args.overwrite)
        failed |= result['status'] != 'complete'
        print(json.dumps(dict(shard=index, status=result['status'], counts=result['counts'])), flush=True)
    if failed:
        raise SystemExit('Extraction errors remain; inspect errors/ and rerun the affected shards')


if __name__ == '__main__':
    asyncio.run(main())
