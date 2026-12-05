"""Extract Qwen3 triples from local JSONL or a specified Hugging Face dataset."""
import argparse
from pathlib import Path
from triples_extraction_pipeline.corpus_io import read_jsonl, write_json, write_jsonl
from triples_extraction_pipeline.triple_extraction import TripleExtractor
from triples_extraction_pipeline.text2fact_high_recall import EXTRACTION_SAMPLING


def extract_rows(rows, extractor, text_field, id_field):
    """Preserve source fields and append serialized triples without dropping failed documents."""
    for index, row in enumerate(rows):
        text = row[text_field]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f'Empty source document at row {index}')
        facts = extractor(text)
        yield {**row, **extractor.last_result, 'id': row.get(id_field, str(index)), 'facts': facts}


def main():
    """Stream documents into an atomic JSONL extraction output with source metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--input')
    source.add_argument('--dataset', help='Anonymous HF training dataset or public benchmark ID')
    parser.add_argument('--config', default=None)
    parser.add_argument('--split', default='train')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--text-field', default='text')
    parser.add_argument('--id-field', default='id')
    parser.add_argument('--model', default='Qwen/Qwen3-8B')
    parser.add_argument('--model-revision', default=None)
    parser.add_argument('--device-map', default='auto')
    parser.add_argument('--max-input-length', type=int, default=8192)
    parser.add_argument('--max-new-tokens', type=int, default=2048)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.dataset:
        from datasets import load_dataset
        rows = load_dataset(args.dataset, args.config, split=args.split, revision=args.revision, streaming=True)
    else:
        rows = read_jsonl(args.input)
    extractor = TripleExtractor(args.model,
        tokenizer_kwargs={'revision': args.model_revision},
        model_kwargs={'revision': args.model_revision, 'device_map': args.device_map, 'torch_dtype': 'auto'},
        max_input_length=args.max_input_length, max_new_tokens=args.max_new_tokens)
    write_jsonl(args.output, extract_rows(rows, extractor, args.text_field, args.id_field))
    write_json(args.output.with_suffix('.manifest.json'), vars(args) | {'output': str(args.output),
        'decoding': dict(EXTRACTION_SAMPLING, enable_thinking=False),
        'parser': 'eval.triple_parsing.parse_triples_with_audit',
        'training_deduplication': False,
        'failure_policy': 'fail rather than silently drop documents'})


if __name__ == '__main__':
    main()
