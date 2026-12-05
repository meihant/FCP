"""Command-line text and triple inference through the shared FCP pipeline."""
import argparse
import json
import os
from pathlib import Path
import sys

from eval.generation import FCPPipeline
from eval.share import resolve_model_directory, write_json


def parse_args(argv=None):
    """Parse one evidence input and the completion prefix without loading models."""
    parser = argparse.ArgumentParser(description=__doc__)
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument('--evidence-text', help='Raw evidence; Qwen3 extracts triples on a second GPU')
    evidence.add_argument('--evidence-triples', help='Serialized [Start]...[End] triples; one GPU')
    parser.add_argument('--question', default='', help='Question guiding extraction from text')
    parser.add_argument('--completion', required=True, help='Answer prefix to complete')
    parser.add_argument('--model', default='anonymous-review-0/FCP-360M')
    parser.add_argument('--extractor', default='Qwen/Qwen3-8B')
    parser.add_argument('--work-dir', type=Path,
                        default=Path(os.environ.get('FCP_WORK_DIR', Path(__file__).resolve().parents[2] / 'fcp-work')))
    parser.add_argument('--output', type=Path, help='Optional result JSON')
    args = parser.parse_args(argv)
    if not args.completion.strip():
        parser.error('--completion must be nonempty')
    if args.evidence_text is not None and (not args.evidence_text.strip() or not args.question.strip()):
        parser.error('Text evidence requires nonempty --evidence-text and --question')
    if args.evidence_triples is not None:
        from triples_extraction_pipeline.triple_extraction import normalize_triples
        try:
            args.evidence_triples = normalize_triples(args.evidence_triples)
        except ValueError as error:
            parser.error(str(error))
    return args


def run(args):
    """Resolve the required models and generate one answer with unchanged pipeline semantics."""
    work = args.work_dir.expanduser().resolve()
    for variable, directory in [('HF_HOME', 'cache/huggingface'), ('VLLM_CACHE_ROOT', 'cache/vllm'), ('TMPDIR', 'tmp')]:
        folder = work / directory
        folder.mkdir(parents=True, exist_ok=True)
        os.environ[variable] = str(folder)
    cache = work / 'cache/huggingface/hub'
    model = resolve_model_directory(args.model, cache_dir=cache)
    text_mode = args.evidence_text is not None
    extractor = resolve_model_directory(args.extractor, cache_dir=cache) if text_mode else None
    record = dict(source_id='cli', context=args.evidence_text or '',
                  question=args.question, completion=args.completion)
    if not text_mode:
        record['triples'] = args.evidence_triples
    with FCPPipeline.from_pretrained(model, extractor_model=extractor, records=[record],
                                    reuse_triples=not text_mode) as pipeline:
        result = pipeline.generate_batch([record], max_new_tokens=32, return_details=True)[0]
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def main(argv=None):
    """Run simple inference, retaining the existing benchmark CLI for --config callers."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(value == '--config' or value.startswith('--config=') for value in argv):
        from eval.benchmark import main as benchmark_main
        return benchmark_main(argv)
    return run(parse_args(argv))
