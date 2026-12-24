"""Generate and score FCP or Vanilla responses with a shared configuration."""
import argparse
import os
import sys
from functools import partial
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import share
from eval.baseline_cli import build_parser, dispatch_batch, print_examples, resolve_runs
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
from eval.fcp_evidence import (
    build_prompt, load_evidence_representations, load_triples, prepare_inputs, prepare_triples,
)
from inference import FCPPipeline

# Preserve the existing API for matrix evaluation and pipeline callers.
from eval.run_inference import (
    add_fcp_arguments, fcp_pipeline_options, generate_benchmark_answers,
    generate_fcp_predictions, record_fcp_answer_repeats,
)


CONFIG = dict(
    method="fcp",  # "fcp" uses cached triples. "vanilla" uses raw evidence.
    checkpoint=os.getenv("MODEL"),  # Models root or a checkpoint for the selected method.
    out=os.getenv("OUT"),           # Output root with one subdirectory per dataset.
    triple_cache=os.getenv("FCP_TRIPLE_CACHE"),  # Shared across answer models.
    extractor=os.getenv("FCP_EXTRACTOR"),        # Local Qwen3-8B directory for preparation.
    extraction_batch_size=128,

    # Run in order. Set checkpoint to the models root or a standard 20B checkpoint.
    architectures=[
        # "smollm135m",
        "smollm360m",
        # "smollm17b",  # SmolLM2-1.7B
        # "gemma1b",    # Gemma-3-1B
    ],
    show_examples=False,  # Print three examples per dataset after all scores.
    # Add "factscore" to include all 500 biography topics (set FACTSCORE_CONFIG).
    datasets=["nq", "squad", "triviaqa", "hotpotqa", "2wikimultihopqa"],

    window=8192,
    batch_size=128,
    max_new_tokens=32,
    temperature=0.0,
    top_p=1.0,
    top_k=-1,
    repetition_penalty=1.0,
    frequency_penalty=0.0,
    seed=42,
    local_files_only=True,
)


def generate_batch(engine, rows, budget):
    """Decode prepared evidence with the same prompt and fallback rules as online FCP."""
    answers = engine.generate_batch(rows, max_new_tokens=budget, return_details=True)
    for row, answer in zip(rows, answers, strict=True):
        answer['source_id'] = row['source_id']
    return answers


def generate(args, task, rows):
    """Resume a completed dataset or run only the answer model on one GPU."""
    if args.full_run and share.validate_prediction_resume(args, task, 'fcp'):
        return
    with FCPPipeline.from_pretrained(
        args.checkpoint, batch_size=args.batch_size, window=args.window, decoding=args.decoding
    ) as engine:
        predict = partial(generate_batch, engine, budget=args.max_new_tokens)
        share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Add the offline evidence options to the shared baseline CLI."""
    parser = build_parser(CONFIG['method'], CONFIG, methods=('fcp', 'vanilla'))
    parser.add_argument('--prepare-only', action='store_true', help='Extract triples without loading the answer model')
    parser.add_argument('--extractor', type=Path, default=CONFIG['extractor'] or None)
    parser.add_argument('--extraction-batch-size', type=int, default=CONFIG['extraction_batch_size'])
    parser.add_argument('--triple-cache', type=Path, default=CONFIG['triple_cache'] or None)
    parser.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--representations', type=Path)
    return parser


def main(argv=None):
    """Prepare the selected datasets or run the baseline-style answer workers."""
    parser = build_generation_parser()
    args = share.parse_generation_args(parser, argv)
    args.local_files_only = args.local_files_only or CONFIG['local_files_only']
    if args.method == 'vanilla':
        if args.prepare_only or not args.reuse_triples or args.representations:
            parser.error('Triple preparation and representations require --method fcp.')
        # Vanilla workers accept only the shared generation flags.
        del args.prepare_only, args.extractor, args.extraction_batch_size
        del args.triple_cache, args.reuse_triples, args.representations
    elif not args.triple_cache:
        parser.error('Set FCP_TRIPLE_CACHE or pass --triple-cache.')
    elif args.prepare_only or args.plan:
        datasets = args.dataset or CONFIG['datasets']
        if len(set(datasets)) != len(datasets) or args.extraction_batch_size < 1:
            parser.error('Select distinct datasets and a positive extraction batch size.')
        if args.plan and args.checkpoint and not args.prepare_only:
            checkpoints, out = resolve_runs(parser, args, CONFIG, datasets)
            print(f'Output: {out}', file=sys.stderr)
            for name, path in checkpoints.items():
                print(f'{name}: {path}', file=sys.stderr)
        return prepare_triples(args, datasets)
    elif not args.reuse_triples:
        parser.error('Use --no-reuse-triples with --prepare-only to refresh the cache.')
    if dispatch_batch(parser, args, CONFIG):
        return
    public, receipt = share.load_generation_data(args)
    if args.method == 'vanilla':
        from baseline.vanilla.generation import generate as generate_vanilla
        share.run_generation(args, argv, public, receipt, generate_vanilla, settings={})
    else:
        settings = dict(extraction_cue='completion', triple_cache=str(args.triple_cache))
        share.run_generation(args, argv, public, receipt, generate, settings, prepare=load_triples)
    if args.show_examples:
        rows = build_runtime_records(public[:3], receipt['completion_version'])
        print_examples(args.dataset, args.out, rows)


if __name__ == '__main__':
    if '--online' in sys.argv[1:]:
        generate_benchmark_answers()
    else:
        main()
