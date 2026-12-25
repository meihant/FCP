"""Command-line text and triple inference through the shared FCP pipeline."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from eval.fcp_evidence import prepare_evidence
from eval.evaluation import rescore_predictions, score_dataset_prediction
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
from eval.share import (DecodingOptions, common_parser, get_runtime_versions, hash_file, hash_json,
                        load_generation_data, parse_generation_args, run_generation,
                        validate_prediction_resume)
from eval.share import resolve_model_directory, write_json


def parse_args(argv=None):
    """Parse one evidence input and the completion prefix without loading models."""
    parser = argparse.ArgumentParser(description=__doc__)
    evidence = parser.add_mutually_exclusive_group(required=True)
    evidence.add_argument('--evidence-text', help='Raw evidence; Qwen3 extracts triples on a second GPU')
    evidence.add_argument('--evidence-triples', help='Serialized [Start]...[End] triples; one GPU')
    parser.add_argument('--completion', required=True, help='Answer prefix to complete')
    parser.add_argument('--model', default='anonymous-review-0/FCP-360M')
    parser.add_argument('--extractor', default='Qwen/Qwen3-8B')
    parser.add_argument('--work-dir', type=Path,
                        default=Path(os.environ.get('FCP_WORK_DIR', Path(__file__).resolve().parents[2] / 'fcp-work')))
    parser.add_argument('--output', type=Path, help='Optional result JSON')
    args = parser.parse_args(argv)
    if not args.completion.strip():
        parser.error('--completion must be nonempty')
    if args.evidence_text is not None and not args.evidence_text.strip():
        parser.error('--evidence-text must be nonempty')
    if args.evidence_triples is not None:
        from triples_extraction_pipeline.triple_extraction import normalize_triples
        try:
            args.evidence_triples = normalize_triples(args.evidence_triples)
        except ValueError as error:
            parser.error(str(error))
    return args


def run(args):
    """Resolve the required models and generate one answer with unchanged pipeline semantics."""
    from eval.generation import FCPPipeline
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
                  completion=args.completion)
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


def add_fcp_arguments(parser):
    """Expose pipeline tuning and cache options for generation and matrix CLIs."""
    from eval.generation import FCPPipeline
    import inspect
    defaults = inspect.signature(FCPPipeline.from_pretrained).parameters
    for name, kind in (('batch_size', int), ('extraction_batch_size', int),
                       ('extraction_max_num_batched_tokens', int),
                       ('answer_batch_wait_ms', float), ('extraction_memory_utilization', float)):
        parser.add_argument('--' + name.replace('_', '-'), type=kind, default=defaults[name].default)
    parser.add_argument('--triple-cache', type=Path,
                        help='Input-bound extraction cache; missing entries are extracted automatically')
    parser.add_argument('--plan', action='store_true', help='Print required GPUs/cache counts without loading models')


def fcp_pipeline_options(args):
    """Return the same explicit options used by the CLI, resume identity and GPU runner."""
    return {name: getattr(args, name) for name in ('batch_size', 'extraction_batch_size',
            'extraction_max_num_batched_tokens', 'answer_batch_wait_ms', 'extraction_memory_utilization')}


def record_fcp_answer_repeats(pipeline, fixed_rows, task, output_directory, budget=32):
    """Record repeat differences without requiring identical generated tokens.

    Inputs: loaded pipeline, fixed-triple records, dataset, output path and budget.
    Outputs: repeat evidence and an equality flag. Input mutation, missing rows
    and engine failures still raise; output or score differences are diagnostic.
    """
    output_directory = Path(output_directory)
    prepared = pipeline._prepare_rows(fixed_rows, budget)
    before = hash_json(prepared)
    write_json(output_directory / 'repeat_inputs.json', dict(
        rows=fixed_rows, prepared=prepared, prepared_sha256=before,
        max_answer_tokens=budget, backend=pipeline.backend))
    first = pipeline._generate_rows(prepared, budget)
    write_json(output_directory / 'repeat_first.json', first)
    after_first = hash_json(prepared)
    second = pipeline._generate_rows(prepared, budget)
    write_json(output_directory / 'repeat_second.json', second)
    after_second = hash_json(prepared)
    counts_match = len(first) == len(second) == len(fixed_rows)
    differences = []
    for row, left, right in zip(fixed_rows, first, second):
        a, b = left['generated_token_ids'], right['generated_token_ids']
        if a != b:
            position = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            differences.append(dict(source_id=row['source_id'], first_difference=position,
                first_text=left['generated_text'], second_text=right['generated_text'],
                first_score=score_dataset_prediction(task, left['generated_text'], row),
                second_score=score_dataset_prediction(task, right['generated_text'], row)))
    input_unchanged = before == after_first == after_second
    passed = counts_match and input_unchanged
    write_json(output_directory / 'repeat_check.json', dict(passed=passed,
        input_unchanged=input_unchanged, expected_rows=len(fixed_rows),
        response_counts=[len(first), len(second)], differences=differences,
        input_hashes=[before, after_first, after_second], task=task,
        metric='number-aware normalized answer-alias containment; all required groups',
        token_repeat_passed=not differences, policy='diagnostic_only'))
    if not input_unchanged:
        raise ValueError('FCP prepared inputs changed during answer repeat')
    if not counts_match:
        raise ValueError('FCP answer repeat returned the wrong row count')
    if differences:
        print('FCP_REPEAT_DIAGNOSTIC', json.dumps(dict(changed_rows=len(differences),
              evidence=str(output_directory / 'repeat_check.json'))), flush=True)
    return not differences


def generate_fcp_predictions(args, task, source_rows):
    """Run the shared FCPPipeline, loading an extractor only for actual cache misses.

    Full online runs submit all outstanding records to the continuous pipeline.
    Cached runs retain the configured answer batching. The outer entrypoint gates
    this function on actual GPU smoke unless explicitly skipped by the caller.
    """
    from eval.generation import FCPPipeline
    from eval.triple_cache import load_cached_triples, save_cached_triples
    full_run = getattr(args, 'full_run', True)
    if full_run and validate_prediction_resume(args, task, 'fcp'):
        return
    rows = load_cached_triples(source_rows, args.triple_cache, extractor=args.extractor,
                               reuse_triples=args.reuse_triples)
    plan = FCPPipeline.plan_resources(rows, reuse_triples=args.reuse_triples)
    write_json(args.out / 'RESOURCE_PLAN.json', plan)
    if plan['needs_extractor'] and args.extractor is None:
        raise ValueError('Missing triples require --extractor and two allocated GPUs; use --plan before scheduling')
    with FCPPipeline.from_pretrained(args.checkpoint, engine=args.backend, records=rows,
            extractor_model=args.extractor, reuse_triples=args.reuse_triples,
            window=args.window, decoding=DecodingOptions.from_args(args),
            **fcp_pipeline_options(args)) as pipeline:
        # Warm both real models on representative evidence before measuring.
        if full_run and not getattr(args, 'skip_smoke', False):
            ordered = sorted(rows, key=lambda row: len(row['context']))
            count = min(32, len(rows))
            stress = [ordered[round(i * (len(ordered)-1) / max(1, count-1))] for i in range(count)]
            warm = pipeline.generate_batch(stress, max_new_tokens=args.max_new_tokens, return_details=True)
            if len(warm) != len(stress) or not any(p['generated_text'].strip() for p in warm):
                raise ValueError('FCP warmup produced no complete answers')
            # Record answer variability using fixed triples, independently of extraction.
            fixed = [dict(row, triples=answer['triples']) for row, answer in zip(stress, warm)]
            repeat_equal = record_fcp_answer_repeats(pipeline, fixed, task, args.out, args.max_new_tokens)
            write_json(args.out / 'preflight.json', dict(passed=True, backend=args.backend,
                       batch=args.batch_size, resource_plan=plan, greedy_batch_repeat=repeat_equal,
                       repeat_policy='diagnostic_only',
                       software=get_runtime_versions(query_device=False)))
        elif full_run:
            write_json(args.out / 'preflight.json', dict(skipped=True, reason='explicit --skip-smoke', backend=args.backend, resource_plan=plan))
        if args.backend == 'hf':
            import torch
            torch.cuda.synchronize()
        start = time.perf_counter()
        answers = pipeline.generate_batch(rows, max_new_tokens=args.max_new_tokens, return_details=True)
        if args.backend == 'hf':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        # Fresh timing never populates the shared cache implicitly.
        if args.reuse_triples:
            save_cached_triples(rows, answers, args.triple_cache, extractor=args.extractor)
        predictions = []
        for row, answer in zip(rows, answers):
            item = dict(answer, source_id=row['source_id'])
            if not full_run:
                predictions.append(item)
                continue
            item['match'] = score_dataset_prediction(task, item['generated_text'], row)
            item['first_10_text'] = pipeline.tokenizer.decode(item['generated_token_ids'][:10],
                    skip_special_tokens=True, clean_up_tokenization_spaces=False)
            item['first_10_match'] = score_dataset_prediction(task, item['first_10_text'], row)
            predictions.append(item)
        write_json(args.out / 'pipeline_trace.json', pipeline.last_run_trace)
    destination = args.out / 'predictions.jsonl'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in predictions))
    temporary.replace(destination)
    if not full_run:
        return
    tokens = sum(len(row['generated_token_ids']) for row in predictions)
    write_json(args.out / 'completed.json', dict(passed=True, **rescore_predictions(task, predictions, source_rows),
        method='fcp', backend=args.backend, predictions_sha256=hash_file(destination),
        batch=args.batch_size, max_new_tokens=args.max_new_tokens, seconds=seconds, output_tokens=tokens,
        answer_tokens_per_second=tokens/seconds, resource_plan=plan,
        timing_scope='Online extraction plus overlapping answers' if plan['needs_extractor'] else 'Cached-triple answers only',
        reuse_triples=args.reuse_triples, pipeline_options=fcp_pipeline_options(args)))


def build_online_parser():
    """Build the FCP-only benchmark parser, including extraction and cache options."""
    parser = common_parser('fcp', engines=('vllm', 'hf'), batch_size=None)
    parser.add_argument('--online', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--representations', type=Path)
    parser.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--extractor', type=Path)
    parser.add_argument('--chunk-tokenizer', type=Path)
    parser.add_argument('--skip-smoke', action='store_true', help='Skip the FCP GPU smoke and preflight')
    add_fcp_arguments(parser)
    return parser


def generate_benchmark_answers(argv=None):
    """Plan or run an FCP benchmark from the command line and write scored predictions."""
    from eval.generation import FCPPipeline
    from eval.triple_cache import load_cached_triples
    args = parse_generation_args(build_online_parser(), argv)
    if args.skip_smoke and args.smoke:
        raise ValueError('Cannot skip the requested smoke run')
    public, receipt = load_generation_data(args)
    if args.triple_cache is None:
        args.triple_cache = args.out.parent / (args.out.name + '.triples')
    if args.plan:
        rows = build_runtime_records(public, receipt['completion_version'])
        rows = prepare_evidence(args, rows, receipt)
        rows = load_cached_triples(rows, args.triple_cache, extractor=args.extractor,
                                   reuse_triples=args.reuse_triples)
        print(json.dumps(FCPPipeline.plan_resources(rows, reuse_triples=args.reuse_triples)))
        return
    settings = dict(extraction_cue='completion', reuse_triples=args.reuse_triples,
                    pipeline_options=fcp_pipeline_options(args),
                    triple_cache=str(args.triple_cache))
    if args.extractor is not None:
        settings['extractor'] = str(args.extractor)
    run_generation(args, argv, public, receipt, generate_fcp_predictions, settings,
                   prepare=prepare_evidence)
