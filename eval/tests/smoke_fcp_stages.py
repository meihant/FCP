"""Validate the resident two-stage FCP pipeline on actual evidence and explicit GPU placement."""
import argparse
import asyncio
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.generation import FCPPipeline
from eval.evaluation import evaluate_predictions
from eval.share import get_evaluation_code_identity, hash_file, read_json, write_json


def verify_engine_placement(engine, device, handle):
    """Verify local engine PIDs on the assigned GPU using NVML, without callable RPC.

    Inputs: the loaded vLLM engine, or None for the in-process HF model, plus its
    assigned device and NVML handle. Outputs: verified process/device records.
    An absent or misplaced worker fails the smoke before any full inference.
    """
    import pynvml
    if engine is None:
        expected = {os.getpid()}
    else:
        manager = engine.llm_engine.engine_core.resources.engine_manager
        expected = {process.pid for process in manager.processes}
    observed = {process.pid: process.usedGpuMemory
                for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle)}
    if len(expected) != 1 or not expected.issubset(observed):
        raise AssertionError(dict(device=device, expected_pids=sorted(expected),
                                  observed_pids=sorted(observed)))
    return [dict(pid=pid, device=device, uuid=pynvml.nvmlDeviceGetUUID(handle),
                 used_memory=observed[pid]) for pid in sorted(expected)]


def select_stress_rows(original, limit):
    """Select all rows in source order, or a distinct length-stratified smoke subset."""
    if limit < 0 or limit > len(original):
        raise ValueError('Row limit must be zero (all rows) or within the dataset size')
    if limit == 0:
        chosen = original
    else:
        ordered = sorted(original, key=lambda row: len(row['context']))
        chosen = [ordered[round(i * (len(ordered) - 1) / max(1, limit - 1))]
                  for i in range(limit)]
    rows = [{key: row[key] for key in ('source_id', 'context', 'question', 'completion')}
            for row in chosen]
    if not rows or len({row['source_id'] for row in rows}) != len(rows):
        raise ValueError('Stress input must contain distinct nonempty records')
    return rows


def validate_stage_outputs(rows, answers, trace, extraction_batch_size=64, answer_batch_size=128):
    """Gate full stress on real complete answers, single attempts, fallback and stage overlap."""
    assert len(answers) == len(rows)
    assert all(0 < len(answer['generated_token_ids']) <= 32 for answer in answers)
    assert any(answer['generated_text'].strip() for answer in answers)
    for answer in answers:
        assert 'extraction' in answer and 'triples' in answer
        attempts = answer['extraction']['attempts']
        assert attempts and all(len(items) == 1 for items in attempts.values())
        from eval.query_guided_triple_extraction_pipeline import finalize_extraction_record
        expected = finalize_extraction_record({}, answer['extraction']['chunk_ids'], attempts)
        if expected['fallback_to_raw'] or answer.get('input_overflow_fallback'):
            assert answer['fallback_to_raw']
        else:
            assert answer['triples'] == expected['triples']
            assert not answer['fallback_to_raw']
    assert all(event['n'] <= (extraction_batch_size if event['stage'] == 'extraction' else answer_batch_size) for event in trace if event['stage'] in ('extraction', 'answer'))
    extraction = [event for event in trace if event['stage'] == 'extraction']
    generation = [event for event in trace if event['stage'] == 'answer']
    overlaps = [(e, a) for e in extraction for a in generation
                if max(e['start'], a['start']) < min(e['end'], a['end'])]
    if len(extraction) > 1:
        assert overlaps, 'Extraction and answer workers never overlapped'
    return overlaps


def main():
    """Run gated continuous extraction and answer128 with NVML and answer-token throughput."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extraction-batch-size', type=int, default=64)
    parser.add_argument('--answer-batch-size', type=int, default=128)
    parser.add_argument('--extraction-max-num-batched-tokens', type=int, default=8192)
    parser.add_argument('--extraction-memory-utilization', type=float, default=0.90)
    parser.add_argument('--answer-batch-wait-ms', type=float, default=10)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--extractor', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--engine', choices=['vllm', 'hf'], default='vllm')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--answer-device', type=int, default=1)
    parser.add_argument('--extraction-device', type=int, default=0)
    parser.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--warmup', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--check-repetition', action='store_true')
    parser.add_argument('--limit', type=int, default=192, help='Zero selects the full dataset')
    parser.add_argument('--warmup-rows', type=int, default=192)
    args = parser.parse_args()
    if args.extraction_batch_size < 1:
        parser.error('--extraction-batch-size must be positive')
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    original = read_json(args.data)
    rows = select_stress_rows(original, args.limit)
    if args.limit == 0 and (not args.warmup or args.warmup_rows < 128):
        parser.error('Full stress requires --warmup with at least 128 rows for the real stage gate')
    # NVML observes both cards without creating a competing parent CUDA context.
    import pynvml
    pynvml.nvmlInit()
    visible = os.environ['CUDA_VISIBLE_DEVICES'].split(',')
    handles = [(device, pynvml.nvmlDeviceGetHandleByUUID(device) if device.startswith('GPU-')
                else pynvml.nvmlDeviceGetHandleByIndex(int(device))) for device in visible]
    memory = []
    stopped = threading.Event()
    monitor_errors = []

    def record_memory():
        """Record free and total memory for every allocated GPU without CUDA initialization."""
        for device, handle in handles:
            info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
            memory.append(dict(time=time.perf_counter(), device=device,
                               free=info.free, total=info.total, used=info.used,
                               gpu_util_percent=utilization.gpu, memory_util_percent=utilization.memory))

    def sample_memory():
        """Sample each allocated GPU while the two resident stages process evidence."""
        try:
            while not stopped.wait(0.2):
                record_memory()
        except Exception as exc:
            monitor_errors.append(repr(exc))

    with FCPPipeline.from_pretrained(args.checkpoint, engine=args.engine,
            extractor_model=args.extractor, extraction_batch_size=args.extraction_batch_size, batch_size=args.answer_batch_size,
            extraction_max_num_batched_tokens=args.extraction_max_num_batched_tokens,
            reuse_triples=args.reuse_triples, answer_batch_wait_ms=args.answer_batch_wait_ms,
            answer_device=args.answer_device, extraction_device=args.extraction_device,
            extraction_memory_utilization=args.extraction_memory_utilization,
            **({'gpu_memory_utilization': 0.90} if args.engine == 'vllm' else {})) as pipeline:
        placement = dict(
            extraction=verify_engine_placement(pipeline.extractor.engine, *handles[args.extraction_device]),
            answer=verify_engine_placement(pipeline.model if args.engine == 'vllm' else None,
                                           *handles[args.answer_device]))
        assert args.answer_device != args.extraction_device
        assert placement['answer'][0]['pid'] != placement['extraction'][0]['pid']
        record_memory()
        write_json(args.out.with_name('initialization_' + args.engine + '.json'),
                   dict(initialization_passed=True, inference_passed=False,
                        placement=placement, memory=list(memory)))
        from eval.query_guided_triple_extraction_pipeline import (
            build_query_extraction_requests, iter_tokenized_extraction_requests, render_extraction_prompt)
        requests, _ = build_query_extraction_requests(rows[:8], pipeline.extractor.chunker)
        batched = dict(iter_tokenized_extraction_requests(requests, pipeline.extractor.tokenizer))
        for key, payload in requests.items():
            reference = pipeline.extractor.tokenizer.encode(
                render_extraction_prompt(pipeline.extractor.tokenizer, payload), add_special_tokens=False)
            assert batched[key] == reference, 'Batched prompt token IDs changed'
        write_json(args.out.with_name('TOKENIZER_PARITY.json'), dict(passed=True, chunks=len(requests)))
        # Exercise a real multi-chunk record before any full-data measurement.
        multi = dict(rows[0], source_id='multi-chunk-smoke', context=(rows[0]['context'] + '\n') * 16)
        multi_answer = pipeline(multi, return_details=True)
        assert len(multi_answer['extraction']['chunk_ids']) > 1
        assert multi_answer['generated_token_ids']
        from eval.query_guided_triple_extraction_pipeline import finalize_extraction_record
        multi_expected = finalize_extraction_record({}, multi_answer['extraction']['chunk_ids'],
                                                    multi_answer['extraction']['attempts'])
        assert multi_answer['triples'] == multi_expected['triples']
        write_json(args.out.with_name('MULTICHUNK_SMOKE.json'), dict(passed=True,
                   chunks=len(multi_answer['extraction']['chunk_ids']), answer=multi_answer))
        warmup_rows = []
        if args.warmup:
            warmup_rows = select_stress_rows(original, args.warmup_rows)
            warmup_answers = asyncio.run(pipeline.agenerate_batch(warmup_rows, return_details=True))
            warmup_trace = list(pipeline.last_run_trace)
            validate_stage_outputs(warmup_rows, warmup_answers, warmup_trace, args.extraction_batch_size, args.answer_batch_size)
            assert not pipeline._active
            write_json(args.out.with_name('WARMUP_SMOKE_' + args.engine + '.json'),
                       dict(passed=True, n=len(warmup_rows), trace=warmup_trace,
                            source_sha256=hash_file(args.data), code=get_evaluation_code_identity()))
            print('WARMUP_GPU_SMOKE_PASSED', len(warmup_rows), flush=True)
        measured_seconds = []
        measured_answer_tokens = []
        measured_outputs_equal = True
        previous_answers = None
        memory.clear()
        record_memory()
        monitor = threading.Thread(target=sample_memory, daemon=True)
        monitor.start()
        start = time.perf_counter()
        try:
            for _ in range(args.repeats):
                start = time.perf_counter()
                answers = asyncio.run(pipeline.agenerate_batch(rows, return_details=True))
                measured_seconds.append(time.perf_counter() - start)
                measured_answer_tokens.append(sum(len(a["generated_token_ids"]) for a in answers))
                validate_stage_outputs(rows, answers, pipeline.last_run_trace, args.extraction_batch_size, args.answer_batch_size)
                print('MEASURED_PASS_COMPLETE', len(rows), measured_seconds[-1], flush=True)
                if previous_answers is not None:
                    measured_outputs_equal &= answers == previous_answers
                previous_answers = answers
        finally:
            stopped.set()
            monitor.join()
        elapsed = sum(measured_seconds) / len(measured_seconds)
        assert not monitor_errors, monitor_errors
        trace = list(pipeline.last_run_trace)
        overlaps = validate_stage_outputs(rows, answers, trace, args.extraction_batch_size, args.answer_batch_size)
        if args.check_repetition:
            bad = answers[[row['source_id'] for row in rows].index('-3089533754017582743')]
            assert not bad['fallback_to_raw'], 'Known looping example still fails extraction'
            assert bad['triples'] and all(
                attempt['finish_reason'] == 'stop' and attempt['failure_reason'] is None
                for items in bad['extraction']['attempts'].values() for attempt in items)
        assert not pipeline._active
        # Supplied representations follow the selected reuse policy.
        provided = dict(rows[0], triples=answers[0]['triples'],
                        fallback_to_raw=answers[0]['fallback_to_raw'])
        provided_answer = pipeline(provided, return_details=True)
        assert provided_answer['generated_token_ids']
        assert provided_answer['reused_triples'] == args.reuse_triples
    write_json(args.out, dict(passed=True, n=len(rows), engine=args.engine,
        extraction_batch_size=args.extraction_batch_size, answer_batch_size=args.answer_batch_size, reuse_triples=args.reuse_triples,
        extraction_mode="continuous", answer_batch_wait_ms=args.answer_batch_wait_ms,
        extraction_memory_utilization=args.extraction_memory_utilization,
        extraction_max_num_batched_tokens=args.extraction_max_num_batched_tokens, answer_memory_utilization=0.90 if args.engine == 'vllm' else None,
        extraction_budgets=[2048], answer_budget=32,
        repetition_regression_checked=args.check_repetition,
        extraction_warning_rows=sum(any(items[-1]['failure_reason'] for items in a['extraction']['attempts'].values()) for a in answers),
        length_exhausted_rows=sum(any(items[-1]['finish_reason'] == 'length' for items in a['extraction']['attempts'].values()) for a in answers),
        recovered_rows=sum(a.get('extraction_recovered', False) for a in answers),
        elapsed_seconds=elapsed, measured_seconds=measured_seconds,
        measured_outputs_equal=measured_outputs_equal, warmup_rows=len(warmup_rows),
        rows_per_second=len(rows) / elapsed,
        answer_output_tokens=sum(len(a['generated_token_ids']) for a in answers),
        answer_output_tokens_per_second=sum(measured_answer_tokens)/sum(measured_seconds),
        measured_answer_tokens=measured_answer_tokens,
        answer_tokens_per_second_by_pass=[n / t for n, t in zip(measured_answer_tokens, measured_seconds)],
        accuracy_scope="last measured pass",
        accuracy=evaluate_predictions([dict(a, source_id=r['source_id']) for r, a in zip(rows, answers)],
                                      original, 'nq')
                 if args.limit == 0 else None,
        max_in_flight=max((e.get('in_flight', 0) + 1 for e in trace if e['stage'] == 'extraction'), default=0),

        fallback_rows=sum(answer["fallback_to_raw"] for answer in answers),
        overlapping_intervals=len(overlaps), trace=trace,
        prompt_encoding_seconds=sum(e['end']-e['start'] for e in trace if e['stage']=='prompt_encoding'),
        answer_prepare_seconds=sum(e.get('prepare_seconds', 0) for e in trace if e['stage']=='answer'),
        answer_decode_seconds=sum(e.get('decode_seconds', 0) for e in trace if e['stage']=='answer'),
        answer_batch_histogram={str(n): sum(e['n']==n for e in trace if e['stage']=='answer')
                                for n in sorted({e['n'] for e in trace if e['stage']=='answer'})},
        answer_device=args.answer_device, extraction_device=args.extraction_device, placement=placement,
        memory_by_device={device: dict(peak_used_gib=max(s["used"] for s in memory if s["device"] == device) / 2**30,
                                      min_free_gib=min(s["free"] for s in memory if s["device"] == device) / 2**30,
                                      mean_gpu_util_percent=sum(s["gpu_util_percent"] for s in memory if s["device"] == device) / sum(s["device"] == device for s in memory),
                                      peak_gpu_util_percent=max(s["gpu_util_percent"] for s in memory if s["device"] == device))
                          for device in visible},
        min_free_fraction=min(sample['free'] / sample['total'] for sample in memory),
        memory=memory, answers=answers, source_ids=[row['source_id'] for row in rows],
        source_sha256=hash_file(args.data), code=get_evaluation_code_identity(),
        software={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm')},
        scope='Real-data two-stage concurrency stress; initialization and validated warmup excluded; fresh extraction plus answer generation; scoring excluded'))
    pynvml.nvmlShutdown()
    print('STAGE_GPU_SMOKE_PASSED', args.engine, elapsed, flush=True)


if __name__ == '__main__':
    main()
