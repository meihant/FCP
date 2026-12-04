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


def main():
    """Run 192 real rows with extraction64/answer128 and record output/VRAM/overlap checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--extractor', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--engine', choices=['vllm', 'hf'], default='vllm')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--answer-device', type=int, default=1)
    parser.add_argument('--extraction-device', type=int, default=0)
    parser.add_argument('--warmup', action='store_true')
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--check-repetition', action='store_true')
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    original = read_json(args.data)
    ordered = sorted(original, key=lambda row: len(row['context']))
    chosen = [ordered[round(i * (len(ordered) - 1) / 191)] for i in range(192)]
    rows = [{key: row[key] for key in ('source_id', 'context', 'question', 'completion')}
            for row in chosen]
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
            memory.append(dict(time=time.perf_counter(), device=device,
                               free=info.free, total=info.total, used=info.used))

    def sample_memory():
        """Sample each allocated GPU while the two resident stages process evidence."""
        try:
            while not stopped.wait(0.2):
                record_memory()
        except Exception as exc:
            monitor_errors.append(repr(exc))

    with FCPPipeline.from_pretrained(args.checkpoint, engine=args.engine,
            extractor_model=args.extractor, extraction_batch_size=64, batch_size=128,
            answer_device=args.answer_device, extraction_device=args.extraction_device,
            extraction_memory_utilization=0.90,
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
        if args.warmup:
            asyncio.run(pipeline.agenerate_batch(rows, return_details=True))
        measured_seconds = []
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
                if previous_answers is not None:
                    measured_outputs_equal &= answers == previous_answers
                previous_answers = answers
        finally:
            stopped.set()
            monitor.join()
        elapsed = sum(measured_seconds) / len(measured_seconds)
        assert not monitor_errors, monitor_errors
        trace = list(pipeline.last_run_trace)
        assert len(answers) == len(rows) == 192
        assert all(0 < len(answer['generated_token_ids']) <= 32 for answer in answers)
        assert any(answer['generated_text'].strip() for answer in answers)
        assert all('extraction' in answer and 'triples' in answer for answer in answers)
        if args.check_repetition:
            bad = answers[[row['source_id'] for row in rows].index('-3089533754017582743')]
            assert not bad['fallback_to_raw'], 'Known looping example still fails extraction'
            assert bad['triples'] and all(
                attempt['finish_reason'] == 'stop' and attempt['failure_reason'] is None
                for items in bad['extraction']['attempts'].values() for attempt in items)
        for answer in answers:
            attempts = answer['extraction']['attempts']
            assert all(len(items) == 1 for items in attempts.values())
            if any(items[0]['failure_reason'] for items in attempts.values()):
                assert answer['fallback_to_raw'] and answer['triples'] == ''
        assert all(event['n'] <= (64 if event['stage'] == 'extraction' else 128) for event in trace)
        extraction = [event for event in trace if event['stage'] == 'extraction']
        generation = [event for event in trace if event['stage'] == 'answer']
        overlaps = [(e, a) for e in extraction for a in generation
                    if max(e['start'], a['start']) < min(e['end'], a['end'])]
        assert overlaps, 'Extraction and answer workers never overlapped'
        assert not pipeline._active
        # A supplied representation must bypass extraction on pipeline reuse.
        provided = dict(rows[0], triples=answers[0]['triples'],
                        fallback_to_raw=answers[0]['fallback_to_raw'])
        assert pipeline(provided, return_details=True)['generated_token_ids']
    write_json(args.out, dict(passed=True, n=192, engine=args.engine,
        extraction_batch_size=64, answer_batch_size=128,
        extraction_memory_utilization=0.90, answer_memory_utilization=0.90 if args.engine == 'vllm' else None,
        extraction_budgets=[2048], answer_budget=32,
        repetition_regression_checked=args.check_repetition,
        elapsed_seconds=elapsed, measured_seconds=measured_seconds,
        measured_outputs_equal=measured_outputs_equal, full_input_warmup=args.warmup,
        overlapping_intervals=len(overlaps), trace=trace,
        answer_device=args.answer_device, extraction_device=args.extraction_device, placement=placement,
        memory_by_device={device: dict(peak_used_gib=max(s["used"] for s in memory if s["device"] == device) / 2**30,
                                      min_free_gib=min(s["free"] for s in memory if s["device"] == device) / 2**30)
                          for device in visible},
        min_free_fraction=min(sample['free'] / sample['total'] for sample in memory),
        memory=memory, answers=answers, source_ids=[row['source_id'] for row in rows],
        source_sha256=hash_file(args.data), code=get_evaluation_code_identity(),
        software={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm')},
        scope='Actual 192-row two-stage GPU smoke; not full Groundedness evaluation'))
    pynvml.nvmlShutdown()
    print('STAGE_GPU_SMOKE_PASSED', args.engine, elapsed, flush=True)


if __name__ == '__main__':
    main()
