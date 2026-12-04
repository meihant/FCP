"""Validate the resident two-stage FCP pipeline on actual evidence and one GPU."""
import argparse
import asyncio
import importlib.metadata
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.generation import FCPPipeline
from eval.share import get_evaluation_code_identity, hash_file, read_json, write_json


def main():
    """Run 192 real rows with extraction64/answer128 and record output/VRAM/overlap checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--extractor', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--engine', choices=['vllm', 'hf'], default='vllm')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    original = read_json(args.data)
    ordered = sorted(original, key=lambda row: len(row['context']))
    chosen = [ordered[round(i * (len(ordered) - 1) / 191)] for i in range(192)]
    rows = [{key: row[key] for key in ('source_id', 'context', 'question', 'completion')}
            for row in chosen]
    import torch
    memory = []
    stopped = threading.Event()

    def sample_memory():
        """Sample free GPU memory while both resident stages process the evidence."""
        while not stopped.wait(0.2):
            free, total = torch.cuda.mem_get_info()
            memory.append(dict(time=time.perf_counter(), free=free, total=total))

    with FCPPipeline.from_pretrained(args.checkpoint, engine=args.engine,
            extractor_model=args.extractor, extraction_batch_size=64, batch_size=128,
            extraction_memory_utilization=0.60,
            **({'gpu_memory_utilization': 0.30} if args.engine == 'vllm' else {})) as pipeline:
        free, total = torch.cuda.mem_get_info()
        memory.append(dict(time=time.perf_counter(), free=free, total=total))
        monitor = threading.Thread(target=sample_memory, daemon=True)
        monitor.start()
        start = time.perf_counter()
        try:
            answers = asyncio.run(pipeline.agenerate_batch(rows, return_details=True))
        finally:
            stopped.set()
            monitor.join()
        elapsed = time.perf_counter() - start
        trace = list(pipeline.last_run_trace)
        assert len(answers) == len(rows) == 192
        assert all(0 < len(answer['generated_token_ids']) <= 32 for answer in answers)
        assert any(answer['generated_text'].strip() for answer in answers)
        assert all('extraction' in answer and 'triples' in answer for answer in answers)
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
        extraction_memory_utilization=0.60, answer_memory_utilization=0.30 if args.engine == 'vllm' else None,
        extraction_budgets=[2048, 4096], answer_budget=32,
        elapsed_seconds=elapsed, overlapping_intervals=len(overlaps), trace=trace,
        min_free_fraction=min(sample['free'] / sample['total'] for sample in memory),
        memory=memory, answers=answers, source_ids=[row['source_id'] for row in rows],
        source_sha256=hash_file(args.data), code=get_evaluation_code_identity(),
        software={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm')},
        scope='Actual 192-row two-stage GPU smoke; not full Groundedness evaluation'))
    print('STAGE_GPU_SMOKE_PASSED', args.engine, elapsed, flush=True)


if __name__ == '__main__':
    main()
