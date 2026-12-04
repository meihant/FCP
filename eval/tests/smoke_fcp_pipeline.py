"""Run actual single-GPU FCP sync/async decoding checks using a local checkpoint."""
import argparse
import asyncio
import importlib.metadata
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.generation import FCPPipeline, generate_baseline_predictions
from eval.share import get_evaluation_code_identity, hash_file, write_json, read_json, read_json_lines


def build_smoke_records():
    """Return 32 fixture records covering triples, empty extraction and overflow fallback."""
    facts = [('Marie Curie', 'Warsaw'), ('Albert Einstein', 'Ulm'),
             ('Ada Lovelace', 'London'), ('Alan Turing', 'London')]
    rows = []
    for i in range(32):
        person, city = facts[i % len(facts)]
        triple = f'[Start]{person}[Mid-SR]place of birth[Mid-RO]{city}[End]'
        if i % 8 == 6:
            triple = ''
        elif i % 8 == 7:
            triple *= 600
        rows.append(dict(source_id=str(i), context=f'{person} was born in {city}.',
                         completion=f'{person} was born in', triples=triple))
    return rows


def check_answers(rows, answers):
    """Validate output counts, token budgets and all expected fallback flags."""
    assert len(answers) == len(rows) == 32
    assert any(a['generated_text'].strip() for a in answers)
    for i, answer in enumerate(answers):
        assert 0 < len(answer['generated_token_ids']) <= 32
        assert answer['backend'] == 'vllm'
        assert answer['fallback_to_raw'] == (i % 8 >= 6)
        assert answer['input_overflow_fallback'] == (i % 8 == 7)


async def check_async(pipeline, rows):
    """Exercise concurrent batch routing, individual cancellation and subsequent reuse."""
    await pipeline.agenerate(rows[0])
    start = time.perf_counter()
    answers = await pipeline.agenerate_batch(rows, return_details=True)
    elapsed = time.perf_counter() - start
    cancelled = asyncio.create_task(pipeline.agenerate(rows[0], max_new_tokens=256))
    peer = asyncio.create_task(pipeline.agenerate(rows[1], return_details=True))
    await asyncio.sleep(0)
    assert not cancelled.done() and pipeline._active
    cancelled.cancel()
    try:
        await cancelled
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError('The cancellation fixture completed before cancellation')
    assert (await peer)['generated_token_ids']
    assert (await pipeline.agenerate(rows[2], return_details=True))['generated_token_ids']
    assert not pipeline._active
    pipeline.close()
    return answers, elapsed


def check_batch_entrypoint(args, rows):
    """Run the actual batch evaluator twice; require exact resume and backend isolation."""
    folder = args.out.parent / 'batch'
    data = folder / 'input.json'
    labeled = [dict(row, target=row['context'].split()[-1].rstrip('.'),
                    answers=[row['context'].split()[-1].rstrip('.')]) for row in rows]
    write_json(data, labeled)
    argv = [sys.argv[0], '--method', 'fcp', '--checkpoint', str(args.checkpoint),
            '--out', str(folder), '--data', str(data)]
    sys.argv = argv
    start = time.perf_counter()
    generate_baseline_predictions('nq')
    elapsed = time.perf_counter() - start
    prediction_hash = hash_file(folder / 'predictions.jsonl')
    generate_baseline_predictions('nq')
    assert hash_file(folder / 'predictions.jsonl') == prediction_hash
    assert read_json(folder / 'completed.json')['backend'] == 'vllm'
    assert read_json(folder / 'preflight.json')['passed']
    sys.argv = argv + ['--backend', 'hf']
    try:
        generate_baseline_predictions('nq')
    except AssertionError as error:
        assert 'signature changed' in str(error)
    else:
        raise AssertionError('A different backend was allowed to resume the same run')
    answers = read_json_lines(folder / 'predictions.jsonl')
    assert len(answers) == 32 and any(a['generated_text'].strip() for a in answers)
    assert all(0 < len(a['generated_token_ids']) <= 32 for a in answers)
    return answers, elapsed


def main():
    """Load one actual engine, run smoke checks and write a source-bound success receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--mode', choices=['sync', 'async', 'batch'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rows = build_smoke_records()
    if args.mode == 'batch':
        answers, elapsed = check_batch_entrypoint(args, rows)
    else:
        pipeline = FCPPipeline.from_pretrained(args.checkpoint, async_mode=args.mode == 'async',
                                              gpu_memory_utilization=0.3, max_num_seqs=32)
        if args.mode == 'async':
            answers, elapsed = asyncio.run(check_async(pipeline, rows))
        else:
            with pipeline:
                pipeline(rows[0])
                start = time.perf_counter()
                answers = pipeline.generate_batch(rows, return_details=True)
                elapsed = time.perf_counter() - start
                repeated = pipeline.generate_batch(rows, return_details=True)
                assert answers == repeated
        check_answers(rows, answers)
        pipeline.close()
        try:
            pipeline(rows[0])
        except RuntimeError:
            pass
        else:
            raise AssertionError('Closed pipeline accepted a request')
    write_json(args.out, dict(passed=True, mode=args.mode, n=len(rows),
               checkpoint=str(args.checkpoint),
               model_hashes={p.name: hash_file(p) for p in args.checkpoint.iterdir()
                             if p.suffix in {'.json', '.safetensors'}},
               code=get_evaluation_code_identity(),
               software={name: importlib.metadata.version(name) for name in ('torch', 'transformers', 'vllm')},
               elapsed_seconds=elapsed, answers=answers,
               scope='Actual GPU FCP generation fixtures; not full NQ or extraction validation'))
    print('GPU_SMOKE_PASSED', args.mode, elapsed, flush=True)


if __name__ == '__main__':
    main()
