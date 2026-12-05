"""Run a pinned DeepSeek or GLM judge with resumable, bounded two-metric scoring."""
import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import statistics
from triples_extraction_pipeline.corpus_io import read_jsonl, sha256, write_json
from archive.triple_quality_eval.llm_judge_eval.prepare_sample import prepare_rows
from archive.triple_quality_eval.llm_judge_eval.statistics_report import estimate

HERE = Path(__file__).resolve().parent
METRICS = ('factual_precision', 'context_recall')


def summarize(rows, results):
    """Report both metrics on paired complete rows; withhold final estimates on incomplete runs."""
    complete = [results[r['id']] for r in rows if r['id'] in results and results[r['id']]['status'] == 'complete']
    report = dict(selected=len(rows), attempted=len(results), complete=len(complete),
                  passed=len(complete) == len(rows), metrics={},
                  failures=[dict(id=r['id'], errors=r['errors']) for r in results.values() if r['status'] != 'complete'])
    for metric in METRICS:
        report['metrics'][metric] = dict(descriptive_passage_mean=statistics.mean(r['scores'][metric] for r in complete) if complete else None)
        if report['passed'] and all({'shard_id', 'shard_population', 'shard_sample_size'} <= set(r) for r in rows):
            report['metrics'][metric]['original_shard_weighted'] = estimate(rows, {r['id']:r['scores'] for r in complete}, metric)
    return report


async def run_rows(rows, output_dir, signature, metrics, concurrency=16, retries=2, scorer=None):
    """Gate on a real first passage, reuse only matching rows, and archive at most two retries."""
    if concurrency <= 0 or retries not in (0, 1, 2):
        raise ValueError('concurrency must be positive; retries must be 0, 1, or 2')
    if scorer is None:
        from archive.triple_quality_eval.llm_judge_eval.native_metrics import score_row
        scorer = score_row
    output_dir = Path(output_dir)
    results = {}

    async def score_one(row):
        """Persist every attempt; retry failed processing, never low valid scores."""
        path = output_dir / 'rows' / (row['id'] + '.json')
        if path.exists():
            result = json.loads(path.read_text())
            if result['signature'] != signature or result['id'] != row['id']:
                raise ValueError('Saved row belongs to another run')
        else:
            result = await scorer(row, signature, metrics, 0)
            write_json(path, result)
        while result['status'] != 'complete' and result['attempt'] < retries:
            attempt = result['attempt'] + 1
            history = output_dir / 'previous_attempts' / f'{row["id"]}.attempt{result["attempt"]}.json'
            history.parent.mkdir(parents=True, exist_ok=True)
            if history.exists() and json.loads(history.read_text()) != result:
                raise ValueError('Retry archive belongs to a different attempt')
            # Copy before retry so interruption cannot reset the persisted attempt budget.
            write_json(history, result)
            write_json(path, dict(result, attempt=attempt, status='failed',
                                  errors={'runtime': {'type': 'InterruptedAttempt'}}))
            result = await scorer(row, signature, metrics, attempt)
            write_json(path, result)
        results[row['id']] = result
        return result

    first = await score_one(rows[0])
    if first['status'] != 'complete':
        raise RuntimeError('First-passage GPU/judge smoke failed; inspect the saved trace')
    write_json(output_dir / 'PREFLIGHT_PASSED.json', dict(signature=signature, id=rows[0]['id'], passed=True))
    queue = asyncio.Queue()
    for row in rows[1:]:
        queue.put_nowait(row)

    async def worker():
        """Drain a bounded worker pool while retaining each row's complete audit trail."""
        while not queue.empty():
            row = queue.get_nowait()
            await score_one(row)
            queue.task_done()

    await asyncio.gather(*(worker() for _ in range(min(concurrency, max(1, len(rows)-1)))))
    report = summarize(rows, results)
    report['signature'] = signature
    from archive.triple_quality_eval.llm_judge_eval.native_metrics import usage_from_calls
    totals = dict(prompt_tokens=0, completion_tokens=0, cached_tokens=0, successful_calls=0)
    for path in list((output_dir / 'rows').glob('*.json')) + list((output_dir / 'previous_attempts').glob('*.json')):
        usage = usage_from_calls(json.loads(path.read_text()).get('calls', []))
        for key in totals:
            totals[key] += usage[key]
    report['usage_including_retries'] = totals
    write_json(output_dir / 'summary.json', report)
    write_json(output_dir / ('COMPLETE.json' if report['passed'] else 'INCOMPLETE.json'),
               dict(passed=report['passed'], signature=signature, summary_sha256=sha256(output_dir / 'summary.json')))
    return report


def main():
    """Pin sample, model, metric sources and local code before calling a judge service."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample-dir', required=True, type=Path)
    parser.add_argument('--judge', choices=['deepseek_v4_pro', 'glm5'], required=True)
    parser.add_argument('--base-url', required=True, help='OpenAI-compatible endpoint including /v1')
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--concurrency', type=int, default=16)
    parser.add_argument('--retries', type=int, choices=[0, 1, 2], default=2)
    args = parser.parse_args()
    manifest = json.loads((args.sample_dir / 'manifest.json').read_text())
    sample = args.sample_dir / 'sample.jsonl'
    if sha256(sample) != manifest['sample_sha256']:
        raise ValueError('Sample checksum mismatch')
    rows = list(prepare_rows(read_jsonl(sample)))
    if len(rows) != manifest['records'] or not rows:
        raise ValueError('Sample count mismatch')
    from archive.triple_quality_eval.llm_judge_eval.native_metrics import build_metrics
    profile = json.loads((HERE / 'judges.json').read_text())[args.judge]
    metrics, metric_hashes = build_metrics(profile, args.base_url)
    config = dict(judge=args.judge, profile=profile, base_url=args.base_url,
                  sample_sha256=sha256(sample), manifest_sha256=sha256(args.sample_dir / 'manifest.json'),
                  ragas_version='0.3.9', metrics=dict(factual_precision='FactualCorrectness:precision:high:high',
                  context_recall='LLMContextRecall:reference=text:retrieved_contexts=[response]'),
                  metric_source_hashes=metric_hashes, max_tokens=8192, native_temperature=0.01,
                  enable_thinking=False, max_row_retries=args.retries,
                  code={p.name:sha256(p) for p in sorted(HERE.glob('*.py'))})
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config_path = args.output_dir / 'run_config.json'
        if config_path.exists() and json.loads(config_path.read_text()) != config:
            raise ValueError('Run identity changed; use a new output directory')
        write_json(config_path, config)
        report = asyncio.run(run_rows(rows, args.output_dir, signature, metrics, args.concurrency, args.retries))
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit('Incomplete judge evaluation; failures are preserved')


if __name__ == '__main__':
    main()
