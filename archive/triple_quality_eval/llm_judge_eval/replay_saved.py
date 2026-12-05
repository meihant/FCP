"""Recover fact precision and context recall from historical judge traces without inference."""
import argparse
import asyncio
import json
from pathlib import Path
from triples_extraction_pipeline.corpus_io import read_jsonl, sha256, write_json
from archive.triple_quality_eval.llm_judge_eval.prepare_sample import prepare_rows
from archive.triple_quality_eval.llm_judge_eval.recall_replay import native_score
from archive.triple_quality_eval.llm_judge_eval.verdict_audit import audit_precision
from archive.triple_quality_eval.llm_judge_eval.run_judges import summarize


async def replay(sample, precision_dir, recall_dir, output_dir):
    """Audit paired saved runs and write new results without modifying original artifacts."""
    import importlib.metadata
    if importlib.metadata.version('ragas') != '0.3.9':
        raise RuntimeError('Replay requires ragas==0.3.9')
    rows = list(prepare_rows(read_jsonl(sample)))
    if not rows:
        raise ValueError('Empty sample')
    # Require both metrics to come from the same judge and frozen sample.
    identities = []
    configs = {}
    for folder in (precision_dir, recall_dir):
        if sha256(folder / 'sample.jsonl') != sha256(sample):
            raise ValueError('Historical judge runs do not use the same frozen sample')
        config = json.loads((folder / 'run_config.json').read_text())
        profile = config['profile']
        identities.append((config['judge'], profile['repo'], profile['revision']))
        configs['precision' if folder == precision_dir else 'recall'] = sha256(folder / 'run_config.json')
    if identities[0] != identities[1]:
        raise ValueError('Cannot combine precision and recall from different judge checkpoints')
    output_dir.mkdir(parents=True, exist_ok=False)
    results = {}
    for row in rows:
        result = dict(id=row['id'], status='failed', scores={}, errors={}, audits={}, source_sha256={})
        for name, folder in [('factual_precision', precision_dir), ('context_recall', recall_dir)]:
            path = folder / 'rows' / (row['id'] + '.json')
            try:
                record = json.loads(path.read_text())
                if record['id'] != row['id']:
                    raise ValueError('Trace/sample ID mismatch')
                result['source_sha256'][name] = sha256(path)
                if name == 'factual_precision':
                    value, audit = audit_precision(row, record['calls'])
                else:
                    value, audit = await native_score(record)
                result['scores'][name] = value
                result['audits'][name] = audit
            except Exception as error:
                result['errors'][name] = dict(type=type(error).__name__)
        if not result['errors']:
            result['status'] = 'complete'
        write_json(output_dir / 'rows' / (row['id'] + '.json'), result)
        results[row['id']] = result
    report = summarize(rows, results)
    report.update(new_model_requests=0, sample_sha256=sha256(sample), judge_identity=identities[0],
                  source_config_sha256=configs,
                  replay_code={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')})
    write_json(output_dir / 'summary.json', report)
    write_json(output_dir / ('COMPLETE.json' if report['passed'] else 'INCOMPLETE.json'),
               dict(passed=report['passed'], summary_sha256=sha256(output_dir / 'summary.json')))
    return report


def main():
    """Replay the original two-judge precision branch and repaired context-recall traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', required=True, type=Path)
    parser.add_argument('--precision-dir', required=True, type=Path)
    parser.add_argument('--recall-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    report = asyncio.run(replay(args.sample, args.precision_dir, args.recall_dir, args.output_dir))
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit('Some traces could not be replayed; inspect failures')


if __name__ == '__main__':
    main()
