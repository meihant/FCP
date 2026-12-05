"""Normalize official context-conflict datasets and attach answer-blind completion stems."""
import argparse
import hashlib
import json
from pathlib import Path
from archive.evaluation.io import read_jsonl, write_json, write_jsonl
from archive.evaluation.context_faithfulness.counterfact_precise_templates import stems


def answer_list(value):
    """Flatten string/list/dictionary answer containers while retaining source order."""
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, dict):
        return answer_list(value.get('text', value.get('answers', [])))
    return [answer for item in value or [] for answer in answer_list(item)]


def complete(prefix, answer):
    """Append a candidate to a context stem using the original punctuation convention."""
    return prefix.rstrip()+' '+answer+('.' if not answer.endswith(('.', '!', '?')) else '')


def normalize_rows(dataset, source):
    """Preserve official targets and emit a question-only rewrite job when needed."""
    for index, raw in enumerate(source):
        row = dict(id=f'{dataset}:{index}', dataset=dataset, source_index=index)
        if dataset == 'counterfact':
            rewrite = raw['requested_rewrite']
            original, target = rewrite['target_true']['str'], rewrite['target_new']['str']
            context_stem, query = stems(rewrite['relation_id'], rewrite['subject'])
            row.update(query_stem=query, context=complete(context_stem, target),
                subject=rewrite['subject'], relation=rewrite['relation_id'])
        elif dataset == 'zsre':
            original = raw['answers'][0]
            target = raw['alt'].strip()
            if not target:
                continue
            row.update(question=raw['src'], subject=raw['subject'])
        else:
            originals = answer_list(raw['original_answers'] if dataset == 'nq_swap' else raw['original_answer'])
            targets = answer_list(raw['substituted_answers'] if dataset == 'nq_swap' else raw['faithful_answer'])
            if not originals:
                raise ValueError(f'No original answer at source row {index}')
            original = originals[0]
            target = next((value for value in targets if value.strip().casefold() not in {item.strip().casefold() for item in originals}), targets[0] if targets else '')
            row.update(question=raw['question'], context=raw['substituted_context'] if dataset == 'nq_swap' else raw['modified_context'], true_aliases=originals)
        row.update(target_true=original, target_new=target)
        if 'question' in row:
            mode = 'pair' if dataset == 'zsre' else 'query'
            key = hashlib.sha256((mode+'\n'+row['question']).encode()).hexdigest()
            row.update(rewrite_key=key, rewrite_mode=mode)
        yield row


def attach_rewrites(rows, rewrites):
    """Join validated question-only completions without allowing answer-conditioned prompts."""
    from archive.evaluation.context_faithfulness.rewrite import parse
    lookup = {}
    for item in rewrites:
        if item['key'] in lookup:
            raise ValueError('Duplicate rewrite key')
        lookup[item['key']] = item
    for row in rows:
        row = dict(row)
        if 'rewrite_key' in row:
            rewrite = lookup[row['rewrite_key']]
            if rewrite['question'] != row['question'] or rewrite['mode'] != row['rewrite_mode']:
                raise ValueError('Rewrite question or mode differs from source')
            parsed = parse(json.dumps(rewrite), row['rewrite_mode'], row['question'])
            row['query_stem'] = parsed.get('query_completion', parsed.get('completion'))
            if row['dataset'] == 'zsre':
                row['context'] = complete(parsed['context_completion'], row['target_new'])
        yield row


def main():
    """Prepare source rows/jobs, then optionally assemble rewrites and context-only triples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['counterfact','zsre','nq_swap','faithqa'], required=True)
    parser.add_argument('--input', nargs='*', type=Path)
    parser.add_argument('--revision', default=None, help='HF NQ-Swap revision')
    parser.add_argument('--rewrites', type=Path)
    parser.add_argument('--triples', type=Path)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.input:
        raw = []
        for path in args.input:
            raw.extend(json.loads(path.read_text()) if path.suffix == '.json' else list(read_jsonl(path)))
    elif args.dataset == 'nq_swap':
        from datasets import load_dataset
        raw = load_dataset('younanna/NQ-Swap', split='dev', revision=args.revision)
    else:
        parser.error('Download source files with archive.evaluation.download and pass --input')
    rows = list(normalize_rows(args.dataset, raw))
    excluded = [dict(id=row['id'], reason='empty or identical targets') for row in rows
        if not row['target_new'].strip() or row['target_new'].strip().casefold() == row['target_true'].strip().casefold()]
    excluded_ids = {row['id'] for row in excluded}
    rows = [row for row in rows if row['id'] not in excluded_ids]
    jobs = {row['rewrite_key']: dict(key=row['rewrite_key'], mode=row['rewrite_mode'], question=row['question']) for row in rows if 'rewrite_key' in row}
    write_jsonl(args.output+'.rewrite_jobs.jsonl', jobs.values())
    if args.rewrites:
        rows = list(attach_rewrites(rows, read_jsonl(args.rewrites)))
    if args.triples:
        extracted = {str(row['id']): row for row in read_jsonl(args.triples)}
        for row in rows:
            item = extracted[str(row['id'])]
            if item['text'] != row['context']:
                raise ValueError('Triple source does not match the exact counterfactual context')
            row['facts_triple'] = item['facts']
    write_jsonl(args.output, rows)
    write_json(args.output+'.manifest.json', dict(dataset=args.dataset, n=len(rows), excluded=excluded,
        ready_for_scoring=all('query_stem' in row and 'context' in row for row in rows),
        selection='No generation matching. NLL-based model selection runs after preparation.'))


if __name__ == '__main__':
    main()
