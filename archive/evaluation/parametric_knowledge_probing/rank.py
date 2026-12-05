"""Evaluate rank-one accuracy against length-normalized same-relation candidate NLL."""
import argparse
from eval.resources import model_revision
from archive.evaluation.io import read_jsonl, sha256, unique_ids, write_json, write_jsonl
from archive.evaluation.parametric_knowledge_probing.cooccurrence import normalize


def validate_pools(rows):
    """Verify identical same-relation pools and inclusion of the gold object in each pool."""
    unique_ids(rows)
    pools = {}
    for row in rows:
        key = (row.get('dataset', ''), str(row['relation']))
        pool = tuple(normalize(item['text']) for item in row['candidates'])
        if not pool or len(set(pool)) != len(pool):
            raise ValueError('Empty or duplicated candidate pool')
        if normalize(row['gold']['text']) not in pool:
            raise ValueError('Gold object is absent from candidate pool')
        if key in pools and pools[key] != pool:
            raise ValueError('Candidate pools differ within one relation')
        pools[key] = pool


def rank_record(row, scores):
    """Return rank and accuracy with a documented first-candidate tie break."""
    import math
    if len(scores) != len(row['candidates']) or not all(math.isfinite(s['avg_nll']) for s in scores):
        raise ValueError('Invalid candidate scores')
    order = sorted(range(len(scores)), key=lambda index: scores[index]['avg_nll'])
    gold = normalize(row['gold']['text'])
    rank = next(index+1 for index, item in enumerate(order) if normalize(row['candidates'][item]['text']) == gold)
    return dict(id=str(row['id']), dataset=row.get('dataset',''), relation=row['relation'],
        rank=rank, correct=rank == 1, prediction=row['candidates'][order[0]]['text'],
        gold=row['gold']['text'], candidates=row['candidates'], candidate_scores=scores,
        top_tie=sum(s['avg_nll'] == scores[order[0]]['avg_nll'] for s in scores) > 1)


def main():
    """Load a model, score every relation candidate, and report rank-one accuracy."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--revision', default=None)
    parser.add_argument('--representation', choices=['vanilla','fcp'], required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--device-map', default='auto')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    args.revision = model_revision(args.model, args.revision)
    rows = list(read_jsonl(args.input))
    validate_pools(rows)
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from archive.evaluation.nll import CHATML_TEMPLATE, apply_facts_text_template, score_candidates_under_prefixes
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    tokenizer.chat_template = CHATML_TEMPLATE
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
        device_map=args.device_map, torch_dtype='auto').eval()
    records = []
    for row in rows:
        prefix = row['query']
        if args.representation == 'fcp':
            prefix = apply_facts_text_template(tokenizer, prefix, '')
        _, scores = score_candidates_under_prefixes(model, tokenizer, [prefix], [row['candidates']],
            score_batch_size=args.batch_size, ppl_score_mode='avg_nll')
        records.append(rank_record(row, scores[0]))
    write_jsonl(args.output, records)
    write_json(args.output+'.summary.json', dict(n=len(records),
        rank1_accuracy=sum(row['correct'] for row in records)/len(records) if records else None,
        input_sha256=sha256(args.input), model=args.model, revision=args.revision,
        representation=args.representation, tie_rule='stable first candidate, matching the original rank evaluator',
        score='mean answer-token NLL; same-relation candidate pool'))


if __name__ == '__main__':
    main()
