"""Exercise the public dataset FCPPipeline runner on real GPUs and cache states."""
import argparse
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from eval.generation import add_fcp_arguments, generate_fcp_predictions
from eval.share import read_json, write_json, hash_file
from eval.evaluation import evaluate_predictions


def main():
    """Run one cache state in a fresh process; cached mode needs only one visible GPU."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['missing','cached','partial','fresh'],required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--extractor',type=Path,required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    add_fcp_arguments(parser)
    args=parser.parse_args()
    with (gzip.open if str(args.data).endswith('.gz') else open)(args.data,'rt') as handle:
        original=json.load(handle)
    ordered=sorted(original,key=lambda row:len(row['context']))
    rows=[dict(ordered[round(i*(len(ordered)-1)/7)]) for i in range(8)]
    for row in rows:
        row.pop('triples',None)
    if args.phase=='partial':
        rows[0]['context']+=' This passage is used for a cache validation check.'
    args.backend='vllm'
    args.reuse_triples=args.phase!='fresh'
    args.out.mkdir(parents=True,exist_ok=True)
    args.data=args.out/'runtime_input.json'
    write_json(args.data,rows)
    generate_fcp_predictions(args,'nq',rows)
    plan=read_json(args.out/'RESOURCE_PLAN.json')
    expected={'missing':8,'cached':0,'partial':1,'fresh':8}[args.phase]
    assert plan['missing']==expected,plan
    predictions=[json.loads(line) for line in (args.out/'predictions.jsonl').read_text().splitlines()]
    assert sum(not p['reused_triples'] for p in predictions)==expected
    assert len(predictions)==8 and all(0<len(p['generated_token_ids'])<=32 for p in predictions)
    before=hash_file(args.out/'predictions.jsonl')
    # A completed resume must not load models, re-extract or change predictions.
    generate_fcp_predictions(args,'nq',rows)
    assert hash_file(args.out/'predictions.jsonl')==before
    write_json(args.out/'GPU_CACHE_SMOKE_PASSED.json',dict(passed=True,phase=args.phase,
        resource_plan=plan,score=evaluate_predictions(predictions,rows,'nq'),identical_resume=True))
    print('GPU_CACHE_SMOKE_PASSED',args.phase,plan,flush=True)


if __name__=='__main__':
    main()
