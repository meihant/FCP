"""Compute official-style multi-hop answer F1, including yes/no/noanswer handling."""
import argparse
from archive.evaluation.io import read_jsonl, unique_ids, write_json
from archive.evaluation.factoid_qa.oracle_qa import exact_match, normalize_answer, token_f1


def reasoning_f1(prediction, answers):
    """Use maximum reference F1, with the official categorical-answer mismatch rule."""
    special={'yes','no','noanswer'}
    scores=[]
    for answer in answers:
        left,right=normalize_answer(prediction),normalize_answer(answer)
        scores.append(0.0 if (left in special or right in special) and left!=right else token_f1(prediction,[answer]))
    return max(scores,default=0.0)


def main():
    """Join predictions and references by exact ordered IDs before computing F1 and EM."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',required=True)
    parser.add_argument('--references',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    predictions=list(read_jsonl(args.predictions)); references=list(read_jsonl(args.references))
    if unique_ids(predictions)!=unique_ids(references):
        raise ValueError('Predictions and references must have identical ordered IDs')
    n=len(references)
    write_json(args.output,dict(n=n,
        f1=sum(reasoning_f1(p['prediction'],r['answers']) for p,r in zip(predictions,references))/n if n else None,
        exact_match=sum(exact_match(p['prediction'],r['answers']) for p,r in zip(predictions,references))/n if n else None))


if __name__=='__main__':
    main()
