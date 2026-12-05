"""Prepare full supporting paragraphs for HotpotQA and the deterministic BaRDa split."""
import argparse
import csv
import hashlib
from pathlib import Path
from archive.evaluation.io import write_json, write_jsonl


def hotpot_rows(source, split, selected_ids=None):
    """Keep complete supporting paragraphs, validating every cited sentence position."""
    for raw in source:
        identifier = str(raw['id'])
        if selected_ids is not None and identifier not in selected_ids:
            continue
        contexts = dict(zip(raw['context']['title'], raw['context']['sentences']))
        support = raw['supporting_facts']
        titles = list(dict.fromkeys(support['title']))
        if not titles or any(title not in contexts or not 0 <= index < len(contexts[title])
            for title,index in zip(support['title'],support['sent_id'])):
            raise ValueError('Unresolvable HotpotQA evidence')
        yield dict(id=identifier, dataset='hotpotqa', split=split, query=raw['question'].strip(),
            answers=[raw['answer']], target=raw['answer'], context='\n\n'.join(''.join(contexts[title]).strip() for title in titles),
            context_title=' + '.join(titles), oracle_source='hotpot_official_complete_supporting_paragraphs')


def barda_rows(path):
    """Read positional TSV fields, avoiding the duplicate BaRDa column name 'type'."""
    with open(path, encoding='utf-8') as stream:
        reader = csv.reader(stream, delimiter='\t')
        next(reader)
        for raw in reader:
            if len(raw) < 7 or raw[1] != 'entailment':
                continue
            if ' |- ' not in raw[2]:
                raise ValueError('Malformed BaRDa entailment')
            premises, hypothesis = raw[2].split(' |- ', 1)
            yield dict(id=raw[0], dataset='barda_entailment', source_text='Premises: %s\nHypothesis: %s' % (premises.replace(' & ',' '),hypothesis),
                gold='valid' if raw[4]=='T' else 'invalid', validity=raw[4]=='T', rule_type=raw[5], source=raw[6])


def stable_split(rows):
    """Reproduce the SHA-256 ID-based 80/20 split; this is not an official test split."""
    train, test = [], []
    for row in rows:
        bucket = int(hashlib.sha256(str(row['id']).encode()).hexdigest()[:8],16) / float(16**8)
        (test if bucket < 0.2 else train).append(row)
    return train, test


def main():
    """Fetch public source data and write portable reasoning JSONL inputs."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['hotpotqa','barda'], required=True)
    parser.add_argument('--split', default='validation')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--ids', type=Path, help='Frozen source IDs, one per line, for the paper subset')
    parser.add_argument('--output-dir', required=True, type=Path)
    args=parser.parse_args()
    if args.dataset=='hotpotqa':
        from datasets import load_dataset
        source=load_dataset('hotpotqa/hotpot_qa','distractor',split=args.split,revision=args.revision)
        selected=set(args.ids.read_text().splitlines()) if args.ids else None
        rows=list(hotpot_rows(source,args.split,selected))
        if selected is not None and {row['id'] for row in rows} != selected:
            raise ValueError('Frozen HotpotQA IDs missing from upstream source')
        write_jsonl(args.output_dir/('hotpotqa_'+args.split+'.jsonl'),rows)
        counts={args.split:len(rows)}
    else:
        source=args.input
        if source is None:
            from huggingface_hub import hf_hub_download
            source=hf_hub_download('tasksource/BarDA','BaRDa Dataset - BaRDa-dataset.tsv',repo_type='dataset',revision=args.revision)
        train,test=stable_split(list(barda_rows(source)))
        write_jsonl(args.output_dir/'barda_train.jsonl',train)
        write_jsonl(args.output_dir/'barda_test.jsonl',test)
        counts={'train':len(train),'test':len(test)}
    write_json(args.output_dir/(args.dataset+'.manifest.json'),dict(dataset=args.dataset,revision=args.revision,counts=counts,
        protocol='complete supporting paragraphs' if args.dataset=='hotpotqa' else 'deterministic ID-hash 80/20; not official split'))


if __name__=='__main__':
    main()
