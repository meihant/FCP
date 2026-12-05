"""Prepare unfiltered T-REx, BEAR, and MyriadLAMA facts for corpus co-occurrence scanning."""
import argparse
import hashlib
import json
from pathlib import Path
import re
from archive.evaluation.io import read_jsonl, write_json, write_jsonl
from archive.evaluation.parametric_knowledge_probing.cooccurrence import normalize


def suffix_prefix(template, subject):
    """Convert an answer-final [X]/[Y] template to a completion prefix."""
    if template.count('[Y]') != 1 or '[X]' not in template:
        return None
    if not re.search(r'\[Y\]\s*[.!?,;:\"\x27)\]]*\s*$', template):
        return None
    return template.split('[Y]')[0].replace('[X]', subject).strip()


def prepare_rows(dataset, source, templates=None):
    """Apply dataset-specific tail-template and single-object filters, then deduplicate facts."""
    seen = set()
    for row in source:
        if dataset == 'trex':
            if not any(re.search(r'\[MASK\]\s*[.!?,;:\"\x27)\]]*\s*$', item.get('masked_sentence',''), re.I) for item in row.get('evidences', [])):
                continue
            subject, relation, obj = row['sub_label'], row['predicate_id'], row['obj_label']
            template = (templates or {}).get(relation, '')
            if '[X]' not in template or '[Y]' not in template:
                continue
            query = template.replace('[X]', subject).split('[Y]', 1)[0].rstrip()
            key = (normalize(subject), relation, normalize(obj))
        elif dataset == 'bear':
            subject, relation = row['subject'], str(row['relation'])
            query = suffix_prefix(row['template'], subject)
            obj = row['answer_options'][int(row['correct'])]
            key = (normalize(subject), relation, normalize(obj))
        else:
            objects, uris = row.get('obj_ents') or [], row.get('obj_uris') or []
            if len(objects) != 1 or len(uris) != 1 or not isinstance(uris[0], str) or not uris[0].strip():
                continue
            subject, relation, obj = row.get('sub_ent'), row.get('rel_uri'), objects[0]
            if not subject or not relation:
                continue
            query = suffix_prefix(str(row.get('template') or ''), subject)
            key = (row.get('sub_uri') or normalize(subject), relation, uris[0])
        if not subject or not obj or not query or key in seen:
            continue
        seen.add(key)
        identifier = hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:24]
        yield dict(id=dataset+':'+identifier, dataset=dataset, subject=subject,
            relation=str(relation), object=obj, query=query, aliases=[obj])


def main():
    """Download public HF benchmarks or read an official local T-REx extraction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['trex','bear','myriadlama'], required=True)
    parser.add_argument('--input', type=Path, help='JSONL file or T-REx directory')
    parser.add_argument('--relations', type=Path, help='Official LAMA relations.jsonl, required for T-REx')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    templates = None
    if args.dataset == 'trex':
        if not args.input or not args.relations:
            parser.error('T-REx requires --input TREx directory and --relations relations.jsonl; use download.py first')
        templates = {row['relation']: row['template'] for row in read_jsonl(args.relations)}
        paths = sorted(args.input.glob('*.jsonl')) if args.input.is_dir() else [args.input]
        source = (row for path in paths for row in read_jsonl(path))
    elif args.input:
        source = read_jsonl(args.input)
    else:
        from datasets import load_dataset
        repo, config, split = ('lm-pub-quiz/BEAR','BEAR','test') if args.dataset == 'bear' else ('iszhaoxin/MyriadLAMA',None,'train')
        source = load_dataset(repo, config, split=split, revision=args.revision)
    if args.dataset == 'bear':
        source = sorted(source, key=lambda row: (str(row['relation']), str(row.get('item','')), int(row.get('template_index',0)), str(row.get('composite_id',''))))
    rows = list(prepare_rows(args.dataset, source, templates))
    write_jsonl(args.output, rows)
    write_json(args.output+'.manifest.json', dict(dataset=args.dataset, revision=args.revision,
        n=len(rows), filter='tail completion; one object; deduplicated fact; co-occurrence applied in a separate step'))


if __name__ == '__main__':
    main()
