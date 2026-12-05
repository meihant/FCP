"""Count subject/object document co-occurrence in a Hugging Face pretraining corpus."""
import argparse
from collections import defaultdict
import re
from eval.resources import PRETRAIN_DATASET, corpus_revision
from archive.evaluation.io import read_jsonl, sha256, write_json, write_jsonl


def normalize(text):
    """Casefold and collapse punctuation to match the original surface-count protocol."""
    return re.sub(r'[^\w]+', ' ', str(text or '').casefold()).strip()


def build_matcher(rows):
    """Construct an Aho-Corasick index with whole-normalized-token boundaries."""
    import ahocorasick
    patterns = sorted({normalize(row[key]) for row in rows for key in ('subject', 'object') if normalize(row[key])})
    identifiers = {pattern: index for index, pattern in enumerate(patterns)}
    automaton = ahocorasick.Automaton()
    for pattern, index in identifiers.items():
        automaton.add_word(' ' + pattern + ' ', index)
    automaton.make_automaton()
    by_subject = defaultdict(list)
    for index, row in enumerate(rows):
        subject, obj = normalize(row['subject']), normalize(row['object'])
        if not subject or not obj:
            raise ValueError('Subject and object must both be nonempty')
        by_subject[identifiers[subject]].append((index, identifiers[obj]))
    return automaton, by_subject


def document_hits(text, automaton, by_subject):
    """Return each pair once per document, even when an entity occurs many times."""
    found = {value for _, value in automaton.iter(' ' + normalize(text) + ' ')}
    return [index for subject in found for index, obj in by_subject.get(subject, ()) if obj in found]


def filter_relations(rows, threshold=50):
    """Retain strict count > threshold and build distinct object pools within each relation."""
    if threshold < 0:
        raise ValueError('threshold must be nonnegative')
    kept = [dict(row) for row in rows if row['document_count'] > threshold]
    pools = defaultdict(dict)
    for row in kept:
        key = (row.get('dataset', ''), str(row['relation']))
        pools[key].setdefault(normalize(row['object']), row['object'])
    for row in kept:
        key = (row.get('dataset', ''), str(row['relation']))
        row['candidates'] = [{'text': text, 'aliases': [text]} for text in pools[key].values()]
        row['gold'] = {'text': row['object'], 'aliases': row.get('aliases', [row['object']])}
        row['candidate_relation'] = str(row['relation'])
    return kept


def main():
    """Scan the specified corpus or refilter cached counts using a new threshold."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--facts', required=True)
    parser.add_argument('--dataset', default=PRETRAIN_DATASET, help='HF dataset containing the exact pretraining documents')
    parser.add_argument('--config', default=None)
    parser.add_argument('--split', default='train')
    parser.add_argument('--revision', default=None)
    parser.add_argument('--text-field', default='text')
    parser.add_argument('--threshold', type=int, default=50)
    parser.add_argument('--counts-only-input', action='store_true')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    args.revision = corpus_revision(args.dataset, args.revision)
    rows = list(read_jsonl(args.facts))
    if not rows:
        parser.error('No facts supplied')
    document_count = None
    if not args.counts_only_input:
        if not args.dataset:
            parser.error('--dataset is required to scan pretraining documents')
        from datasets import load_dataset
        corpus = load_dataset(args.dataset, args.config, split=args.split, revision=args.revision, streaming=True)
        matcher, by_subject = build_matcher(rows)
        counts = [0] * len(rows)
        document_count = 0
        for document in corpus:
            text = document[args.text_field]
            if not isinstance(text, str):
                raise ValueError('Corpus text must be a string')
            for index in document_hits(text, matcher, by_subject):
                counts[index] += 1
            document_count += 1
        rows = [dict(row, document_count=count) for row, count in zip(rows, counts)]
        write_jsonl(args.output + '.counts.jsonl', rows)
    kept = filter_relations(rows, args.threshold)
    write_jsonl(args.output, kept)
    write_json(args.output + '.manifest.json', dict(vars(args), facts_sha256=sha256(args.facts),
        comparison='document_count > threshold', scanned_documents=document_count,
        input_facts=len(rows), retained_facts=len(kept), candidate_pool='unique retained objects in the same dataset and relation'))


if __name__ == '__main__':
    main()
