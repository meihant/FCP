"""Build probe training with an optional strict frequency cutoff and fixed held-out facts."""
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def normalize_answer(text):
    """Return the original probe's punctuation-removing answer key for input text."""
    return ' '.join(re.sub(r'[^\w\s]', '', str(text).strip().lower()).split())


def normalize_source(text):
    """Return the source-frequency table key, which replaces punctuation with spaces."""
    return re.sub(r'[^\w]+', ' ', str(text or '').casefold()).strip()


def read_rows(path):
    """Yield JSON objects from a UTF-8 JSONL path without retaining the entire file."""
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def completion_prefix(template, subject):
    """Instantiate a valid answer-final [X]/[Y] template; return None if unsupported."""
    if template.count('[X]') != 1 or template.count('[Y]') != 1:
        return None
    if not re.fullmatch(r'[\s.!?,;:\"\x27)\]]*', template.split('[Y]')[1]):
        return None
    prefix = template.split('[Y]')[0]
    if '[X]' not in prefix:
        return None
    return prefix.replace('[X]', subject).rstrip()


def iter_source_facts(source):
    """Read original T-REx/BEAR/MyriadLAMA facts with their historical eligibility rules."""
    import pyarrow.parquet as pq
    root = Path(source)
    templates = {r['relation']: r['template'] for r in read_rows(root / 'trex/relations.jsonl')}
    tail = re.compile(r'\[MASK\]\s*[.!?,;:\"\x27)\]]*\s*$', re.I)
    for path in sorted((root / 'trex/TREx').glob('*.jsonl')):
        for row in read_rows(path):
            if not any(tail.search(e.get('masked_sentence', '')) for e in row.get('evidences', [])):
                continue
            subject, relation, answer = row['sub_label'], row['predicate_id'], row['obj_label']
            template = templates.get(relation, '')
            if '[X]' in template and '[Y]' in template:
                yield 'trex', subject, relation, answer
    bear = pq.read_table(root / 'bear.parquet').to_pylist()
    bear.sort(key=lambda r: (str(r['relation']), str(r.get('item', '')), int(r.get('template_index', 0)), str(r.get('composite_id', ''))))
    for row in bear:
        if completion_prefix(row['template'], row['subject']):
            yield 'bear', row['subject'], str(row['relation']), row['answer_options'][int(row['correct'])]
    for batch in pq.ParquetFile(root / 'myriadlama.parquet').iter_batches(batch_size=8192):
        for row in batch.to_pylist():
            objects, uris = row.get('obj_ents') or [], row.get('obj_uris') or []
            subject, relation = row.get('sub_ent'), row.get('rel_uri')
            if len(objects) == len(uris) == 1 and isinstance(uris[0], str) and uris[0].strip() and subject and relation:
                if completion_prefix(str(row.get('template') or ''), subject):
                    yield 'myriadlama', subject, str(relation), objects[0]


def build_probe_population(config):
    """Return frequency-filtered training, original validation/test and fixed recall inputs.

    Existing held-out subjects remain excluded from training across all datasets.
    Only facts expressible in the unchanged candidate pools and reviewed templates
    are usable; excluded facts and unknown frequency counts are recorded explicitly.
    """
    threshold = config.get('training_frequency_threshold')
    assert threshold is None or (type(threshold) is int and threshold >= 0), 'Invalid training frequency threshold'
    sources = config['data']
    old = json.loads(Path(sources['facts']).read_text())
    pools = json.loads(Path(sources['candidate_pools']).read_text())
    catalogs = json.loads(Path(sources['templates']).read_text())
    counts = {}
    for row in read_rows(sources['frequencies']):
        key = row['dataset'], normalize_source(row['subject']), normalize_source(row['object'])
        if key in counts:
            assert counts[key] == row['document_count']
        counts[key] = row['document_count']
    recall, old_rows = {}, {}
    for dataset, path in sources['recall'].items():
        original = list(read_rows(path))
        for row in original:
            assert row['candidates'] == pools[dataset][row['relation']]
            old_rows[row['id']] = row
        recall[dataset] = [dict(r, phrases=r['phrases'][:3]) for r in original if r['cooccurrence_document_count'] > config['evaluation_threshold']]
    heldout = {r['subject_key'] for r in old if r['split'] in ('validation', 'test')}
    heldout |= {normalize_answer(r['subject']) for r in old if r['split'] in ('validation', 'test')}
    audit = Counter()
    grouped, objects = {}, defaultdict(set)
    for dataset, subject, relation, answer in iter_source_facts(sources['source_dir']):
        audit['raw_eligible_rows'] += 1
        if not subject or not answer:
            audit['empty_entity'] += 1
            continue
        subject_key, object_key = normalize_answer(subject), normalize_answer(answer)
        objects[subject_key, relation].add(object_key)
        key = subject_key, relation, object_key
        candidates = pools.get(dataset, {}).get(relation)
        if not candidates or relation not in catalogs.get(dataset, {}):
            audit['outside_frozen_relation_universe'] += 1
            continue
        labels = [normalize_answer(x) == object_key for x in candidates]
        if not any(labels) or all(labels):
            audit['no_positive_negative_in_unchanged_pool'] += 1
            continue
        if subject_key in heldout:
            audit['heldout_subject'] += 1
            continue
        if key in grouped:
            audit['duplicate_training_fact'] += 1
            continue
        phrases = []
        for template in catalogs[dataset][relation][:3]:
            query = completion_prefix(template['template'], subject)
            assert query
            phrases.append(dict(template, query=query))
        assert len(phrases) == 3 and len({p['query'] for p in phrases}) == 3
        frequency = counts.get((dataset, normalize_source(subject), normalize_source(answer)))
        fact_id = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:20]
        grouped[key] = dict(fact_id=fact_id, id='expanded:' + fact_id, dataset=dataset, subject=subject,
                            subject_key=subject_key, relation=relation, gold={'text': answer, 'aliases': [answer]},
                            object_key=object_key, split='train', query=phrases[0]['query'], phrases=phrases,
                            cooccurrence_document_count=frequency)
    train = []
    for key, row in sorted(grouped.items()):
        if len(objects[key[:2]]) != 1:
            audit['ambiguous_training_subject_relation'] += 1
            continue
        frequency = row['cooccurrence_document_count']
        if threshold is not None:
            if frequency is None:
                audit['training_frequency_unknown_excluded'] += 1
                continue
            if frequency <= threshold:
                audit['training_frequency_at_or_below_threshold_excluded'] += 1
                continue
        train.append(row)
    validation, test = [], []
    for old_row in old:
        if old_row['split'] not in ('validation', 'test'):
            continue
        row = dict(old_row, phrases=old_rows[old_row['id']]['phrases'][:3])
        assert row['query'] == row['phrases'][0]['query']
        if row['split'] == 'validation':
            validation.append(row)
        elif row['cooccurrence_document_count'] > config['evaluation_threshold']:
            test.append(row)
    train_subjects = {r['subject_key'] for r in train}
    assert not train_subjects & heldout
    assert len({r['fact_id'] for r in train + validation + test}) == len(train + validation + test)
    assert not {r['subject_key'] for r in validation} & {r['subject_key'] for r in test}
    audit.update(training_facts=len(train), validation_facts=len(validation), test_facts=len(test),
                 training_frequency_le50=sum(r['cooccurrence_document_count'] is not None and r['cooccurrence_document_count'] <= 50 for r in train),
                 training_frequency_unknown=sum(r['cooccurrence_document_count'] is None for r in train))
    assert train and validation and test
    return dict(train=train, validation=validation, test=test, pools=pools, recall=recall, audit=dict(audit))
