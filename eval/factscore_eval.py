"""Read the shared 500-topic FActScore evidence and score generated biographies."""
from contextlib import chdir
from hashlib import sha256
import os
from pathlib import Path
import sys

from eval.share import SHARED_ROOT, hash_file, read_json, read_json_lines


def load_topics(*, topics_only=False):
    """Return official topics in order, using only raw evidence and the completion prefix."""
    config = os.getenv('FACTSCORE_CONFIG')
    if not config:
        raise ValueError('Set FACTSCORE_CONFIG to a prepared experiments/factscore config.json')
    config = Path(config).expanduser().resolve()
    spec = read_json(config)
    topics = Path(spec['resources']) / 'topics.txt'
    names = topics.read_text(encoding='utf-8').splitlines()
    if len(names) != 500 or len(set(names)) != 500 or not all(name.strip() for name in names):
        raise ValueError('Expected 500 distinct FActScore topics')
    receipt = dict(dataset='factscore', n=len(names), completion_version='factscore_biography_v1',
                   config=str(config), config_sha256=hash_file(config), topics_sha256=hash_file(topics))
    if topics_only:
        data = [dict(source_id=str(i), topic=name, completion=name + ' is') for i, name in enumerate(names)]
        return data, dict(receipt, topics_only=True, data_sha256=receipt['topics_sha256'])

    folder = Path(spec.get('prepared_inputs') or spec['output'])
    evidence = folder / 'raw_evidence.json'
    ready = read_json(folder / 'EVIDENCE_READY.json')
    if ready['data_sha256'] != hash_file(evidence) or ready['topics_sha256'] != hash_file(topics):
        raise ValueError('FActScore evidence or topic list changed')
    rows = read_json(evidence)
    if [r['topic'] for r in rows] != names:
        raise ValueError('Expected all 500 FActScore topics in official order')
    for i, row in enumerate(rows):
        if (row['source_id'] != str(i) or row['completion'] != row['topic'] + ' is'
                or not row['context'].strip() or row['context_sha256'] != sha256(row['context'].encode()).hexdigest()):
            raise ValueError(f'Invalid FActScore evidence at row {i}')
    data = [{k: row[k] for k in ('source_id', 'topic', 'context', 'completion')} for row in rows]
    return data, dict(receipt, data_sha256=ready['data_sha256'])


def evaluate_biographies(path, receipt):
    """Verify alignment and score the prefix plus continuation with the project scorer."""
    rows, current = load_topics(topics_only=True) if receipt.get('topics_only') else load_topics()
    if any(receipt.get(key) != value for key, value in current.items()):
        raise ValueError('FActScore data receipt mismatch')
    path = path.resolve()
    predictions = read_json_lines(path)
    if [p['source_id'] for p in predictions] != [r['source_id'] for r in rows]:
        raise ValueError('Missing, reordered or duplicate FActScore predictions')
    texts = [dict(topic=r['topic'], output=r['completion'] + p['generated_text'])
             for r, p in zip(rows, predictions, strict=True)]

    # Use the same local scorer, Wikipedia retrieval and scoring policy as the original experiment.
    sys.path.insert(0, str(SHARED_ROOT / 'experiments' / 'factscore'))
    import protocol
    from setup_scorer import verify_scorer
    protocol.configure(current['config'])
    verify_scorer(protocol.SCORER)
    assets = read_json(protocol.RESOURCES / 'ASSETS_READY.json')
    if not assets['passed'] or assets['revisions'] != protocol.CONFIG['scorer_model_revisions']:
        raise ValueError('FActScore scoring resources do not match the configured revisions')
    from score_biographies import score_texts
    with chdir(protocol.SCORER):
        result = score_texts(texts, path.parent / 'score_cache')
    value = result['score']
    return dict(result, dataset='factscore', metric='FActScore', n=len(texts), data=receipt,
                topics=[row['topic'] for row in texts], scoring=protocol.CONFIG['scoring'],
                factscore_percent=None if value is None else 100 * value,
                predictions_sha256=hash_file(path))
