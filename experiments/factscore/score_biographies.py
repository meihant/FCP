"""Use the retained OpenFActScore algorithm on golden-conditioned biographies."""
import argparse
from contextlib import chdir
import math
import os
import sys
from protocol import *
sys.path.insert(0, str(SCORER))


def score_texts(rows, cache_dir):
    """Score ordered topic/biography pairs with the configured OpenFActScore models."""
    # Growing OLMo KV caches can fragment CUDA memory in large batches.
    # Set the allocator before importing PyTorch in the scoring process.
    if 'PYTORCH_CUDA_ALLOC_CONF' not in os.environ:
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    from transformers import set_seed
    from factscore.factscorer import FactScorer
    set_seed(42)
    is_npm = CONFIG['scoring']['is_npm']
    if is_npm:
        os.environ['FACTSCORE_NPM_MODEL'] = str(RESOURCES / 'models/npm-single')
    os.environ['FACTSCORE_RETRIEVAL_MODEL'] = str(RESOURCES / 'models/gtr-t5-large')
    retrieval_batch = int(os.environ.get('FACTSCORE_RETRIEVAL_BATCH_SIZE', '128'))
    afg_batch = int(os.environ.get('FACTSCORE_AFG_BATCH_SIZE', '128'))
    afv_batch = int(os.environ.get('FACTSCORE_AFV_BATCH_SIZE', '128'))
    if min(afg_batch, afv_batch, retrieval_batch) < 1:
        raise ValueError('FActScore batch sizes must be positive')
    batched = afg_batch > 1 or afv_batch > 1
    cache_dir = Path(cache_dir).resolve() / f'is_npm{int(is_npm)}-afg{afg_batch}-afv{afv_batch}-retrieval{retrieval_batch}'
    fs = FactScorer(afg_model=str(RESOURCES / 'models/OLMo-2-1124-7B-SFT'),
        afv_model=str(RESOURCES / 'models/gemma-3-4b-it'), is_npm=is_npm,
        data_dir=str(RESOURCES / 'eval_data'), model_dir=str(RESOURCES / 'models'),
        cache_dir=str(cache_dir), batch_size=retrieval_batch,
        abstain_detection_type='generic')
    topics = [r['topic'] for r in rows]
    texts = [r['output'] for r in rows]
    # The upstream NPM tokenizer reads roberta_stopwords.txt relative to the scorer.
    with chdir(SCORER):
        if batched:
            from batch_scoring import score_batched
            result = score_batched(fs, topics, texts, afg_batch, afv_batch)
        else:
            result = fs.get_score(topics, texts, gamma=10, verbose=True)
    result.update(afg_batch_size=afg_batch, afv_batch_size=afv_batch,
                  retrieval_batch_size=retrieval_batch)
    assert len(result['decisions']) == len(rows)
    # JSON null means no scored response, never a fabricated zero.
    for key in ['score', 'init_score', 'respond_ratio', 'num_facts_per_response']:
        result[key] = float(result[key]) if math.isfinite(float(result[key])) else None
    for decision in result['decisions']:
        if decision:
            for atom in decision:
                atom['is_supported'] = bool(atom['is_supported'])
    return result


def score(index, smoke=False):
    """Score complete generations or run the separate two-topic infrastructure smoke."""
    folder = OUT / MODELS[index]['name']
    done = read(folder / 'GENERATION_COMPLETE.json')
    assert done['passed'] and done['n'] == 500
    assert done['identity']['code'] == code_identity()
    assert done['identity']['model'] == MODELS[index]
    assert done['identity']['inputs_sha256'] == sha(OUT / 'evidence.json')
    assert read(folder / 'GPU_SMOKE_PASSED.json')['passed']
    assert done['predictions_sha256'] == sha(folder / 'generations.jsonl')
    inputs = verify_inputs()
    rows = [json.loads(line) for line in (folder / 'generations.jsonl').read_text().splitlines()]
    assert [r['topic'] for r in rows] == [r['topic'] for r in inputs]
    assets = read(RESOURCES / 'ASSETS_READY.json')
    assert assets['passed']
    if smoke:
        # Infrastructure smoke uses gold text so a model's valid empty answer
        # cannot prevent that model's full (possibly all-abstention) evaluation.
        rows = [dict(topic=r['topic'], output=' '.join(r['context'].split()[:80]))
                for r in inputs[:2]]
    else:
        assert read(folder / 'SCORING_GPU_SMOKE_PASSED.json')['passed']
    result = score_texts(rows, folder / ('score_smoke_cache' if smoke else 'score_cache'))
    result.update(n=len(rows), model=MODELS[index], scoring=CONFIG['scoring'],
        generation=CONFIG['generation'], topics=[r['topic'] for r in rows],
        source_code=code_identity(), assets_sha256=sha(RESOURCES / 'ASSETS_READY.json'),
        predictions_sha256=sha(folder / 'generations.jsonl'), seed=42,
        knowledge_source='enwiki-20230401 full topic article, standard FActScore retrieval; explicit two-article disambiguation for Francisco Urroz',
        topic_resolution=read(RESOURCES / 'TOPIC_RESOLUTION.json'),
        generation_evidence=read(OUT / 'EVIDENCE_READY.json'))
    if smoke:
        assert result['score'] is not None and any(result['decisions']), 'Scorer smoke produced no decisions'
        save(folder / 'SCORING_GPU_SMOKE_PASSED.json', dict(passed=True,
             smoke_only_input='first 80 words of golden evidence, excluded from reported model scores', result=result))
    else:
        save(folder / 'score.json', result)
    print('FACTSCORE', MODELS[index]['name'], result['score'], 'N', len(rows), flush=True)
