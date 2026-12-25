"""Input-only extension to the latest frozen FActScore generation driver."""
import pickle
import random
import re
import hashlib
import json
from pathlib import Path

if __package__:
    from .protocol import CONFIG, save, sha
else:
    from protocol import CONFIG, save, sha

def plain_triples(text):
    """Remove triple markers and relation underscores, retaining entity punctuation and order."""
    blocks = re.findall(r'\[Start\](?:(?!\[Start\]|\[End\]).)*\[End\]', text, re.S)
    assert re.sub(r'\[Start\](?:(?!\[Start\]|\[End\]).)*\[End\]', '', text, flags=re.S).strip() == ''
    result = []
    for block in blocks:
        body = block[len('[Start]'):-len('[End]')]
        if '[Mid-SR]' in body:
            subject, rest = body.split('[Mid-SR]', 1)
            relation, separator, obj = rest.partition('[Mid-RO]')
            body = subject + ' ' + relation.replace('_', ' ') + (' ' + obj if separator else '')
        result.append(body.replace('[Mid-SR]', ' ').replace('[Mid-RO]', ' ').strip())
    return '\n'.join(result)

def digest(value):
    """Hash a seed/input payload using the historical compact JSON format."""
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()

def sample(pool, count, key):
    """Sample donor triples with replacement and clip to exactly count prefix tokens."""
    rng = random.Random(int(digest([42, key])[:32], 16))
    result, trace = [], []
    while len(result) < count:
        if result:
            result.append(198)
            if len(result) == count:
                break
        index = rng.randrange(len(pool))
        doc, donor = pool[index]
        assert donor[0] == 49153 and donor[-1] == 49156
        take = min(len(donor), count-len(result))
        result.extend(donor[:take])
        trace.append(dict(index=index, doc_id=doc, take=take, clipped=take < len(donor)))
    assert len(result) == count
    return result, trace

def control_ids(tok, row, method, mode, pool=None):
    """Build a matched input without replacing empty triples with raw text."""
    from train.preprocessing import build_reconstruction_prompt
    if mode in ('raw', 'guided_triples'):
        body = row['context'] if mode == 'raw' else row['triples']
        if method == 'vanilla':
            body = plain_triples(body) if mode == 'guided_triples' else body
            prefix = body + '\n\n'
        else:
            prefix = build_reconstruction_prompt(body)
        return tok.encode(prefix + row['completion']), {}

    if mode != 'random_chatml' or method != 'fcp' or not pool:
        raise ValueError('Random prefixes require an FCP checkpoint and the training donor pool')
    expected = {'[Start]': 49153, '[Mid-SR]': 49154, '[Mid-RO]': 49155, '[End]': 49156, '<|im_end|>': 2}
    if any(tok.convert_tokens_to_ids(k) != v for k, v in expected.items()) or tok.encode('\n', add_special_tokens=False) != [198]:
        raise ValueError('Donor pool and tokenizer differ')

    # Encode the assistant newline and the full evidence tail together.
    empty = build_reconstruction_prompt('') + row['context'] + '\n\n' + row['completion']
    ids = tok.encode(empty)
    boundary = ids.index(expected['<|im_end|>'])
    count = len(tok.encode(row['context'], add_special_tokens=False))
    key = [row['source_id'], row['context'], row['completion']]
    facts, trace = sample(pool, count, key)
    suffix = ids[boundary:]
    audit = dict(facts_tokens=len(facts), donor_trace=trace, assistant_suffix_tokens=len(suffix),
                 assistant_suffix_sha256=digest(suffix))
    return ids[:boundary] + facts + suffix, audit


def prepare_prompts(tok, rows, model_spec, folder):
    """Persist native or random-ChatML inputs without truncating the evidence tail."""
    from eval.share import build_generation_prompt as model_input
    mode = model_spec['input_mode']
    assert mode in ('native', 'random_chatml', 'raw', 'guided_triples')
    pool = None
    if mode == 'random_chatml':
        path = Path(CONFIG['donor_pool'])
        with path.open('rb') as f:
            pool = pickle.load(f)
    records = []
    for row in rows:
        r = dict(row)
        tail_text = r['context'] + '\n\n' + r['completion']
        evidence_ids = tok.encode(r['context'], add_special_tokens=False)
        extra = {}
        if mode == 'native':
            text = model_input(model_spec['method'], r, anonymous=r.get('anonymous'))
            if model_spec['method'] == 'fcp' and len(tok.encode(text)) + 128 > 8192:
                r['fallback_to_raw'] = True
                text = model_input('fcp', r, force_raw=True)
            ids = tok.encode(text)
        else:
            ids, extra = control_ids(tok, r, model_spec['method'], mode, pool)
            r['fallback_to_raw'] = False
        assert 0 < len(ids) <= 8192-128, (r['topic'], mode, len(ids))
        records.append(dict(source_id=r['source_id'], topic=r['topic'], mode=mode,
            context_sha256=r['context_sha256'], completion=r['completion'], input_ids=ids,
            input_sha256=digest(ids), raw_tail_text_sha256=hashlib.sha256(tail_text.encode()).hexdigest(),
            evidence_tokens=len(evidence_ids), fallback_to_raw=r.get('fallback_to_raw', False),
            rendered_prompt=tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False), **extra))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'actual_inputs.jsonl'
    content = ''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records)
    if path.exists():
        assert path.read_text() == content, 'Prepared inputs changed'
    else:
        path.write_text(content)
    save(folder / 'INPUTS_READY.json', dict(passed=True, n=len(records), mode=mode,
        sha256=sha(path), maximum_tokens=max(len(r['input_ids']) for r in records),
        additional_context_truncation=0, fallback=sum(r['fallback_to_raw'] for r in records)))
    return records
