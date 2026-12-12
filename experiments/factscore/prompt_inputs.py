"""Input-only extension to the latest frozen FActScore generation driver."""
import pickle
import random
import re
from protocol import *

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

def prepare_prompts(tok, rows, model_spec, folder):
    """Persist native or random-ChatML inputs without truncating the evidence tail."""
    from eval.share import build_generation_prompt as model_input
    from train.preprocessing import build_reconstruction_prompt as prompt
    mode = model_spec['input_mode']
    assert mode in ('native', 'random_chatml', 'raw', 'guided_triples')
    if mode == 'random_chatml':
        expected = {'[Start]':49153, '[Mid-SR]':49154, '[Mid-RO]':49155, '[End]':49156, '<|im_end|>':2}
        assert all(tok.convert_tokens_to_ids(k) == v for k,v in expected.items()), 'Donor tokenizer mismatch'
        assert tok.encode('\n', add_special_tokens=False) == [198], 'Donor separator mismatch'
        empty_template = tok.encode(prompt(''))
        boundary = empty_template.index(tok.convert_tokens_to_ids('<|im_end|>'))
        header = empty_template[:boundary]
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
        if mode in ('raw', 'guided_triples'):
            content = r['context'] if mode == 'raw' else r['triples']
            if model_spec['method'] == 'vanilla':
                content = plain_triples(content) if mode == 'guided_triples' else content
                text = content + '\n\n' + r['completion']
            else:
                text = prompt(content) + r['completion']
            r['fallback_to_raw'] = False
            ids = tok.encode(text)
        elif mode == 'native':
            text = model_input(model_spec['method'], r, anonymous=r.get('anonymous'))
            if model_spec['method'] == 'fcp' and len(tok.encode(text)) + 128 > 8192:
                r['fallback_to_raw'] = True
                text = model_input('fcp', r, force_raw=True)
            ids = tok.encode(text)
        else:
            # Encode jointly at the assistant/newline/evidence boundary.
            empty_ids = tok.encode(prompt('') + tail_text)
            assert empty_ids[:boundary] == header
            suffix = empty_ids[boundary:]
            key = [r['source_id'], r['context'], r['completion']]
            facts, trace = sample(pool, len(evidence_ids), key) if pool is not None else ([], [])
            ids = header + facts + suffix
            assert ids[:boundary] + ids[boundary+len(facts):] == empty_ids
            r['fallback_to_raw'] = False
            extra = dict(facts_tokens=len(facts), donor_trace=trace,
                         assistant_suffix_tokens=len(suffix), assistant_suffix_sha256=digest(suffix))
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
