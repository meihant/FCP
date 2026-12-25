"""Use the official Qwen3 yes/no relevance template, retaining one nested Top-20 list."""
import time, math

def pad_ranked_hits(hits, size=20):
    """Repeat a nonempty ranked prefix cyclically, recording every copied rank."""
    assert hits and 0 < len(hits) <= size, 'Cannot pad an empty or oversized list'
    top = [dict(hit) for hit in hits]
    count = len(top)
    repeats = []
    while len(top) < size:
        rank = (len(top) - count) % count
        repeats.append(dict(position=len(top)+1, source_rank=rank+1, id=top[rank]['id']))
        top.append(dict(top[rank], repeated_from_rank=rank+1))
    return top, repeats


def load_reranker(checkpoint):
    """Load the Qwen3 yes/no scorer used by both retrieval entrypoints."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(checkpoint, padding_side='left', local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, attn_implementation='sdpa', local_files_only=True).cuda().eval()
    prefix = '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    suffix = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    pt = tok.encode(prefix, add_special_tokens=False)
    st = tok.encode(suffix, add_special_tokens=False)
    yes = tok.convert_tokens_to_ids('yes')
    no = tok.convert_tokens_to_ids('no')

    def compute(pairs):
        """Score question-document relevance using the official Qwen3 yes/no logits."""
        text = ['<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n<Query>: ' + q + '\n<Document>: ' + d for q, d in pairs]
        ids = [pt + x + st for x in tok(text, add_special_tokens=False, truncation=False)['input_ids']]
        assert max(map(len, ids)) <= 8192
        inputs = tok.pad({'input_ids': ids}, padding=True, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            logits = model(**inputs, logits_to_keep=1).logits[:, -1, :].float()
            assert torch.isfinite(logits).all()
            return torch.softmax(logits[:, [no, yes]], -1)[:, 1].cpu().tolist()
    return compute


def main():
    """Rank the cached candidates and retain one nested Top-20 list per question."""
    from protocol import CONFIG_FILE, OUTPUT, DATASETS, read_json, write_json, file_hash, object_hash, verify_config
    p = verify_config()
    ready = read_json(OUTPUT / 'INPUTS_READY.json')
    assert ready['passed'] and ready['plan_sha256'] == file_hash(CONFIG_FILE)
    compute = load_reranker(p['reranker'])
    for dataset in DATASETS:
        rows = read_json(OUTPUT / dataset / 'data.json')
        for start in range(0, len(rows), 16):
            batch = rows[start:start + 16]
            pending = []
            pairs = []
            for r in batch:
                key = object_hash(r['question'])
                c = read_json(OUTPUT / dataset / 'candidates' / (key + '.json'))
                path = OUTPUT / dataset / 'ranked' / (key + '.json')
                assert c['plan_sha256'] == file_hash(CONFIG_FILE) and c['question'] == r['question']
                if path.exists():
                    assert read_json(path)['candidate_sha256'] == object_hash(c) and read_json(path)['plan_sha256'] == file_hash(CONFIG_FILE)
                    continue
                pending.append((r, c, len(pairs)))
                pairs.extend(((r['question'], h['text']) for h in c['hits']))
            scores = []
            t = time.monotonic()
            for off in range(0, len(pairs), 32):
                scores.extend(compute(pairs[off:off + 32]))
            for r, c, offset in pending:
                ss = scores[offset:offset + len(c['hits'])]
                assert len(ss) == len(c['hits']) and all((math.isfinite(x) for x in ss))
                ranked = sorted(range(len(ss)), key=lambda i: (-ss[i], i))
                top = [dict(c['hits'][i], rerank_score=ss[i], candidate_rank=i + 1) for i in ranked[:20]]
                metadata = {}
                if p.get('repeat_short_lists', False):
                    count = len(top)
                    top, repeats = pad_ranked_hits(top)
                    metadata = dict(unique_top_count=count, repeated_positions=repeats)
                write_json(OUTPUT / dataset / 'ranked' / (object_hash(r['question']) + '.json'), dict(question=r['question'], hits=top, candidate_sha256=object_hash(c), ranked_candidate_positions=ranked, scores=ss, plan_sha256=file_hash(CONFIG_FILE), **metadata))
            print('RERANK', dataset, start + len(batch), '/', len(rows), 'seconds', time.monotonic() - t, flush=True)
    write_json(OUTPUT / 'RERANK_READY.json', dict(passed=True, plan_sha256=file_hash(CONFIG_FILE)))
