"""Golden-Wikipedia biographies from the available final 8k checkpoints."""
import argparse
import hashlib
import sys
from protocol import *



def run(index):
    """Generate all biographies with real GPU smoke, fixed decoding and resumable chunks."""
    import torch
    from transformers import set_seed
    from eval.share import restore_prediction
    set_seed(42)
    model_spec = MODELS[index]
    method = model_spec['method']
    folder = OUT / model_spec['name']
    rows = verify_inputs()
    identity = dict(model=model_spec,
        files={p.name: sha(p) for p in sorted(Path(model_spec['path']).glob('*'))
               if p.is_file() and p.suffix in {'.json', '.safetensors'}},
        inputs_sha256=sha(OUT / 'evidence.json'), code=code_identity())
    if (folder / 'GENERATION_COMPLETE.json').exists():
        done = read(folder / 'GENERATION_COMPLETE.json')
        assert done['identity'] == identity
        assert done['predictions_sha256'] == sha(folder / 'generations.jsonl')
        return
    if (folder / 'IDENTITY.json').exists():
        assert read(folder / 'IDENTITY.json') == identity, 'Refuse to reuse chunks from different inputs/code/model'
    else:
        save(folder / 'IDENTITY.json', identity)
    if method == 'colmlm':
        save(folder / 'actual_inputs.json', [dict(source_id=r['source_id'], context=r['context'], completion=r['completion']) for r in rows])
        os.environ['COLMLM_ANNOTATOR_MODEL'] = str(ANNOTATOR)
        from eval.share import activate_colmlm_dependency
        activate_colmlm_dependency(CONFIG['colmlm_vendor_src'])
        from baseline.colmlm import retrieval
        # Stage-local budget: retain the biography protocol without changing QA defaults.
        retrieval.MAX_ANSWER_TOKENS = 128
        OnlineSystem = retrieval.OnlineSystem
        system = OnlineSystem(model_spec['path'])
        tok = system.loaded.tokenizer
        def decode(group):
            """Decode a batch under the current method and return auditable token IDs."""
            predictions, audit, timing = system.run([r['context'] for r in group],
                [r['completion'] for r in group], [r['source_id'] for r in group],
                retrieval_only=model_spec.get('retrieval_only', False))
            return [dict(generated_text=p['answer'], generated_token_ids=p['content_tokens'],
                         retrieval=p, evidence_index=a) for p, a in zip(predictions, audit)]
    else:
        from eval.share import load_generation_model as load_model
        model, tok, eos, _ = load_model(model_spec['path'])
        model.config.use_cache = True
        for token in ['<end>', '<|im_end|>']:
            if token in tok.get_vocab():
                eos.add(tok.get_vocab()[token])
        from prompt_inputs import prepare_prompts
        prepared = prepare_prompts(tok, rows, model_spec, folder)
        for r, item in zip(rows, prepared):
            r.update(prompt=item['rendered_prompt'], ids=item['input_ids'], fallback_to_raw=item['fallback_to_raw'])
        def decode(group):
            """Decode a batch under the current method and return auditable token IDs."""
            encoded = tok.pad({'input_ids': [r['ids'] for r in group]}, padding=True,
                              return_tensors='pt').to('cuda')
            with torch.inference_mode():
                generated = model.generate(**encoded, do_sample=False, max_new_tokens=128,
                    repetition_penalty=1.10, no_repeat_ngram_size=0,
                    renormalize_logits=True, eos_token_id=sorted(eos),
                    pad_token_id=tok.pad_token_id, use_cache=True)
            result = []
            for r, tokens in zip(group, generated[:, encoded['input_ids'].shape[1]:]):
                ids = tokens.tolist()
                for i, t in enumerate(ids):
                    if t in eos:
                        ids = ids[:i]; break
                text = tok.decode(ids, skip_special_tokens=(method != 'kllm'),
                                  clean_up_tokenization_spaces=False)
                unknown = []
                if method == 'kllm':
                    text, unknown = restore_prediction(text, r['anonymous']['reverse_mapping'])
                result.append(dict(generated_text=text, generated_token_ids=ids,
                    unknown_identifiers=unknown, fallback_to_raw=r.get('fallback_to_raw', False)))
            return result
    # Run a real GPU check on long and short evidence before processing the full set.
    selected = sorted(rows, key=lambda r: len(r['context']))
    smoke = decode([selected[0], selected[-1]])
    assert len(smoke) == 2 and all(len(p['generated_token_ids']) <= 128 for p in smoke)
    save(folder / 'GPU_SMOKE_PASSED.json', dict(passed=True, examples=smoke,
        topics=[selected[0]['topic'], selected[-1]['topic']], gpu=torch.cuda.get_device_name()))
    set_seed(42)
    predictions = []
    batch_size = GENERATION['batch_size']
    for off in range(0, len(rows), batch_size):
        group = rows[off:off + batch_size]
        chunk = folder / 'chunks' / f'{off:04d}.json'
        if chunk.exists():
            batch = read(chunk)
            assert [p['topic'] for p in batch] == [r['topic'] for r in group]
        else:
            output = decode(group)
            batch = [dict(topic=r['topic'], source_id=r['source_id'],
                output=r['completion'] + p['generated_text'],
                context_sha256=r['context_sha256'], **p) for r, p in zip(group, output)]
            save(chunk, batch)
        predictions.extend(batch)
        print('GENERATE', model_spec['name'], len(predictions), len(rows), flush=True)
    assert [p['topic'] for p in predictions] == [r['topic'] for r in rows]
    dest = folder / 'generations.jsonl'
    dest.write_text(''.join(json.dumps(p, ensure_ascii=False)+'\n' for p in predictions))
    save(folder / 'GENERATION_COMPLETE.json', dict(passed=True, n=500, identity=identity,
        predictions_sha256=sha(dest), actual_inputs_sha256=sha(folder / ('actual_inputs.json' if method == 'colmlm' else 'actual_inputs.jsonl')), protocol=CONFIG['generation']))
