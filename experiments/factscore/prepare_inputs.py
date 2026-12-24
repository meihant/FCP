"""Bind every official topic to the same Wikipedia evidence for all models."""
import argparse
import gc
import hashlib
import sqlite3
import sys
from protocol import *




def evidence():
    """Select the common leading article substring under every evidence tokenizer."""
    from transformers import AutoTokenizer
    assert read(RESOURCES / 'DATA_READY.json')['topics'] == 500
    paths = CONFIG.get('evidence_tokenizers') or list(dict.fromkeys(m['path'] for m in MODELS))
    paths = list(paths) + ([str(ANNOTATOR)] if ANNOTATOR else [])
    tokenizers = []
    seen = set()
    for path in paths:
        identity = sha(Path(path) / 'tokenizer.json')
        if identity not in seen:
            tokenizers.append(AutoTokenizer.from_pretrained(path, local_files_only=True))
            seen.add(identity)
    topics = (RESOURCES / 'topics.txt').read_text().splitlines()
    assert len(topics) == len(set(topics)) == 500
    result = []
    with sqlite3.connect(f'file:{RESOURCES / "eval_data/enwiki-20230401.db"}?mode=ro', uri=True) as db:
        for i, topic in enumerate(topics):
            fetched = db.execute('SELECT text FROM documents WHERE title=?', (topic,)).fetchall()
            assert len(fetched) == 1, topic
            passages = [s.replace('<s>', '').replace('</s>', '').strip()
                        for s in fetched[0][0].split('####SPECIAL####SEPARATOR####')]
            full = '\n\n'.join(passages)
            # A shared, explicit evidence budget also accommodates the existing 4096-token span annotator.
            end = len(full)
            for tok in tokenizers:
                offsets = tok(full, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
                if len(offsets) > 3000:
                    end = min(end, offsets[3000][0])
            context = full[:end].rstrip()
            while any(len(tok.encode(context, add_special_tokens=True)) > 3072 for tok in tokenizers):
                context = context.rsplit(' ', 1)[0]
            assert context and all(len(tok.encode(context)) <= 3072 for tok in tokenizers)
            result.append(dict(source_id=str(i), topic=topic, context=context,
                completion=f'{topic} is', full_article_chars=len(full), evidence_chars=len(context),
                evidence_truncated=len(context) < len(full.rstrip()),
                article_sha256=hashlib.sha256(full.encode()).hexdigest(),
                context_sha256=hashlib.sha256(context.encode()).hexdigest()))
    save(OUT / 'raw_evidence.json', result)
    save(OUT / 'EVIDENCE_READY.json', dict(n=500, data_sha256=sha(OUT / 'raw_evidence.json'),
        topics_sha256=sha(RESOURCES / 'topics.txt'), database=read(RESOURCES / 'DATA_READY.json'),
        selection='all official topics, original order, no exposure filtering',
        evidence_policy='Common leading article substring; at most 3072 tokens under every model and span-annotator tokenizer',
        truncated=sum(r['evidence_truncated'] for r in result)))


def extract():
    """Extract and retain evidence triples using the frozen biography extraction policy."""
    batch_size = GENERATION['batch_size']
    if CONFIG.get('extraction_mode') == 'query_guided':
        from eval.query_guided_triple_extraction_pipeline import extract_query_guided_records
        rows = read(OUT / 'raw_evidence.json')
        # Fresh raw rows have no labels or question; the public extractor uses the completion.
        rows, attempts, chunks, seconds = extract_query_guided_records(
            rows, EXTRACTOR, EXTRACTOR / 'tokenizer.json', batch_size=batch_size)
        save(OUT / 'extractions.json', dict(attempts=attempts, chunks=chunks, seconds=seconds))
        save(OUT / 'extracted_evidence.json', rows)
        save(OUT / 'QUERY_EXTRACTION_READY.json', dict(passed=True, n=len(rows),
            raw_sha256=sha(OUT / 'raw_evidence.json'),
            extracted_sha256=sha(OUT / 'extracted_evidence.json'),
            attempts_sha256=sha(OUT / 'extractions.json'), cue='completion',
            empty_triples=sum(not r['triples'].strip() for r in rows)))
        return
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from eval.query_guided_triple_extraction_pipeline import split_evidence_into_chunks as split
    from triples_extraction_pipeline.prompts import SYSTEM, USER_TMPL
    rows = read(OUT / 'raw_evidence.json')
    tok = AutoTokenizer.from_pretrained(EXTRACTOR, local_files_only=True)
    chunker = Tokenizer.from_file(str(EXTRACTOR / 'tokenizer.json'))
    chunker.no_padding(); chunker.no_truncation()
    requests = []
    for r in rows:
        for part in split(r['context'], chunker):
            prompt = tok.apply_chat_template([dict(role='system', content=SYSTEM),
                dict(role='user', content=USER_TMPL.format(TEXT=part))],
                tokenize=False, add_generation_prompt=True, enable_thinking=False)
            assert len(tok.encode(prompt, add_special_tokens=False)) + 2048 <= 8192
            requests.append((r['source_id'], prompt))
    llm = LLM(model=str(EXTRACTOR), dtype='bfloat16', tensor_parallel_size=1,
        max_model_len=8192, max_num_seqs=batch_size, max_num_batched_tokens=16384,
        gpu_memory_utilization=.85, seed=42, enable_prefix_caching=True)
    params = SamplingParams(temperature=.7, top_p=.8, top_k=20, max_tokens=2048,
                            seed=42, repetition_penalty=1.0)
    records = []
    for off in range(0, len(requests), batch_size):
        group = requests[off:off + batch_size]
        outputs = llm.generate([p for _, p in group], params, use_tqdm=False)
        for (sid, prompt), pred in zip(group, outputs):
            out = pred.outputs[0]
            records.append(dict(source_id=sid, raw_output=out.text,
                finish_reason=out.finish_reason, triples=retained(out.text),
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest()))
        save(OUT / 'extractions.partial.json', records)
        print('EXTRACT', len(records), len(requests), flush=True)
    grouped = {r['source_id']: [] for r in rows}
    for r in records:
        grouped[r['source_id']].extend(r['triples'])
    for r in rows:
        r['triples'] = '\n'.join(retained('\n'.join(grouped[r['source_id']])))
        r['fallback_to_raw'] = not bool(r['triples'].strip())
    save(OUT / 'extractions.json', records)
    save(OUT / 'extracted_evidence.json', rows)


def anonymize():
    """Prepare KLLM inputs with shared NER, or finalize native inputs unchanged."""
    if not any(m['method'] == 'kllm' for m in MODELS):
        finalize_inputs(read(OUT / 'extracted_evidence.json'))
        return
    import torch
    import flair
    from eval.prepare_evidence import load_entity_tagger as load_tagger, anonymize_text_batch as process_batch
    from eval.share import anonymize_inputs
    flair.device = torch.device('cuda:0')
    tagger = load_tagger(str(NER))
    rows = read(OUT / 'extracted_evidence.json')
    batch_size = GENERATION['batch_size']
    for off in range(0, len(rows), batch_size):
        group = rows[off:off + batch_size]
        outputs, failures = process_batch(tagger,
            [r['context']+'\n\n'+r['completion'] for r in group], batch_size, False, False)
        for r, (_, audit) in zip(group, outputs):
            r['anonymous'] = anonymize_inputs(r['context'], r['completion'], audit)
        print('NER', off+len(group), len(rows), flush=True)
    finalize_inputs(rows)


def retained(raw):
    """Retain the first triple per whitespace-normalized key, as in the historical run."""
    import re
    # Preserve the evaluated biography parser; do not substitute the newer QA parser.
    blocks = re.findall(r'\[Start\](?:(?!\[Start\]|\[End\]).)*\[End\]', raw, re.S)
    seen, result = set(), []
    for block in blocks:
        if not re.sub(r'\[[^\]]*\]', '', block).strip():
            continue
        key = ' '.join(block.split())
        if key not in seen:
            seen.add(key)
            result.append(block)
    return result


def finalize_inputs(rows):
    """Seal prepared evidence and validate the complete official population."""
    save(OUT / 'evidence.json', rows)
    save(OUT / 'INPUTS_READY.json', dict(passed=True, n=len(rows),
         data_sha256=sha(OUT / 'evidence.json'), raw=read(OUT / 'EVIDENCE_READY.json'),
         source_code=code_identity(), labels_used=False,
         extraction_mode=CONFIG.get('extraction_mode', 'biography')))
    verify_inputs()


def import_inputs():
    """Reuse a pinned prepared population so cross-model comparisons keep identical evidence."""
    import shutil
    source = Path(CONFIG['prepared_inputs'])
    receipt = read(source / 'INPUTS_READY.json')
    assert receipt['passed'] and receipt['data_sha256'] == sha(source / 'evidence.json')
    for name in ('evidence.json', 'raw_evidence.json', 'EVIDENCE_READY.json'):
        target = OUT / name
        if target.exists():
            assert sha(target) == sha(source / name)
        else:
            shutil.copyfile(source / name, target)
    if CONFIG.get('extraction_mode') == 'query_guided':
        # Reuse only the common raw evidence; extract fresh completion-guided triples next.
        return
    finalize_inputs(read(OUT / 'evidence.json'))
