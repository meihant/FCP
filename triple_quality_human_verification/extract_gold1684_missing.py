#!/usr/bin/env python3
"""Generate only missing/invalid predictions, retaining raw outputs and provenance."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import requests
from transformers import AutoTokenizer


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--model-index', type=int, required=True)
    parser.add_argument('--model-root', type=Path, required=True)
    parser.add_argument('--api-root', default='http://127.0.0.1:8008')
    args = parser.parse_args()
    manifest = json.loads((args.run_dir/'manifest.json').read_text())
    spec = manifest['models'][args.model_index]
    model_path = args.model_root/spec['model']
    output = args.run_dir/'predictions'/spec['model']
    (output/'raw_results').mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=False)
    source = Path(__file__).resolve().parents[1]/'triples_extraction_pipeline/text2fact_high_recall.py'
    prompt = {}
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in {'SYSTEM', 'USER_TMPL'}:
                    prompt[target.id] = ast.literal_eval(node.value)
    (output/'generation_config.json').write_text(json.dumps({
        'model': spec, 'revision': json.loads((args.run_dir/'model_download_status.json').read_text())[spec['model']]['revision'],
        'temperature': 0.0, 'max_tokens': 4096, 'enable_thinking': False,
        'prompt': prompt, 'prompt_source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'existing_predictions': 'Reused only when old raw original_text matches the frozen source and contains no error.'
    }, indent=2)+'\n')

    def generate(doc):
        """Generate. Inputs: doc."""
        target = output/f'{doc}_pred.tsv'
        if target.exists():
            return
        passage = (args.run_dir/'texts'/f'{doc}.txt').read_text().strip()
        messages = [{'role': 'system', 'content': prompt['SYSTEM']},
                    {'role': 'user', 'content': prompt['USER_TMPL'].format(TEXT=passage)}]
        chat = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        payload = {'model': spec['model'], 'prompt': chat, 'temperature': 0.0, 'max_tokens': 4096}
        for attempt in range(3):
            try:
                response = requests.post(args.api_root+'/v1/completions', json=payload, timeout=1200)
                response.raise_for_status()
                result = response.json()
                break
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(5*(attempt+1))
        choice = result['choices'][0]
        text = choice['text']
        triples, seen = [], set()
        # Same marker format and case-insensitive deduplication as the prior extractor.
        import sys
        sys.path.insert(0, str(source.parent))
        from triples_extraction_pipeline.find_triple_block import find_last_clean_triple_block
        span = find_last_clean_triple_block(text)
        block = text[span[0]:span[1]] if span is not None else ''
        for line in block.splitlines():
            match = re.fullmatch(r'\s*\[Start\](.*?)\[Mid-SR\](.*?)\[Mid-RO\](.*?)\[End\]\s*', line)
            if not match:
                continue
            triple = tuple(re.sub(r'\s+', ' ', v).strip() for v in match.groups())
            key = tuple(v.lower() for v in triple)
            if all(triple) and key not in seen:
                seen.add(key)
                triples.append(triple)
        record = {'doc_id': doc, 'original_text': passage, 'raw_output': text,
                  'finish_reason': choice.get('finish_reason'), 'usage': result.get('usage'),
                  'num_triples': len(triples), 'parse_status': 'ok' if triples else 'no_parseable_triples'}
        (output/'raw_results'/f'{doc}_raw.json').write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
        tmp = target.with_suffix('.tmp')
        with tmp.open('w', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(['subject', 'relation', 'object'])
            writer.writerows(triples)
        tmp.replace(target)
        print(spec['model'], doc, len(triples), choice.get('finish_reason'), flush=True)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(generate, manifest['documents']))
    assert all((output/f'{doc}_pred.tsv').exists() for doc in manifest['documents'])
    print('EXTRACTION_COMPLETE', spec['model'], flush=True)


if __name__ == '__main__':
    main()
