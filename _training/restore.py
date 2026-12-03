"""Restore pinned public artifacts; downloads are restartable and hash checked."""
import argparse
import concurrent.futures
import re
import time
import urllib.request
from config import *

def fetch(url, path, digest=None):
    path = Path(path)
    receipt = path.with_name(path.name + '.download.json')
    if path.exists() and receipt.exists():
        r = read(receipt)
        if r['url'] == url and r['bytes'] == path.stat().st_size and (not digest or r['sha256'] == digest):
            return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.download')
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=180) as source, temp.open('wb') as out:
                while True:
                    block = source.read(8 * 1024**2)
                    if not block:
                        break
                    out.write(block)
            actual = sha(temp)
            if digest and actual != digest:
                raise ValueError(('download checksum', path, actual, digest))
            temp.replace(path)
            save(receipt, dict(url=url, bytes=path.stat().st_size, sha256=actual))
            print('RESTORED', path, path.stat().st_size, flush=True)
            return path
        except Exception:
            if attempt == 5:
                raise
            time.sleep(min(2 ** attempt, 30))

def archive(name, digest=None):
    return fetch(f'https://huggingface.co/{ARCHIVE}/resolve/{REVISION}/{name}', ROOT / 'archive' / name, digest)

def bootstrap():
    for name in ['FCP-20B/readable/manifest.json', 'FCP-20B/source2b/source_READY.json',
                 'Co-LMLM-20B/manifest.json', 'KLLM-20B/manifest.json']:
        archive('datasets/' + name)
    native = ROOT / 'native'
    api = fetch('https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-360M', ROOT / 'native_api.json')
    info = read(api)
    for entry in info['siblings']:
        name = entry['rfilename']
        if name in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                    'added_tokens.json', 'vocab.json', 'merges.txt']:
            fetch(f'https://huggingface.co/HuggingFaceTB/SmolLM2-360M/resolve/{info["sha"]}/{name}', native / name)
    from transformers import AutoTokenizer
    from special_tokens import KLLM_SPECIAL_TOKENS
    tok = AutoTokenizer.from_pretrained(native, local_files_only=True)
    tok.add_special_tokens({'additional_special_tokens': ['<end>', '<FACT>', '</FACT>', '<FACT-q>',
                             '<|im_start|>', '<|im_end|>'] + list(KLLM_SPECIAL_TOKENS)})
    tok.eos_token = '<end>'
    tok.pad_token = '<|endoftext|>'
    tok.save_pretrained(ROOT / 'tokenizer')
    cfg = read(native / 'config.json')
    cfg.update(max_position_embeddings=WINDOW, eos_token_id=tok.eos_token_id,
               pad_token_id=tok.pad_token_id, use_cache=False)
    save(ROOT / 'architecture/config.json', cfg)
    save(ROOT / 'protocol.json', dict(C, archive=ARCHIVE, revision=REVISION,
         native_revision=info['sha'], tokenizer_sha256=sha(ROOT / 'tokenizer/tokenizer.json')))
    print('BOOTSTRAP_READY', flush=True)

def shard(index, methods=METHODS):
    fcp = read(ROOT / 'archive/datasets/FCP-20B/readable/manifest.json')
    item = next(x for x in fcp['files'] if x['path'] == f'data/train-{index:05d}.jsonl.gz')
    tasks = [('datasets/FCP-20B/readable/' + item['path'], item['sha256'])]
    for method, parts, total in [('Co-LMLM', 8, 784), ('KLLM', 4, 392)]:
        if {'Co-LMLM':'colmlm','KLLM':'kllm'}[method] not in methods:continue
        manifest = read(ROOT / f'archive/datasets/{method}-20B/manifest.json')
        wanted = {f'data/train-{index * parts + i:05d}-of-{total:05d}.jsonl.gz' for i in range(parts)}
        items = [x for x in manifest['files'] if x['path'] in wanted]
        assert len(items) == parts
        tasks += [(f'datasets/{method}-20B/' + x['path'], x['sha256']) for x in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda x: archive(*x), tasks))

def raw(max_index=None):
    """Recover only the raw parquet prefix covering the original 200k-row shards."""
    import pyarrow.parquet as pq
    api = read(fetch(f'https://huggingface.co/api/datasets/HuggingFaceFW/fineweb-edu/revision/{RAW_REVISION}', ROOT / 'raw_api.json'))
    names = [x['rfilename'] for x in api['siblings'] if x['rfilename'].startswith('data/') and x['rfilename'].endswith('.parquet')]
    names.sort(key=lambda s: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', s)])
    budget = read(ROOT / 'archive/datasets/FCP-20B/source2b/source_READY.json')
    last = max(s['shard'] for s in budget['shards'] if s['start_row'] < budget['rows']) if max_index is None else max_index
    entries, offset = [], 0
    for name in names:
        path = fetch(f'https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{RAW_REVISION}/{name}', ROOT / 'raw' / name)
        n = pq.ParquetFile(path).metadata.num_rows
        entries.append(dict(path=str(path), start=offset, end=offset+n, sha256=read(path.with_name(path.name+'.download.json'))['sha256']))
        offset += n
        save(ROOT / 'raw_progress.json', dict(rows=offset, files=entries))
        if offset >= (last + 1) * 200000:
            break
    assert offset >= (last + 1) * 200000
    save(ROOT / 'raw_READY.json', dict(passed=True, rows=offset, files=entries, revision=RAW_REVISION))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['bootstrap', 'raw', 'shard'])
    p.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', '0')))
    a = p.parse_args()
    if a.stage == 'bootstrap': bootstrap()
    elif a.stage == 'raw': raw()
    else: shard(a.shard)
