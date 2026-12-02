"""The frozen golden_evidence ten-dataset protocol (standard-library utilities)."""
import gzip,hashlib,json
from pathlib import Path
import scoring
import seal_scoring
from fcp_format import prompt

ROOT=Path(__file__).resolve().parents[1]
def read(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt',encoding='utf-8') as f:return json.load(f)
def lines(path):
    with (gzip.open if str(path).endswith('.gz') else open)(path,'rt',encoding='utf-8') as f:return [json.loads(s) for s in f if s.strip()]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def spec(task):return read(ROOT/'protocol.json')['datasets'][task]
def data(task,path=None):
    path=Path(path) if path else ROOT/task/'data/evaluation.json.gz'
    if path==ROOT/task/'data/evaluation.json.gz':assert sha(path)==spec(task)['data_sha256']
    rows=read(path)
    if rows and 'id' in rows[0] and 'evidence' in rows[0]:
        from benchmark_data import runtime_row
        manifest_path=path.parent.parent/'MANIFEST.json'
        manifest=read(manifest_path)
        relative=str(path.relative_to(manifest_path.parent))
        assert manifest['files'][relative]==sha(path), 'Corrected benchmark checksum mismatch'
        assert relative.startswith(task+'/'), 'Wrong dataset supplied'
        rows=[runtime_row(r,manifest['completion_version']) for r in rows]
    assert rows and len(rows)==len({r['source_id'] for r in rows})
    assert all(r['completion'].strip() and 'The answer to the question' not in r['completion'] for r in rows)
    return rows
def score(task,text,row):return (seal_scoring if task=='sealqa' else scoring).score(text,row)
def model_input(method,row,anonymous=None,force_raw=False):
    if method=='raw_fact':return '<fact>'+row['context']+'</fact>'+row['completion']
    if method=='vanilla':return row['context']+'\n\n'+row['completion']
    if method=='kllm':return anonymous['context']+'\n\n'+anonymous['query']
    assert method=='fcp'
    if force_raw or row.get('fallback_to_raw') or not row.get('triples','').strip():
        return prompt('')+row['context']+'\n\n'+row['completion']
    return prompt(row['triples'])+row['completion']
def rescore(task,predictions,rows):
    assert [p['source_id'] for p in predictions]==[r['source_id'] for r in rows], 'Missing, reordered or duplicate predictions'
    correct=0
    for p,r in zip(predictions,rows):
        text=p['contextual']['answer'] if 'contextual' in p else p['generated_text']
        match=score(task,text,r)
        if 'match' in p:assert p['match']==match,(task,r['source_id'],'score mismatch')
        correct+=match['correct']
    return dict(n=len(rows),correct=correct,alias_hit_percent=100*correct/len(rows))
