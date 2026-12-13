"""Orchestrate noisy biography inputs around the unchanged published FActScore code."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import types

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
ROOT = PLAN = None
KS = (5, 10, 15, 20)


sys.path.insert(0, str(REPOSITORY))
from experiments.noisy_evidence.protocol import (
    read_json as read, file_hash as sha, object_hash as digest,
    write_json, append_evidence,
)


def save(path, value):
    """Reject nonfinite values before using the shared atomic artifact writer."""
    json.dumps(value, allow_nan=False)
    write_json(path, value)


def verify():
    """Verify the launch code, plan and immutable baseline inputs."""
    for filename, expected in read(ROOT/'NOISY_CODE_LOCK.json').items():
        assert sha(REPOSITORY/filename) == expected, filename
    plan = read(PLAN)
    for filename, expected in plan['baseline_files'].items():
        assert sha(filename) == expected, filename
    return plan


def config_path(k, method):
    """Locate the public FActScore configuration for a noisy cell."""
    return ROOT/'configs'/f'k{k}_{method}.json'


def public(stage, k, method, model=None):
    """Run the shared FActScore implementation in an isolated process."""
    subprocess.run([sys.executable, '-B', str(REPOSITORY/'experiments/factscore/run.py'),
        '--config', str(config_path(k,method)), '--stage', stage]
        + (['--model', model] if model else []), check=True)


def prepare():
    """Pin eight runs and import audited question-only BM25 candidates for 500 topics."""
    plan = verify()
    for k in KS:
        for method in ('vanilla','fcp'):
            cfg = read(config_path(k,method))
            assert len(cfg['models']) == 1
            model = cfg['models'][0]
            assert (model['name'], model['method'], model['input_mode']) == (method, method, 'native')
            if not (Path(cfg['output'])/'RUN_LOCK.json').exists(): public('pin',k,method)
    audit=read(Path(plan['candidate_audit'])/'ALL_COUNTS.json')
    source=read(plan['baseline_raw'])
    assert len(source) == len(audit) == 500
    assert len({r['source_id'] for r in source}) == 500
    assert [x['source_id'] for x in audit]==[r['source_id'] for r in source]
    questions=[]
    for row,record in zip(source,audit):
        cached=read(record['candidate_file'])
        assert cached['question']==row['completion']==record['query']
        assert len(cached['hits'])==record['unique_candidates']>0
        assert len({h['text'] for h in cached['hits']})==len(cached['hits'])
        path=ROOT/'retrieval/biographies/candidates'/(digest(row['completion'])+'.json')
        save(path,dict(question=row['completion'],hits=cached['hits'],plan_sha256=sha(PLAN),
            reused_from=record['candidate_file'],reused_sha256=sha(record['candidate_file'])))
        questions.append(dict(source_id=row['source_id'],question=row['completion']))
    save(ROOT/'retrieval/biographies/data.json',questions)
    save(ROOT/'retrieval/INPUTS_READY.json',dict(passed=True,plan_sha256=sha(PLAN),n=500))
    print('CANDIDATES',len(questions),flush=True)


def rank():
    """Use the exact noisy-QA Qwen3 reranker implementation via a config adapter."""
    plan=verify()
    plan = dict(plan, repeat_short_lists=True)
    for path, expected in plan['reranker_hashes'].items():
        assert sha(path) == expected, path
    shim=types.ModuleType('protocol')
    for name,value in dict(CONFIG_FILE=PLAN,OUTPUT=ROOT/'retrieval',DATASETS=('biographies',),
        read_json=read,write_json=save,file_hash=sha,object_hash=digest,verify_config=lambda:plan).items():
        setattr(shim,name,value)
    sys.modules['protocol']=shim
    import rank_passages
    rank_passages.main()


def augmented(row,hits,k):
    """Append a nested ranked prefix after the unmodified top0 evidence."""
    assert k in KS and len(hits)==20
    context=append_evidence(row['context'], hits, k)
    return dict(row,context=context,context_sha256=hashlib.sha256(context.encode()).hexdigest(),
        golden_context_sha256=row['context_sha256'],noise_k=k,
        ranked_document_ids=[h['id'] for h in hits[:k]])


def inputs():
    """Materialize identical raw evidence per method; seal vanilla without extracting."""
    plan=verify()
    gate=read(ROOT/'retrieval/RERANK_READY.json')
    assert gate['passed'] and gate['plan_sha256']==sha(PLAN)
    rows=read(plan['baseline_raw'])
    for k in KS:
        result=[]
        for row in rows:
            ranked=read(ROOT/'retrieval/biographies/ranked'/(digest(row['completion'])+'.json'))
            assert ranked['question']==row['completion'] and ranked['plan_sha256']==sha(PLAN)
            candidate=read(ROOT/'retrieval/biographies/candidates'/(digest(row['completion'])+'.json'))
            assert ranked['candidate_sha256']==digest(candidate)
            result.append(augmented(row,ranked['hits'],k))
        for method in ('vanilla','fcp'):
            out=Path(read(config_path(k,method))['output'])
            if (out/'raw_evidence.json').exists():assert read(out/'raw_evidence.json')==result
            else:save(out/'raw_evidence.json',result)
            save(out/'EVIDENCE_READY.json',dict(n=500,passed=True,data_sha256=sha(out/'raw_evidence.json'),
                baseline_raw_sha256=sha(plan['baseline_raw']),plan_sha256=sha(PLAN),noise_k=k,
                policy='Unchanged top0 evidence + nested Qwen3-ranked Wikipedia prefix; no additional truncation',
                scoring_source='Unchanged full original topic article'))
            if method=='vanilla':
                save(out/'extracted_evidence.json',[dict(r,triples='',fallback_to_raw=False) for r in result])
                public('anonymize',k,method)
    save(ROOT/'NOISY_INPUTS_READY.json',dict(passed=True,n=500,ks=KS,plan_sha256=sha(PLAN)))


def validate(config):
    """Validate one existing run without modifying any of its artifacts."""
    sys.path.insert(0,str(REPOSITORY/'experiments/factscore'))
    import protocol
    protocol.configure(config)
    protocol.verify_lock()
    from report import validate_cell
    rows=protocol.verify_inputs()
    results=[]
    for model in protocol.MODELS:
        score=validate_cell(model,rows)
        actual=read(protocol.OUT/model['name']/'INPUTS_READY.json')
        results.append(dict(method=model['method'],n=score['n'],population_sha256=digest([(r['source_id'], r['topic']) for r in rows]),factscore_percent=100*score['score'] if score['score'] is not None else None,
            unpenalized_percent=100*score['init_score'] if score['init_score'] is not None else None,
            respond_percent=100*score['respond_ratio'],fallback=actual['fallback'],
            score_path=str(protocol.OUT/model['name']/'score.json'),score_sha256=sha(protocol.OUT/model['name']/'score.json')))
    print(json.dumps(results))


def report():
    """Merge validated top0 and four new paired conditions into a ten-cell summary."""
    plan=verify(); cells=[]
    runs=[(0,Path(plan['baseline_config']))]+[(k,config_path(k,m)) for k in KS for m in ('vanilla','fcp')]
    for k,config in runs:
        command=[sys.executable,'-B',str(Path(__file__).resolve()), '--run-root',str(ROOT), '--stage','validate','--config',str(config)]
        result=subprocess.run(command,check=True,capture_output=True,text=True)
        for cell in json.loads(result.stdout):cells.append(dict(k=k,**cell))
    assert len(cells)==10 and all(c['n']==500 for c in cells)
    assert len({c['population_sha256'] for c in cells}) == 1, 'Mismatched topic populations'
    assert {(c['k'], c['method']) for c in cells} == {(k, m) for k in (0, *KS) for m in ('vanilla', 'fcp')}
    save(ROOT/'SUMMARY.json',dict(passed=True,expected_cells=10,cells=cells,plan_sha256=sha(PLAN),
        baseline_reused=True,metric='FActScore with gamma=10 on original full article'))
    with (ROOT/'scores.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(cells[0]));writer.writeheader();writer.writerows(cells)
    print(json.dumps(cells,indent=2))


def seal():
    """Bind a fresh launch directory to this noisy adapter and its plan."""
    target = ROOT/'NOISY_CODE_LOCK.json'
    assert not target.exists(), 'Cannot reseal a launch'
    files = [PLAN, *[config_path(k, m) for k in KS for m in ('vanilla', 'fcp')]]
    files.extend(HERE.glob('*.py'))
    save(target, {str(p.resolve()): sha(p) for p in files})


def cell(stage, k, method):
    """Delegate one cell stage while retaining public smoke and integrity checks."""
    verify()
    assert k in KS and method in ('vanilla', 'fcp')
    public(stage, k, method, model=method if stage in ('generate', 'score-smoke', 'score') else None)


def main():
    """Dispatch noisy input stages or reuse shared FActScore cell stages."""
    global ROOT, PLAN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', required=True, type=Path)
    parser.add_argument('--stage', required=True, choices=['seal', 'prepare', 'rank', 'inputs',
        'validate', 'report', 'extract', 'anonymize', 'generate', 'score-smoke', 'score'])
    parser.add_argument('--config', type=Path)
    parser.add_argument('--k', type=int, choices=KS)
    parser.add_argument('--method', choices=('vanilla', 'fcp'))
    args = parser.parse_args()
    ROOT = args.run_root.resolve()
    PLAN = ROOT/'PLAN.json'
    if args.stage == 'validate':
        if args.config is None:
            parser.error('validate requires --config')
        validate(args.config)
    elif args.stage in ('extract', 'anonymize', 'generate', 'score-smoke', 'score'):
        if args.k is None or args.method is None:
            parser.error('cell stages require --k and --method')
        cell(args.stage, args.k, args.method)
    else:
        globals()[args.stage]()


if __name__ == '__main__':
    main()
