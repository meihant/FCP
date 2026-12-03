"""Shared, portable entry points for the pre-DeepSeek 20B evidence suites."""
import argparse,json,os,sys
from pathlib import Path
from suite import ROOT,read,save,sha,data,lines,rescore
from benchmark_data import completion_version

def source(task,suite,method='vanilla'):
    registry=read(ROOT/'protocol.json')
    if suite not in registry.get('enabled_suites',['golden_evidence']):raise ValueError('Evidence suite is disabled: '+suite)
    if suite=='retrieval_evidence' and task not in registry['groundedness']:
        raise ValueError('Retrieval evidence is defined only for the six Groundedness datasets')
    name=('retrieval_fcp' if method=='fcp' else 'retrieval_evaluation') if suite=='retrieval_evidence' else 'evaluation'
    return ROOT/task/'data'/(name+'.json.gz')

def verify_package():
    for name,h in read(ROOT/'MANIFEST.json')['files'].items():
        if sha(ROOT/name)!=h:raise ValueError('Package checksum mismatch: '+name)

def preprocess(task):
    p=argparse.ArgumentParser(allow_abbrev=False,description='Materialize frozen inputs, regenerate FCP triples/KLLM maps, or retrieve evidence.')
    p.add_argument('--stage',choices=['materialize','extract','anonymize','summarize'],default='materialize')
    p.add_argument('--suite',choices=['golden_evidence'],default='golden_evidence')
    p.add_argument('--method',choices=['vanilla','fcp','kllm','colmlm'],default='vanilla')
    p.add_argument('--data',type=Path);p.add_argument('--output',type=Path)
    a,rest=p.parse_known_args();verify_package()
    src=a.data or source(task,a.suite,a.method)
    if a.stage=='materialize':
        if rest:p.error('Unrecognized arguments: '+' '.join(rest))
        if not a.output:p.error('--output is required')
        if a.output.exists():raise FileExistsError(a.output)
        rows=data(task,src);save(a.output,rows)
        save(a.output.with_suffix('.READY.json'),dict(passed=True,n=len(rows),source_sha256=sha(src),sha256=sha(a.output),completion_version=completion_version(rows),suite=a.suite))
        return
    if a.output:p.error('Use the delegated --out argument for this stage')
    if a.stage=='retrieve':
        if task not in read(ROOT/'protocol.json')['groundedness']:p.error('Retrieval is Groundedness only')
        from retrieval import prepare
        sys.argv=[sys.argv[0],'--data',str(src)]+rest;return prepare(task)
    if a.stage=='summarize':
        if task not in ['triviaqa','sealqa']:p.error('Summary filtering applies only to verified TriviaQA/SealQA')
        if a.data:p.error('Summarization uses the packaged original sources, not --data')
        from summarize import main
        sys.argv=[sys.argv[0]]+rest;return main(task)
    import importlib
    sys.argv=[sys.argv[0],'--data',str(src)]+rest
    return importlib.import_module(a.stage).main(task)

def generation(task):
    p=argparse.ArgumentParser(description='BF16, greedy, KV cache, batch 32, at most 32 answer tokens; 4096 total window.')
    p.add_argument('--method',required=True,choices=['vanilla','fcp','kllm','colmlm'])
    p.add_argument('--architecture',required=True,choices=['smollm360m','smollm135m','smollm17b','gemma1b'])
    p.add_argument('--suite',choices=['golden_evidence'],default='golden_evidence')
    p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--data',type=Path);p.add_argument('--anonymous-data',type=Path)
    p.add_argument('--vendor-src',type=Path);p.add_argument('--annotator-model',type=Path)
    p.add_argument('--index-manifest',type=Path,help='Model-specific full-Wikipedia index; retrieval Co-LMLM only')
    a=p.parse_args();verify_package();registry=read(ROOT/'protocol.json')
    if task in registry['faithfulness'] and (a.architecture!='smollm360m' or a.suite!='golden_evidence'):
        p.error('The four Faithfulness datasets run only on 360M with golden evidence')
    os.environ['EVAL_ANSWER_TOKENS']='32'
    src=a.data or source(task,a.suite,a.method)
    if a.method=='fcp' and any('triples' not in row for row in data(task,src)):
        p.error('FCP requires a derived input with triples; join unchanged triples by ID before generation')
    argv=[sys.argv[0],'--checkpoint',str(a.checkpoint),'--out',str(a.out),'--data',str(src)]
    if a.method=='colmlm':
        if not a.vendor_src:p.error('--vendor-src is required for Co-LMLM')
        if a.suite=='retrieval_evidence':
            if not a.index_manifest:p.error('--index-manifest is required; a per-question index is not a substitute')
            from global_generation import run
            return run(task,a,src)
        if not a.annotator_model:p.error('--annotator-model is required for supplied-context Co-LMLM')
        argv+=['--vendor-src',str(a.vendor_src),'--annotator-model',str(a.annotator_model)]
        from online_eval import main
    else:
        argv+=['--method',a.method]
        if a.method=='kllm':
            if a.data and not a.anonymous_data:p.error('Custom inputs require matching regenerated --anonymous-data')
            anon=a.anonymous_data or ROOT/task/'data'/('retrieval_kllm.json.gz' if a.suite=='retrieval_evidence' else 'kllm.json.gz')
            argv+=['--anonymous-data',str(anon)]
        from baseline_eval import main
    sys.argv=argv;return main(task)

def evaluation(task):
    p=argparse.ArgumentParser(description='Score all predictions in source order; no model/judge requests.')
    p.add_argument('predictions',type=Path);p.add_argument('--data',type=Path)
    p.add_argument('--suite',choices=['golden_evidence'],default='golden_evidence')
    p.add_argument('--output',type=Path)
    a=p.parse_args();verify_package();src=a.data or source(task,a.suite)
    rows=data(task,src);pp=lines(a.predictions);result=rescore(task,pp,rows)
    import legacy_scoring,legacy_seal_scoring
    def text(x):return x['contextual']['answer'] if 'contextual' in x else x['generated_text']
    legacy=legacy_seal_scoring if task=='sealqa' else legacy_scoring
    strict=sum(legacy.score(text(x),r)['correct'] for x,r in zip(pp,rows))
    result.update(historical_correct=strict,historical_alias_hit_percent=100*strict/len(rows),metric='normalized alias containment; not whole-output exact match',suite=a.suite,dataset=task,completion_version=completion_version(rows),predictions_sha256=sha(a.predictions),input_sha256=sha(src))
    if a.output:save(a.output,result)
    print(json.dumps(result,indent=2));return result
