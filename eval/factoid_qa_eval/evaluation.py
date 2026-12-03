"""Score predictions against their exact Hugging Face benchmark revision."""
import argparse
import json
from pathlib import Path
import sys
from _data import ROOT,TASKS,fetch_bundle,hub_arguments,read,runtime_rows,save,sha


def evaluate(predictions, rows, task):
    sys.path.insert(0,str(ROOT/'_runtime'))
    from scoring import score
    from seal_scoring import score as group_score
    if [p['source_id'] for p in predictions] != [r['source_id'] for r in rows]:
        raise ValueError('Predictions are missing, reordered or duplicated')
    count = 0
    for p,r in zip(predictions,rows):
        text = p['contextual']['answer'] if 'contextual' in p else p['generated_text']
        match = group_score(text,r) if task=='sealqa' else score(text,r)
        if 'match' in p and p['match'] != match: raise ValueError('Stored prediction score mismatch')
        count += match['correct']
    return dict(n=len(rows),correct=count,alias_hit_percent=100*count/len(rows),
                metric='number-aware normalized alias containment; all required groups; not exact match')


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions',type=Path);p.add_argument('--dataset',choices=TASKS)
    p.add_argument('--data-receipt',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--allow-smoke',action='store_true');hub_arguments(p,optional=True)
    a=p.parse_args(argv)
    receipt=read(a.data_receipt or a.predictions.parent/'data_receipt.json')
    task=a.dataset or receipt['dataset']
    if task!=receipt['dataset']:p.error('Dataset differs from generation receipt')
    for key in ('repo_id','repo_type','revision','prefix'):
        if getattr(a,key) is not None and getattr(a,key)!=receipt[key]:
            p.error(key+' differs from the pinned generation data')
    rows,actual=fetch_bundle(task,**{k:receipt[k] for k in ('repo_id','repo_type','revision','prefix')},
                            cache_dir=a.cache_dir,local_files_only=a.local_files_only)
    for key,value in actual.items():
        if receipt[key]!=value:raise ValueError('Data receipt mismatch: '+key)
    if receipt.get('smoke'):
        if not a.allow_smoke:p.error('Smoke predictions require --allow-smoke')
        selected=set(receipt['selected_ids']);rows=[r for r in rows if r['id'] in selected]
        if [r['id'] for r in rows]!=receipt['selected_ids']:raise ValueError('Invalid smoke IDs/order')
    pp=[json.loads(s) for s in a.predictions.open() if s.strip()]
    result=evaluate(pp,runtime_rows(rows,actual['completion_version']),task)
    result.update(dataset=task,data=actual,predictions_sha256=sha(a.predictions),smoke=receipt.get('smoke',False))
    if a.output:save(a.output,result)
    print(json.dumps(result,indent=2));return result


if __name__=='__main__':main()
