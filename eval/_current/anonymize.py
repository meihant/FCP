"""Original GPU Flair anonymization and input-only entity restoration maps."""
import argparse,time
from pathlib import Path
from suite import *
def main(task):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--batch',type=int,default=32)
    a=p.parse_args();assert not a.out.exists()
    import torch,flair
    from prepare_kllm_anonymized_corpus import load_tagger,process_batch
    from blind_anonymization import anonymize_inputs
    assert torch.cuda.is_available();flair.device=torch.device('cuda:0');torch.set_num_threads(1)
    model=load_tagger(a.model);assert {str(p.device) for p in model.parameters()}=={'cuda:0'}
    rows=data(task,a.data);result=[];fallbacks=0;start=time.perf_counter()
    for off in range(0,len(rows),128):
        group=rows[off:off+128];values,failed=process_batch(model,[r['context']+'\n\n'+r['completion'] for r in group],a.batch,False,False);fallbacks+=failed
        for r,(_,audit) in zip(group,values):result.append(dict(source_id=r['source_id'],**anonymize_inputs(r['context'],r['completion'],audit)))
        print('NER',min(off+128,len(rows)),len(rows),flush=True)
    save(a.out,result);save(a.out.with_suffix('.READY.json'),dict(passed=True,n=len(rows),data_sha256=sha(a.data or ROOT/task/'data/evaluation.json.gz'),sha256=sha(a.out),seconds=time.perf_counter()-start,fallbacks=fallbacks,model=a.model,labels_used=False))
