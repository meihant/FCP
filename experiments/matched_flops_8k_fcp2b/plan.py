#!/usr/bin/env python3
import argparse,json
from pathlib import Path

def j(p): return json.loads(Path(p).read_text())
def main():
 p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args()
 f=j('/cluster/work/projects/nn9851k/mht/ckpt/doc8k_prefetch_20261204/fcp/fcp/checkpoint-2B/READY.json')
 arms={
 'vanilla':'/cluster/work/projects/nn9851k/mht/ckpt/doc8k_prefetch_20261204/vanilla/vanilla/checkpoint-2B/READY.json',
 'kllm':'/cluster/work/projects/nn9851k/mht/ckpt/doc8k_prefetch_20261204/kllm/kllm/checkpoint-2B/READY.json',
 'colmlm':'/cluster/work/projects/nn9851k/mht/ckpt/colmlm_markup_fix_20261205/360m/architecture-238015017b3a23f7/colmlm/checkpoint-2B/READY.json'}
 target=f['training_tokens']; rows=[]
 for m,x in arms.items():
  d=j(x); rows.append({'method':m,'nearest_checkpoint':str(Path(x).parent),'nearest_step':d['step'],'nearest_training_tokens':d['training_tokens'],'target_training_tokens':target,'additional_training_tokens':target-d['training_tokens'],'target_step_approx':4555})
 out={'window':8192,'anchor':{'method':'fcp','checkpoint':'/cluster/work/projects/nn9851k/mht/ckpt/doc8k_prefetch_20261204/fcp/fcp/checkpoint-2B','step':f['step'],'source_tokens':f['source_tokens'],'training_tokens':target},'arms':rows,'evaluation_budget_tokens':32}
 Path(a.out).write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
