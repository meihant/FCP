"""Freeze the user-approved automatically matched summarization subset."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

WORK=Path(__file__).resolve().parents[2]
PROTOCOL='triviaqa_question_conditioned_summary_autoanswer_v1'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)

def main(mode):
    assert mode in ['pilot','full']
    root=WORK/'eval_results'/('triviaqa_wiki_summary_20261124' if mode=='pilot' else 'triviaqa_wiki_summary_full_20261124')
    proof=read(root/'COMPLETE.json');assert proof['passed']
    for name in ['results','summary']:assert sha(root/(name+'.json'))==proof[name+'_sha256']
    plan=read(root/'PLAN.json');assert sha(root/'PLAN.json')==proof['plan_sha256']
    rows=read(root/'results.json');refs={r['source_id']:r for r in read(root/'scoring_references.json')}
    assert len(rows)==len({r['source_id'] for r in rows})==plan['n']
    scorer_path=WORK/'experiments/triviaqa_golden_20261119/scoring.py'
    spec=importlib.util.spec_from_file_location('frozen_scorer',scorer_path);scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    selected=[];audit=[]
    for r in rows:
        ref=refs[r['source_id']]
        hit=scorer.score(r['blind_answer'],ref)['correct']
        assert hit==r['blind_answer_hit']
        valid=r['passed'] and bool(r['context'].strip()) and 0<r['context_tokens']<=512
        keep=bool(valid and hit)
        audit.append(dict(source_id=r['source_id'],selected=keep,automatic_answer_match=hit,valid_summary_within_512=valid,
                          reason='selected' if keep else 'invalid_or_overlength_summary' if not valid else 'blind_answer_not_matched'))
        if keep:
            # No stale triples, anonymous contexts or old predictions are carried over.
            selected.append(dict(source_id=r['source_id'],question=ref['question'],completion=ref['completion'],
                                 target=ref['target'],answers=ref['answers'],original_aliases=ref['original_aliases'],
                                 context=r['context'],context_tokens=r['context_tokens'],protocol=PROTOCOL,
                                 selection_blind_answer=r['blind_answer'],automatic_answer_match=True))
    if mode=='pilot':assert len(selected)==71
    dest=root/'selected';save(dest/'evaluation.json',selected);save(dest/'selection_audit.json',audit)
    manifest=dict(passed=True,protocol=PROTOCOL,scope=mode,parent_n=len(rows),n=len(selected),
                  input_path=str(dest/'evaluation.json'),input_sha256=sha(dest/'evaluation.json'),
                  parent_results_sha256=sha(root/'results.json'),selection_audit_sha256=sha(dest/'selection_audit.json'),
                  selection_rule='Keep successful nonempty summaries <=512 native SmolLM2 tokens whose independent 27B answer matches the existing reference/retained aliases by normalized containment. No manual alias additions. Sufficiency self-reports are not additional selection gates.',
                  scorer_sha256=sha(scorer_path),model=plan['model'],actual_model_type=plan['actual_model_type'],
                  baseline_protocol='Shared frozen summaries; natural completion; zero-shot; greedy; KV cache; at most 10 generated answer tokens. Recompute FCP triples, KLLM anonymization and per-question Co-LMLM indexes on the new context.',
                  baseline_results_pending=True,notes='This is an LLM-filtered custom TriviaQA subset, not the official Verified split. The 27B filtering accuracy is not baseline accuracy. Retain all selection exclusions and parent-source provenance.')
    save(dest/'READY.json',manifest)
    if mode=='full':
        registry=WORK/'experiments/triviaqa_current_protocol.json'
        current=read(registry);assert current['protocol']==PROTOCOL
        current.update(status='data_ready_baseline_evaluations_pending',final_dataset=manifest['input_path'],final_dataset_sha256=manifest['input_sha256'],n=len(selected),receipt=str(dest/'READY.json'))
        save(registry,current)
    print(json.dumps(dict(mode=mode,parent_n=len(rows),selected=len(selected),path=manifest['input_path']),indent=2))

if __name__=='__main__':main(sys.argv[1])
