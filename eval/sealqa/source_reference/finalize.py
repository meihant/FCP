"""Freeze the automatically matched custom SealQA subset without manual additions."""
import importlib.util
import json
from pathlib import Path
from run import OUT, WORK, SCORER, read, sha, dump

PROTOCOL='sealqa_question_conditioned_summary_autoanswer_v1'

def main():
    proof=read(OUT/'COMPLETE.json');assert proof['passed']
    assert sha(OUT/'PLAN.json')==proof['plan_sha256']
    plan=read(OUT/'PLAN.json')
    assert plan['input_hashes'][str(SCORER)]==sha(SCORER)
    assert plan['input_hashes'][str(Path(__file__).resolve())]==sha(__file__)
    for name in ['results','summary']:assert sha(OUT/(name+'.json'))==proof[name+'_sha256']
    refs={r['source_id']:r for r in read(OUT/'scoring_references.json')}
    rows=read(OUT/'results.json')
    assert len(rows)==len({r['source_id'] for r in rows})==254
    assert set(refs)=={r['source_id'] for r in rows}
    spec=importlib.util.spec_from_file_location('scorer',SCORER)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    selected=[];audit=[]
    for r in rows:
        ref=refs[r['source_id']]
        hit=bool(r['blind_answer_passed'] and scorer.score(r['blind_answer'],ref)['correct'])
        assert hit==r['blind_answer_hit']
        valid=r['passed'] and bool(r['context'].strip()) and 0<r['context_tokens']<=512
        keep=bool(valid and hit)
        reason='selected' if keep else 'missing_gold' if r.get('error')=='missing_gold' else 'invalid_or_overlength_summary' if not valid else 'blind_answer_not_matched'
        audit.append(dict(source_id=r['source_id'],selected=keep,automatic_answer_match=hit,
                          valid_summary_within_512=valid,reason=reason))
        if keep:
            # Completion failures must be repaired, never silently removed from the selected set.
            prefix=r['completion']
            assert isinstance(prefix,str) and prefix.strip()==prefix and prefix,(r['source_id'],'missing_completion')
            assert '?' not in prefix and '\n' not in prefix and 'answer to the question' not in prefix.casefold()
            selected.append(dict(source_id=r['source_id'],question=r['question'],completion=prefix,
                                 context=r['context'],context_tokens=r['context_tokens'],
                                 target=ref['target'],answer_original=ref['target'],answers=ref['answers'],
                                 required_alias_groups=ref['required_alias_groups'],answer_type=ref['answer_type'],
                                 source_metadata=ref['source_metadata'],dataset_revision=ref['dataset_revision'],
                                 protocol=PROTOCOL,automatic_answer_match=True,selection_blind_answer=r['blind_answer']))
    dest=OUT/'selected'
    dump(dest/'evaluation.json',selected);dump(dest/'selection_audit.json',audit)
    dump(dest/'examples.json',selected[:5])
    manifest=dict(passed=True,protocol=PROTOCOL,parent_n=254,with_gold=248,missing_gold=6,n=len(selected),
                  input_path=str(dest/'evaluation.json'),input_sha256=sha(dest/'evaluation.json'),
                  parent_results_sha256=sha(OUT/'results.json'),plan_sha256=sha(OUT/'PLAN.json'),
                  selection_audit_sha256=sha(dest/'selection_audit.json'),scorer_sha256=sha(SCORER),
                  model=plan['model'],actual_model_type=plan['actual_model_type'],
                  selection_rule='Successful nonempty summary <=512 native SmolLM2 tokens, with an independent summary-only answer automatically matching all required answer groups (any frozen alias within each group). No manual additions or alias expansion. Sufficiency self-reports are not additional gates.',
                  baseline_protocol='Shared selected summaries; natural declarative completion; zero-shot; greedy; KV cache; at most ten generated answer tokens. Recompute all method-specific context representations; FCP uses question-guided extraction. Full method input plus ten tokens must fit 4096.',
                  baseline_results_pending=True,
                  notes='LLM-filtered custom SealQA subset, not official Seal-Hard accuracy. The 27B selection success rate is not a baseline score. Old 138-item data and predictions remain historical, unchanged, and must not be mixed with this protocol.')
    dump(dest/'READY.json',manifest)
    registry=WORK/'experiments/sealqa_current_protocol.json'
    current=read(registry);assert current['protocol']==PROTOCOL
    current.update(status='data_ready_baseline_evaluations_pending',final_dataset=manifest['input_path'],
                   final_dataset_sha256=manifest['input_sha256'],n=len(selected),receipt=str(dest/'READY.json'))
    dump(registry,current)
    print(json.dumps(dict(parent_n=254,with_gold=248,selected=len(selected),path=manifest['input_path']),indent=2))

if __name__=='__main__':main()
