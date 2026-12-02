"""Uniform benchmark records and completion-version provenance.

This module never changes question populations, evidence or scoring labels.
Method representations are not evidence-selection filters.
"""
import json

VERSION = 'deepseek_single_round_v1'
FIELDS = ('source_id','dataset','evidence_type','question','context','completion',
          'target','answers','alias','required_alias_groups','triples',
          'extraction_failed','fallback_to_raw','output_exhausted',
          'completion_version','metadata_json')

def completion_version(rows):
    versions = {r.get('completion_version', 'pre-DeepSeek') for r in rows}
    if len(versions) != 1:
        raise ValueError('Mixed completion versions are not an evaluation dataset')
    return versions.pop()

def normalized(task, suite, original, completion):
    assert isinstance(completion, str) and completion.strip()
    aliases = list(original['answers'])
    known = set(FIELDS)
    row = dict(source_id=original['source_id'], dataset=task, evidence_type=suite,
        question=original['question'], context=original['context'], completion=completion,
        target=original['target'], answers=aliases,
        alias=[a for a in aliases if a != original['target']],
        required_alias_groups=original.get('required_alias_groups', [[original['target']] + aliases]),
        triples=original.get('triples',''), extraction_failed=bool(original.get('extraction_failed',False)),
        fallback_to_raw=bool(original.get('fallback_to_raw',False)),
        output_exhausted=bool(original.get('output_exhausted',False)), completion_version=VERSION,
        metadata_json=json.dumps({k:v for k,v in original.items() if k not in known},ensure_ascii=False,sort_keys=True))
    assert tuple(row) == FIELDS
    return row

def validate_rewrite(original, revised):
    if [r['source_id'] for r in original] != [r['source_id'] for r in revised]:
        raise ValueError('IDs/order changed')
    for a,b in zip(original,revised):
        if {k:v for k,v in a.items() if k!='completion'} != {k:v for k,v in b.items() if k!='completion'}:
            raise ValueError('Completion repair changed other fields: '+a['source_id'])
        if not isinstance(b['completion'],str) or not b['completion'].strip():
            raise ValueError('Empty completion: '+a['source_id'])

def extraction_input(row):
    return (row.get('question') or row['completion'], row['context'])
