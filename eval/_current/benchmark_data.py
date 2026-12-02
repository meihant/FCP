"""Final-only uniform public benchmark records; no method representations."""
VERSION = 'deepseek_single_round_v1'
FIELDS = ('id','evidence','question','completion','answer','alias','required_alias_groups')

def completion_version(rows):
    versions = {r.get('completion_version', 'pre-DeepSeek') for r in rows}
    if len(versions) != 1:
        raise ValueError('Mixed completion versions are not an evaluation dataset')
    return versions.pop()

def normalized(task, suite, original, completion):
    assert isinstance(completion, str) and completion.strip()
    aliases = [a for a in original['answers'] if a != original['target']]
    row = dict(id=original['source_id'], evidence=original['context'],
        question=original['question'], completion=completion,
        answer=original['target'], alias=aliases,
        required_alias_groups=original.get('required_alias_groups', [[original['target']] + aliases]))
    assert tuple(row) == FIELDS
    return row

def runtime_row(row, version):
    """Adapt the seven public fields to the existing scorer without changing labels."""
    assert set(row)==set(FIELDS)
    return dict(source_id=row['id'], context=row['evidence'], question=row['question'],
        completion=row['completion'], target=row['answer'], answers=[row['answer']]+row['alias'],
        required_alias_groups=row['required_alias_groups'], completion_version=version)

def validate_rewrite(original, revised):
    if [r['source_id'] for r in original] != [r['source_id'] for r in revised]:
        raise ValueError('IDs/order changed')
    for a,b in zip(original,revised):
        if {k:v for k,v in a.items() if k!='completion'} != {k:v for k,v in b.items() if k!='completion'}:
            raise ValueError('Completion repair changed other fields: '+a['source_id'])
        if not isinstance(b['completion'],str) or not b['completion'].strip():
            raise ValueError('Empty completion: '+a['source_id'])

def extraction_input(row):
    return (row.get('question') or row['completion'], row.get('context',row.get('evidence')))
