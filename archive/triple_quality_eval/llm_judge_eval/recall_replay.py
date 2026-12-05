"""Replay context recall with the December 2 JSON-string boundary repair."""
import json

def extract_json(text):
    """Extract a complete JSON value, respecting braces inside quoted strings."""
    marker=text.find('```json')
    if marker>=0:text=text[marker:]
    positions=[n for n in (text.find('{'),text.find('[')) if n>=0]
    if not positions:raise ValueError('Missing JSON boundary')
    start=min(positions)
    _,end=json.JSONDecoder().raw_decode(text[start:])
    return text[start:start+end]

class NoModel:
    async def generate(self, *args, **kwargs):
        """Reject any attempted inference during saved-output replay."""
        raise AssertionError("Saved-output replay must not call a model")

async def native_score(record,repair=True):
    """Reproduce native context recall from saved classifications without inference."""
    from unittest.mock import patch
    from ragas.prompt.pydantic_prompt import RagasOutputParser
    from ragas.metrics._context_recall import ContextRecallClassifications,ContextRecallClassification,LLMContextRecall
    from ragas.metrics.base import ensembler
    parser=RagasOutputParser(pydantic_object=ContextRecallClassifications)
    candidates=[]
    for call in record['calls']:
        groups=[]
        for group in call.get('generations',[]):
            for generation in group:
                text=generation['text']
                # A trace can include an invalid initial generation followed by
                # Ragas' saved format-repair response. Keep the final valid one.
                try:
                    obj=json.loads(extract_json(text))
                    if isinstance(obj,dict) and 'classifications' not in obj and isinstance(obj.get('text'),str):text=obj['text']
                    obj=json.loads(extract_json(text))
                except (ValueError,TypeError):continue
                if not isinstance(obj,dict) or 'classifications' not in obj:continue
                if repair:
                    with patch('ragas.prompt.pydantic_prompt.extract_json',extract_json):
                        result=await parser.parse_output_string(text,None,NoModel(),[],retries_left=0)
                else:result=await parser.parse_output_string(text,None,NoModel(),[],retries_left=0)
                groups.append([x.model_dump() for x in result.classifications])
        if groups:candidates.append(ensembler.from_discrete(groups,'attributed'))
    assert candidates,'No complete native classifications'
    classifications=candidates[-1]
    assert classifications and all(c['attributed'] in (0,1) for c in classifications)
    value=LLMContextRecall()._compute_score([ContextRecallClassification(**c) for c in classifications])
    assert abs(value-sum(c['attributed'] for c in classifications)/len(classifications))<1e-12
    return value,dict(passed=True,source_units=len(classifications),supported_units=sum(c['attributed'] for c in classifications),classifications=classifications)
