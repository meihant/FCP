"""Reproduce native FactualCorrectness precision from saved NLI verdicts."""
import json
import math
from archive.triple_quality_eval.llm_judge_eval.recall_replay import extract_json


def audit_precision(row, calls, expected_score=None):
    """Validate the response-to-source NLI branch, retaining same-count wording warnings."""
    candidates = []
    for call in calls:
        # 'coverage' is the old runner's FactualCorrectness name. Its forward
        # NLI branch can be reused to calculate precision without new inference.
        if call.get('metric') not in ('factual_precision', 'coverage') or not call.get('generations'):
            continue
        try:
            prompt = call['messages'][0][0]['content']
            inp = json.loads(extract_json(prompt[prompt.rindex('input:') + len('input:'):]))
            output = json.loads(extract_json(call['generations'][0][0]['text']))
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if not isinstance(inp, dict) or inp.get('context') != row['text'] or 'statements' not in inp:
            continue
        verdicts = output.get('statements', []) if isinstance(output, dict) else []
        if not isinstance(verdicts, list) or not verdicts or not all(isinstance(v, dict) and
                isinstance(v.get('statement'), str) and v.get('verdict') in (0, 1) for v in verdicts):
            continue
        candidates.append((inp['statements'], verdicts))
    if not candidates:
        raise ValueError('Missing native precision NLI trace')
    expected, verdicts = candidates[-1]
    actual = [v['statement'] for v in verdicts]
    if len(actual) != len(expected):
        raise ValueError('NLI cardinality mismatch')
    tp = sum(v['verdict'] for v in verdicts)
    fp = len(verdicts) - tp
    # Ragas 0.3.9 uses this epsilon and two-decimal rounding.
    value = round(tp / (tp + fp + 1e-8), 2)
    if expected_score is not None and (not math.isfinite(expected_score) or abs(value-expected_score) >= 1e-12):
        raise ValueError('Native precision score reproduction mismatch')
    return value, dict(passed=True, tp=tp, fp=fp, claims=len(verdicts), verdicts=verdicts,
                       wording_warning=actual != expected, expected=expected)
