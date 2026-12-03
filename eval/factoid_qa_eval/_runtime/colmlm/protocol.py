import hashlib

def text_sha(text):return hashlib.sha256(text.encode()).hexdigest()

GOLDEN_PROMPT_POLICY='context_completion_context_index_v1'

def golden_prompts(contexts,completions):
    """Supply the same golden context to generation and the independent local index."""
    contexts=list(contexts);completions=list(completions)
    assert contexts and len(contexts)==len(completions)
    assert all(isinstance(c,str) for c in contexts)
    assert all(isinstance(q,str) and q.strip() for q in completions)
    return [c+'\n\n'+q for c,q in zip(contexts,completions)]
