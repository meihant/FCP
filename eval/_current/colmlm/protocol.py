import hashlib
def text_sha(text):return hashlib.sha256(text.encode()).hexdigest()

GOLDEN_PROMPT_POLICY='completion_only_context_index_v1'

def completion_prompts(completions):
    """Evidence reaches generation only through retrieved fact injections."""
    prompts=list(completions)
    assert prompts and all(isinstance(q,str) and q.strip() for q in prompts)
    return prompts
