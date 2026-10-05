"""FCP prefix serialization shared with the original reasoning evaluator."""

import hashlib
import random

def facts_prefix(tokenizer, facts=""):
    """Facts prefix. Inputs: tokenizer, facts."""
    content = (
        "Reconstruct the original passage from the following factual triples.\n\n"
        "Requirements:\n1. Preserve all factual content expressed by the triples.\n"
        "2. Produce a fluent and coherent natural-language passage.\n"
        "3. Do not add facts that are not supported by the triples.\n"
        "4. Do not output the triples themselves.\n\nFactual triples:\n" + str(facts)
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True,
    )

def facts_prefix_parts(tokenizer):
    """Return rendered text before/after facts so facts can be truncated safely."""
    sentinel = "__FACTS_INSERTION_SENTINEL__"
    rendered = facts_prefix(tokenizer, sentinel)
    before, after = rendered.split(sentinel, 1)
    return before, after

def deterministic_random_ids(tokenizer, source, count, seed=42):
    """Deterministic random ids. Inputs: tokenizer, source, count, seed."""
    blocked = set(tokenizer.all_special_ids)
    candidates = [i for i in range(len(tokenizer)) if i not in blocked]
    digest = hashlib.sha256(f"{seed}\0{source}".encode()).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return [candidates[rng.randrange(len(candidates))] for _ in range(count)]
