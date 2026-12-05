"""FCP QA with evidence in the user turn's factual-triples field."""

FCP_INSTRUCTION = (
    "Reconstruct the original passage from the following factual triples.\n\n"
    "Requirements:\n"
    "1. Preserve all factual content expressed by the triples.\n"
    "2. Produce a fluent and coherent natural-language passage.\n"
    "3. Do not add facts that are not supported by the triples.\n"
    "4. Do not output the triples themselves.\n\n"
    "Factual triples:\n"
)


def context_prompt_parts(tokenizer, question, prompt_style="labeled"):
    """Context prompt parts. Inputs: tokenizer, question, prompt_style."""
    marker = "__FCP_QA_CONTEXT_SLOT_94e790d2__"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": FCP_INSTRUCTION + marker + "\n"}],
        tokenize=False, add_generation_prompt=True,
    )
    if rendered.count(marker) != 1:
        raise ValueError("chat template must preserve the context slot exactly once")
    prefix, suffix = rendered.split(marker)
    if prompt_style == "labeled":
        suffix += f"Question:{question}\nAnswer:"
    elif prompt_style == "answer_sentence":
        suffix += f"{question}\nThe answer is"
    else:
        raise ValueError(f"unsupported prompt style: {prompt_style}")
    return prefix, suffix


def encode_context_prompt(tokenizer, context, question, max_length,
                          prompt_style="labeled"):
    """Use identical train/eval encoding; truncate only the evidence tail."""
    prefix_text, suffix_text = context_prompt_parts(tokenizer, question, prompt_style)
    prefix = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    context_ids = tokenizer(str(context), add_special_tokens=False)["input_ids"]
    suffix = tokenizer(suffix_text, add_special_tokens=False)["input_ids"]
    budget = max_length - len(prefix) - len(suffix)
    if budget <= 0:
        raise ValueError("FCP instructions and question leave no context budget")
    return prefix + context_ids[:budget] + suffix, len(context_ids) > budget
