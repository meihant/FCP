"""Historical FCP normalization and ChatML serialization, without thinking prompts."""
def normalize_facts(facts: str) -> str:
    facts = str(facts).strip()

    # Keep one triple per line if the input already has lines.
    lines = [x.strip() for x in facts.splitlines() if x.strip()]

    if len(lines) > 1:
        return "\n".join(lines)

    # If all triples are concatenated, make [End] a line boundary.
    facts = facts.replace("[End]", "[End]\n")
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    return "\n".join(lines)

def build_user_content(facts: str) -> str:
    return (
        "Reconstruct the original passage from the following factual triples.\n\n"
        "Requirements:\n"
        "1. Preserve all factual content expressed by the triples.\n"
        "2. Produce a fluent and coherent natural-language passage.\n"
        "3. Do not add facts that are not supported by the triples.\n"
        "4. Do not output the triples themselves.\n\n"
        "Factual triples:\n"
        f"{facts}"
    )

CHATML_TEMPLATE = "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"

def prompt(facts):
    return "<|im_start|>user\n"+build_user_content(facts)+"<|im_end|>\n<|im_start|>assistant\n"
