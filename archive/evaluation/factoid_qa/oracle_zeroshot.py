"""Prompt construction and scoring for oracle-plus-DPR zero-shot QA."""

from archive.evaluation.factoid_qa.common import ensure_chatml_template, exact_match, facts_user_content, token_f1


def raw_evidence(row):
    """Raw evidence. Inputs: row."""
    return "\n\n".join(
        f"[{i + 1}] {p.get('title', '')}\n{p.get('text', '')}"
        for i, p in enumerate(row["passages"])
    )


def triple_evidence(row):
    """Triple evidence. Inputs: row."""
    return "\n".join(
        triple
        for passage in row["passages"]
        for triple in passage.get("triples", [])
    )


def baseline_prompt(row):
    """Baseline prompt. Inputs: row."""
    return (
        "Answer the question using only the evidence. Give only the short answer.\n\n"
        f"Evidence:\n{raw_evidence(row)}\n\n"
        f"Question: {row['query']}\nAnswer:"
    )


def fcp_prompt(row, tokenizer, use_triples):
    """Fcp prompt. Inputs: row, tokenizer, use_triples."""
    ensure_chatml_template(tokenizer)
    evidence = triple_evidence(row) if use_triples else raw_evidence(row)
    reconstruction = tokenizer.apply_chat_template(
        [{"role": "user", "content": facts_user_content(evidence)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    task = (
        "Answer the question using only the provided evidence. Give only the short answer.\n\n"
        f"Question: {row['query']}\nAnswer:"
    )
    return reconstruction + task


def prompt_for(row, tokenizer, variant):
    """Prompt for. Inputs: row, tokenizer, variant."""
    if variant == "baseline_raw":
        return baseline_prompt(row)
    if variant == "fcp_raw":
        return fcp_prompt(row, tokenizer, use_triples=False)
    if variant == "fcp_triples":
        return fcp_prompt(row, tokenizer, use_triples=True)
    raise ValueError(variant)


def qa_scores(prediction, answers):
    """Qa scores. Inputs: prediction, answers."""
    return exact_match(prediction, answers), token_f1(prediction, answers)
