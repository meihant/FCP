import json
import re
import string
from pathlib import Path

ABSTAIN = "I don't know the answer"
CHATML_TEMPLATE = """{% for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


def ensure_chatml_template(tokenizer):
    """Ensure chatml template. Inputs: tokenizer."""
    tokenizer.chat_template = CHATML_TEMPLATE
    return tokenizer
DATASET_CONFIG = {
    "nq": "nq",
    "triviaqa": "triviaqa_support_only",
    "fever": "fever",
}


def write_jsonl(path, rows):
    """Write jsonl. Inputs: path, rows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def iter_jsonl(path):
    """Iter jsonl. Inputs: path."""
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def normalize_answer(text):
    """Lowercase text and normalize articles, punctuation, and whitespace for QA scoring."""
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


_DPR_TOKENIZER = None


def passage_has_answer(passage_text, answer):
    """Use Pyserini's official DPR/DrQA exact token-sequence matcher."""
    global _DPR_TOKENIZER
    from pyserini.eval.evaluate_dpr_retrieval import SimpleTokenizer, has_answers
    if _DPR_TOKENIZER is None:
        _DPR_TOKENIZER = SimpleTokenizer()
    return has_answers(str(passage_text), [str(answer)], _DPR_TOKENIZER, regex=False)


def exact_match(prediction, answers):
    """Return whether the normalized prediction matches any accepted reference answer."""
    p = normalize_answer(prediction)
    return any(p == normalize_answer(a) for a in answers)


def token_f1(prediction, answers):
    """Return the maximum normalized token-overlap F1 across reference answers."""
    from collections import Counter
    p = normalize_answer(prediction).split()
    best = 0.0
    for answer in answers:
        g = normalize_answer(answer).split()
        if not p or not g:
            score = float(p == g)
        else:
            common = sum((Counter(p) & Counter(g)).values())
            if common == 0:
                score = 0.0
            else:
                precision, recall = common / len(p), common / len(g)
                score = 2 * precision * recall / (precision + recall)
        best = max(best, score)
    return best


def make_prompt(row):
    """Make prompt. Inputs: row."""
    evidence = row.get("evidence_text")
    if evidence is None:
        evidence = "\n\n".join(
            f"[{i + 1}] {p['title']}\n{p.get('text', '')}"
            for i, p in enumerate(row["passages"])
        )
    if row["dataset"] == "fever":
        if row.get("label_space") == "binary":
            task = (
                "Classify the claim using only the evidence. "
                "Answer exactly SUPPORTS or REFUTES."
            )
        else:
            task = (
                "Classify the claim using only the evidence. Answer exactly SUPPORTS, "
                "REFUTES, or NOT ENOUGH INFO. Use NOT ENOUGH INFO when the evidence "
                "is insufficient to support or refute the claim."
            )
        query = f"Claim: {row['query']}"
    elif row["dataset"] == "halubench":
        task = (
            "Decide whether the candidate answer is fully supported by the evidence. "
            "Answer exactly PASS if it is supported, otherwise answer exactly FAIL."
        )
        query = f"Question: {row['query']}\nCandidate answer: {row['candidate_answer']}"
    else:
        task = (
            "Answer the question using only the evidence. Give only the short answer. "
            f"If the evidence is insufficient, answer exactly: {ABSTAIN}."
        )
        query = f"Question: {row['query']}"
    return f"{task}\n\nEvidence:\n{evidence}\n\n{query}\nAnswer:"


def make_task_query(row):
    """Make task query. Inputs: row."""
    if row["dataset"] == "fever":
        task = "Classify the claim using only the factual triples. Answer exactly SUPPORTS or REFUTES."
        query = f"Claim: {row['query']}"
    elif row["dataset"] == "halubench":
        task = ("Decide whether the candidate answer is fully supported by the factual triples. "
                "Answer exactly PASS if it is supported, otherwise answer exactly FAIL.")
        query = f"Question: {row['query']}\nCandidate answer: {row['candidate_answer']}"
    else:
        task = ("Answer the question using only the factual triples. Give only the short answer. "
                f"If the evidence is insufficient, answer exactly: {ABSTAIN}.")
        query = f"Question: {row['query']}"
    return f"{task}\n\n{query}\nAnswer:"


def facts_user_content(facts):
    """Serialize triples into the factual reconstruction instruction used in training."""
    return ("Reconstruct the original passage from the following factual triples.\n\n"
            "Requirements:\n"
            "1. Preserve all factual content expressed by the triples.\n"
            "2. Produce a fluent and coherent natural-language passage.\n"
            "3. Do not add facts that are not supported by the triples.\n"
            "4. Do not output the triples themselves.\n\n"
            "Factual triples:\n" + str(facts))


def make_facts_template_prompt(row, tokenizer):
    """Make facts template prompt. Inputs: row, tokenizer."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": facts_user_content(row.get("evidence_text", ""))}],
        tokenize=False, add_generation_prompt=True)
    return chat + make_task_query(row)


def visible_passage_text(passage):
    """Return the complete stored evidence; prompts do not truncate implicitly."""
    return str(passage.get("text", ""))


def fit_passages_to_prompt(row, tokenizer, max_length=2048, reserve_tokens=32):
    """Explicitly fit retrieval output when a caller requests a token budget."""
    passages = [dict(p) for p in row["passages"]]
    limit = max((len(str(p.get("text", ""))) for p in passages), default=0)
    while True:
        fitted = dict(row)
        fitted["passages"] = [
            dict(p, text=str(p.get("text", ""))[:limit]) for p in passages
        ]
        n_tokens = len(tokenizer(make_prompt(fitted), add_special_tokens=True)["input_ids"])
        if n_tokens <= max_length - reserve_tokens:
            return fitted["passages"], n_tokens
        if limit <= 128:
            raise ValueError(f"prompt cannot fit in {max_length} tokens: {n_tokens}")
        limit = max(128, int(limit * 0.8))


def is_abstain(text):
    """Is abstain. Inputs: text."""
    t = normalize_answer(text)
    return t in {normalize_answer(ABSTAIN), "i dont know", "unknown", "insufficient evidence"}
