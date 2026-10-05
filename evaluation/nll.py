"""Candidate-token likelihood primitives retained from the experiment implementation."""

import json
import math
from typing import Any, Dict, List, Tuple
import torch
import torch.nn.functional as F

CHATML_TEMPLATE = """{% for message in messages %}{% if message['role'] == 'system' %}<|im_start|>system
{{ message['content'] }}<|im_end|>
{% elif message['role'] == 'user' %}<|im_start|>user
{{ message['content'] }}<|im_end|>
{% elif message['role'] == 'assistant' %}<|im_start|>assistant
{{ message['content'] }}<|im_end|>
{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""

def build_user_content(facts: str = "") -> str:
    """Build the factual reconstruction instruction with the supplied triples."""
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

def apply_facts_text_template(tokenizer, query: str, facts: str = "") -> str:
    """Wrap factual evidence and the completion query in the training ChatML template."""
    messages = [
        {
            "role": "user",
            "content": build_user_content(facts),
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    return prompt + query

def candidate_continuation(prefix: str, text: str) -> str:
    """Insert a leading space only when the prefix/answer boundary needs one."""
    prefix = str(prefix or "")
    text = str(text or "")

    if not text:
        return text

    if prefix and (not prefix[-1].isspace()) and (not text[0].isspace()):
        return " " + text

    return text

def compute_conditional_token_nlls(
    model,
    tokenizer,
    prefixes: List[str],
    continuations: List[str],
) -> Tuple[List[float], List[float], List[float], List[float], List[List[float]]]:
    """
    Compute conditional NLL of continuation tokens under prefix.

    Returns:
      avg_nll_list
      sum_nll_list
      token_count_list
      ppl_list
      token_nll_lists: one list of per-token NLL for each continuation.
    """
    assert len(prefixes) == len(continuations)
    if not prefixes:
        return [], [], [], [], []

    encoded_rows = []
    prefix_lens = []

    tokenizer_max_len = getattr(tokenizer, "model_max_length", None)
    config_max_len = getattr(getattr(model, "config", None), "max_position_embeddings", None)
    max_len_candidates = [
        int(x)
        for x in [tokenizer_max_len, config_max_len]
        if isinstance(x, int) and 0 < int(x) < 1_000_000
    ]
    max_len = min(max_len_candidates) if max_len_candidates else None

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0

    for prefix, cont in zip(prefixes, continuations):
        prefix = str(prefix or "")
        cont = str(cont or "")

        prefix_ids = tokenizer(
            prefix,
            add_special_tokens=False,
        )["input_ids"]
        cont_ids = tokenizer(
            cont,
            add_special_tokens=False,
        )["input_ids"]

        if not prefix_ids or not cont_ids:
            raise ValueError("Both prefix and answer must contain tokens")
        if max_len is not None and len(cont_ids) >= max_len:
            raise ValueError("Answer leaves no context token within the model window")

        if max_len is not None and len(prefix_ids) + len(cont_ids) > max_len:
            if len(cont_ids) >= max_len:
                prefix_ids = []
                cont_ids = cont_ids[-max_len:]
            else:
                prefix_ids = prefix_ids[-(max_len - len(cont_ids)):]

        prefix_lens.append(len(prefix_ids))
        encoded_rows.append(prefix_ids + cont_ids)

    seq_len = max((len(x) for x in encoded_rows), default=1)
    input_ids = torch.full(
        (len(encoded_rows), seq_len),
        int(pad_id),
        dtype=torch.long,
        device=model.device,
    )
    attention_mask = torch.zeros(
        (len(encoded_rows), seq_len),
        dtype=torch.long,
        device=model.device,
    )

    for i, row_ids in enumerate(encoded_rows):
        if not row_ids:
            continue
        row = torch.tensor(row_ids, dtype=torch.long, device=model.device)
        input_ids[i, : len(row_ids)] = row
        attention_mask[i, : len(row_ids)] = 1

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    logits = outputs.logits

    label_mask = torch.zeros_like(input_ids, dtype=torch.float)

    spans = []

    for i, prefix_len in enumerate(prefix_lens):
        nonpad_len = int(attention_mask[i].sum().item())

        cont_start = prefix_len
        cont_end = nonpad_len

        cont_start = max(0, min(cont_start, seq_len))
        cont_end = max(cont_start, min(cont_end, seq_len))

        label_mask[i, cont_start:cont_end] = 1.0
        spans.append((cont_start, cont_end))

    # Causal LM shifting:
    # logits[:, :-1] predicts input_ids[:, 1:].
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:].contiguous()
    shift_label_mask = label_mask[:, 1:].contiguous()

    # Convert only scored answer positions to FP32. Converting every prefix
    # logit would substantially increase memory usage for long evidence inputs.
    answer_positions = shift_label_mask.bool()
    token_nll = torch.zeros_like(shift_label_mask)
    token_nll[answer_positions] = F.cross_entropy(
        shift_logits[answer_positions].float(),
        shift_labels[answer_positions],
        reduction="none",
    )

    masked_token_nll = token_nll * shift_label_mask

    token_counts = shift_label_mask.sum(dim=1).clamp(min=1)
    sum_nll = masked_token_nll.sum(dim=1)
    avg_nll = sum_nll / token_counts

    avg_nll_list = avg_nll.detach().float().cpu().tolist()
    sum_nll_list = sum_nll.detach().float().cpu().tolist()
    token_count_list = token_counts.detach().float().cpu().tolist()
    ppl_list = [math.exp(min(x, 50.0)) for x in avg_nll_list]

    token_nll_cpu = token_nll.detach().float().cpu()
    shift_mask_cpu = shift_label_mask.detach().float().cpu()

    token_nll_lists = []

    for i in range(len(prefixes)):
        vals = []
        # shift position j predicts original input position j + 1.
        for j in range(token_nll_cpu.size(1)):
            if shift_mask_cpu[i, j].item() > 0.5:
                vals.append(float(token_nll_cpu[i, j].item()))
        token_nll_lists.append(vals)

    return avg_nll_list, sum_nll_list, token_count_list, ppl_list, token_nll_lists

def compute_conditional_avg_nll_and_ppl(model, tokenizer, prefixes, continuations):
    """Return mean NLL, summed NLL, token count, and perplexity for each answer."""
    avg, summ, cnt, ppl, _ = compute_conditional_token_nlls(
        model=model,
        tokenizer=tokenizer,
        prefixes=prefixes,
        continuations=continuations,
    )
    return avg, summ, cnt, ppl

def normalize_ppl_candidates(candidates: Any) -> List[Dict[str, str]]:
    """
    Unified candidate format.

    Scoring:
      always use candidate["text"]

    Prediction:
      if option exists: prediction = option
      else: prediction = text
    """
    if not candidates:
        return []

    if isinstance(candidates, str):
        try:
            candidates = json.loads(candidates)
        except Exception:
            candidates = [{"text": candidates}]

    out = []
    seen = set()

    for c in candidates:
        if isinstance(c, dict):
            text = str(c.get("text", "")).strip()
            option = c.get("option", c.get("options", ""))
            option = str(option).strip() if option is not None else ""
        else:
            text = str(c).strip()
            option = ""

        if not text:
            continue

        prediction = option if option else text

        key = (prediction.lower(), text.lower())
        if key in seen:
            continue
        seen.add(key)

        out.append({
            "option": option,
            "text": text,
            "prediction": prediction,
        })

    return out

def score_flat_continuations(
    model,
    tokenizer,
    prefixes: List[str],
    continuations: List[str],
    score_batch_size: int = 256,
):
    """Batch answer continuations and concatenate their likelihood statistics."""
    if score_batch_size < 1:
        raise ValueError("score_batch_size must be positive")
    all_avg_nlls = []
    all_sum_nlls = []
    all_token_counts = []
    all_ppls = []

    for start in range(0, len(prefixes), score_batch_size):
        end = start + score_batch_size

        avg_nlls, sum_nlls, token_counts, ppls = compute_conditional_avg_nll_and_ppl(
            model=model,
            tokenizer=tokenizer,
            prefixes=prefixes[start:end],
            continuations=continuations[start:end],
        )

        all_avg_nlls.extend(avg_nlls)
        all_sum_nlls.extend(sum_nlls)
        all_token_counts.extend(token_counts)
        all_ppls.extend(ppls)

    return all_avg_nlls, all_sum_nlls, all_token_counts, all_ppls

def score_candidates_under_prefixes(
    model,
    tokenizer,
    prefixes: List[str],
    candidates_list: List[Any],
    score_batch_size: int = 256,
    ppl_score_mode: str = "avg_nll",
):
    """Score every candidate under its paired prefix and restore per-example groups."""
    assert len(prefixes) == len(candidates_list)

    if ppl_score_mode not in {"avg_nll", "sum_nll"}:
        raise ValueError(
            f"Unknown ppl_score_mode={ppl_score_mode}. "
            "Use avg_nll or sum_nll."
        )

    norm_candidates_list = [
        normalize_ppl_candidates(cands)
        for cands in candidates_list
    ]

    flat_prefixes = []
    flat_continuations = []
    flat_map = []

    for i, cands in enumerate(norm_candidates_list):
        prefix = prefixes[i]

        for j, cand in enumerate(cands):
            cont = candidate_continuation(prefix, cand["text"])

            flat_prefixes.append(prefix)
            flat_continuations.append(cont)
            flat_map.append((i, j))

    scores_by_example = [[] for _ in range(len(prefixes))]

    if not flat_prefixes:
        return norm_candidates_list, scores_by_example

    avg_nlls, sum_nlls, token_counts, ppls = score_flat_continuations(
        model=model,
        tokenizer=tokenizer,
        prefixes=flat_prefixes,
        continuations=flat_continuations,
        score_batch_size=score_batch_size,
    )

    for idx, (i, j) in enumerate(flat_map):
        avg_nll = float(avg_nlls[idx])
        sum_nll = float(sum_nlls[idx])
        token_count = float(token_counts[idx])
        ppl = float(ppls[idx])

        score = avg_nll if ppl_score_mode == "avg_nll" else sum_nll

        scores_by_example[i].append({
            "candidate_index": j,
            "score": score,
            "avg_nll": avg_nll,
            "sum_nll": sum_nll,
            "token_count": token_count,
            "ppl": ppl,
        })

    return norm_candidates_list, scores_by_example
