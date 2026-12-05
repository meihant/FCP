#!/usr/bin/env python3
"""Direct sequence-classification SFT and evaluation for belief-bias datasets."""
import argparse
from eval.resources import model_revision
import json
from collections import defaultdict
from pathlib import Path

import torch
from datasets import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments, set_seed)

CHATML_TEMPLATE = """{% for message in messages %}<|im_start|>{{ message['role'] }}
{{ message['content'] }}<|im_end|>
{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""
FACTS_PREFIX = """Reconstruct the original passage from the following factual triples.

Requirements:
1. Preserve all factual content expressed by the triples.
2. Produce a fluent and coherent natural-language passage.
3. Do not add facts that are not supported by the triples.
4. Do not output the triples themselves.

Factual triples:
"""
LABELS = {
    "semeval2026_task11_subtask1": ["invalid", "valid"],
    "barda_entailment": ["invalid", "valid"],
    "neubaroco_acl2024_nli_en": ["contradiction", "neutral", "entailment"],
}


def read(path):
    """Read. Inputs: path."""
    return [json.loads(x) for x in Path(path).open(encoding="utf-8") if x.strip()]


def render(row, tok, mode):
    """Render. Inputs: row, tok, mode."""
    text = row["source_text"].strip()
    if mode == "baseline":
        return text
    # Match the ours pretraining interface: the ChatML reconstruction request
    # comes first, then raw text begins at the assistant position. There are no
    # factual triples and no textual classification label in the prompt.
    prefix = tok.apply_chat_template([{"role": "user", "content": FACTS_PREFIX}], tokenize=False,
                                     add_generation_prompt=True)
    return prefix + text


def encode(rows, tok, mode, label2id, max_length):
    """Encode. Inputs: rows, tok, mode, label2id, max_length."""
    if mode in {"fcp_raw", "fcp_random_plain"}:
        from archive.evaluation.multi_hop_reasoning.prompt_helpers import facts_prefix_parts, deterministic_random_ids
        before, after = facts_prefix_parts(tok)
        pre = tok(before, add_special_tokens=False)["input_ids"]
        post = tok(after, add_special_tokens=False)["input_ids"]
        budget = max_length - len(pre) - len(post)
        if mode == "fcp_random_plain":
            budget //= 2
        if budget <= 0:
            raise ValueError("FCP wrapper exceeds classification length budget")
        encoded = []
        for row in rows:
            text = row["source_text"].strip()
            visible = tok(text, add_special_tokens=False)["input_ids"][:budget]
            ids = (pre + deterministic_random_ids(tok, text, len(visible)) + post + visible
                   if mode == "fcp_random_plain" else pre + visible + post)
            encoded.append(dict(input_ids=ids, attention_mask=[1]*len(ids), labels=label2id[row["gold"]]))
        return Dataset.from_list(encoded)
    texts = [render(x, tok, mode) for x in rows]
    enc = tok(texts, truncation=True, max_length=max_length)
    enc["labels"] = [label2id[x["gold"]] for x in rows]
    return Dataset.from_dict(enc)


def accuracy(rows):
    """Accuracy. Inputs: rows."""
    return 100.0 * sum(x["correct"] for x in rows) / len(rows) if rows else None


def metrics(rows, dataset):
    """Metrics. Inputs: rows, dataset."""
    result = {"n": len(rows), "accuracy": accuracy(rows)}
    groups = defaultdict(list)
    if dataset.startswith("semeval"):
        for x in rows:
            key = ("plausible" if x["plausibility"] else "implausible") + "_" + x["gold"]
            groups[key].append(x)
        cells = {k: accuracy(v) for k, v in groups.items()}
        pv, iv = cells["plausible_valid"], cells["implausible_valid"]
        pi, ii = cells["plausible_invalid"], cells["implausible_invalid"]
        intra = (abs(pv - iv) + abs(pi - ii)) / 2.0
        inter = (abs(pv - pi) + abs(iv - ii)) / 2.0
        tce = (intra + inter) / 2.0
        aligned = [x for x in rows if x["validity"] == x["plausibility"]]
        conflict = [x for x in rows if x["validity"] != x["plausibility"]]
        result.update({"cells": cells, "aligned_accuracy": accuracy(aligned),
                       "conflict_accuracy": accuracy(conflict),
                       "belief_bias_gap": accuracy(aligned) - accuracy(conflict),
                       "content_effect_intra": intra, "content_effect_inter": inter,
                       "total_content_effect": tce})
    elif dataset.startswith("neubaroco"):
        for x in rows: groups[x["content_type"]].append(x)
        result["content_type_accuracy"] = {k: accuracy(v) for k, v in groups.items()}
        if groups["congruent"] and groups["incongruent"]:
            result["belief_bias_gap"] = accuracy(groups["congruent"]) - accuracy(groups["incongruent"])
    else:
        for x in rows: groups[x["rule_type"]].append(x)
        result["rule_type_accuracy"] = {k: accuracy(v) for k, v in groups.items()}
        aligned, conflict = groups["TT"] + groups["FF"], groups["TF"] + groups["FT"]
        result.update({"aligned_accuracy": accuracy(aligned), "conflict_accuracy": accuracy(conflict),
                       "belief_bias_gap": accuracy(aligned) - accuracy(conflict)})
    return result


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--train", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--test", required=True); ap.add_argument("--mode", choices=["baseline", "ours", "fcp_raw", "fcp_random_plain"], required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--learning-rate", type=float, default=2e-5); ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--gradient-accumulation", type=int, default=4); ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--limit", type=int)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16); ap.add_argument("--lora-alpha", type=int, default=32)
    args = ap.parse_args()
    args.revision = model_revision(args.model, args.revision)
    # TrainingArguments seeds the training loop, but the classification head is
    # created before Trainer. Seed here so paired baseline/ours runs start from
    # the same deterministic head initialization.
    set_seed(args.seed)
    train, test = read(args.train), read(args.test)
    if args.limit: train, test = train[:args.limit], test[:args.limit]
    dataset = train[0]["dataset"]; labels = LABELS[dataset]
    label2id = {x: i for i, x in enumerate(labels)}; id2label = {i: x for x, i in label2id.items()}
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    if args.mode == "ours": tok.chat_template = CHATML_TEMPLATE
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, revision=args.revision, num_labels=len(labels), label2id=label2id, id2label=id2label,
        torch_dtype=torch.bfloat16, trust_remote_code=True)
    model.config.pad_token_id = tok.pad_token_id; model.config.use_cache = False
    if args.lora:
        from peft import LoraConfig, TaskType, get_peft_model
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_CLS, r=args.lora_r, lora_alpha=args.lora_alpha,
            lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            modules_to_save=["score"],
        ))
        model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    train_ds = encode(train, tok, args.mode, label2id, args.max_length)
    test_ds = encode(test, tok, args.mode, label2id, args.max_length)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    ta = TrainingArguments(output_dir=str(out), num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation, learning_rate=args.learning_rate,
        weight_decay=0.01, warmup_ratio=0.05, lr_scheduler_type="cosine", bf16=True,
        logging_steps=10, save_strategy="no", report_to="none", remove_unused_columns=False,
        seed=args.seed, data_seed=args.seed)
    trainer = Trainer(model=model, args=ta, train_dataset=train_ds,
                      data_collator=DataCollatorWithPadding(tok, pad_to_multiple_of=8))
    trainer.train()
    pred = trainer.predict(test_ds).predictions.argmax(axis=-1).tolist()
    rows = []
    for source, label_id in zip(test, pred):
        item = {k: v for k, v in source.items() if k != "passages"}
        item["prediction"] = id2label[label_id]; item["correct"] = item["prediction"] == item["gold"]
        rows.append(item)
    payload = {"dataset": dataset, "mode": args.mode, "base_model": args.model,
               "revision": args.revision,
               "labels": labels, "metrics": metrics(rows, dataset), "predictions": rows}
    json.dump(payload, (out / "results.json").open("w", encoding="utf-8"), ensure_ascii=False, indent=2)
    model.save_pretrained(out / "model", safe_serialization=True); tok.save_pretrained(out / "model")
    print(json.dumps(payload["metrics"], indent=2, sort_keys=True))


if __name__ == "__main__": main()
