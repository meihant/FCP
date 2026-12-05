#!/usr/bin/env python3
"""Full-parameter SFT on oracle-context short-answer QA."""

import argparse
from eval.resources import model_revision
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from archive.evaluation.factoid_qa.common import iter_jsonl
from archive.evaluation.factoid_qa.fcp_qa_prompt import FCP_INSTRUCTION, encode_context_prompt
from archive.evaluation.factoid_qa.oracle_qa import prompt_text


def empty_facts_prefix(tokenizer):
    """Empty facts prefix. Inputs: tokenizer."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": FCP_INSTRUCTION}], tokenize=False,
        add_generation_prompt=True,
    )


class CausalCollator:
    def __init__(self, tokenizer):
        """Initialize the object and retain the supplied configuration."""
        self.tokenizer = tokenizer

    def __call__(self, rows):
        """Process the supplied input using the configured model and return the result."""
        width = max(len(row["input_ids"]) for row in rows)
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for row in rows:
            padding = width - len(row["input_ids"])
            batch["input_ids"].append(row["input_ids"] + [self.tokenizer.pad_token_id] * padding)
            batch["attention_mask"].append([1] * len(row["input_ids"]) + [0] * padding)
            batch["labels"].append(row["labels"] + [-100] * padding)
        return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}


def evidence_text(row, context_source):
    """Evidence text. Inputs: row, context_source."""
    if context_source == "oracle":
        return str(row["context"])
    passages = row.get("passages", [])[:6]
    if len(passages) != 6 or passages[0].get("evidence_role") != "oracle":
        raise ValueError(f"expected Oracle + DPR top-5 passages for {row['id']}")
    return "\n\n".join(
        (str(p.get("title", "")).strip() + ". " + str(p.get("text", "")).strip()).strip()
        for p in passages
    )


def encode(row, tokenizer, max_length, prompt_style, prefix_mode, context_source):
    """Encode. Inputs: row, tokenizer, max_length, prompt_style, prefix_mode, context_source."""
    prefix_text = empty_facts_prefix(tokenizer) if prefix_mode == "fcp" else ""
    context_text = evidence_text(row, context_source)
    if prompt_style == "answer_sentence":
        suffix_text = f"\n{row['query']}\nThe answer is"
        prompt = prefix_text + context_text + suffix_text
        answer_text = " " + str(row["target"]) + "." + (tokenizer.eos_token or "")
    else:
        suffix_text = f"\nQuestion:{row['query']}\nAnswer:"
        prompt = prefix_text + prompt_text(row)
        answer_text = str(row["target"]) + (tokenizer.eos_token or "")
    answer_ids = tokenizer(answer_text,
                           add_special_tokens=False)["input_ids"]
    if len(answer_ids) >= max_length:
        raise ValueError(f"answer itself exceeds max length for {row['id']}")
    if prefix_mode == "fcp_context":
        prompt_ids, _ = encode_context_prompt(
            tokenizer, context_text, row["query"], max_length - len(answer_ids), prompt_style,
        )
        return {"input_ids": prompt_ids + answer_ids,
                "labels": [-100] * len(prompt_ids) + answer_ids}
    prompt_ids = tokenizer(prompt, add_special_tokens=(prefix_mode == "none"))["input_ids"]
    # Oracle is at the start of the prompt. Preserve the complete question and answer
    # suffix, removing only the tail of an overlong context.
    if len(prompt_ids) + len(answer_ids) > max_length:
        suffix = tokenizer(suffix_text, add_special_tokens=False)["input_ids"]
        if prefix_mode == "fcp":
            prefix = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        elif prompt_style == "answer_sentence":
            prefix = tokenizer("", add_special_tokens=True)["input_ids"]
        else:
            prefix = tokenizer("Context:", add_special_tokens=True)["input_ids"]
        context_ids = tokenizer(context_text, add_special_tokens=False)["input_ids"]
        budget = max_length - len(answer_ids) - len(prefix) - len(suffix)
        if budget <= 0:
            raise ValueError(f"question leaves no context budget for {row['id']}")
        prompt_ids = prefix + context_ids[:budget] + suffix
    ids = prompt_ids + answer_ids
    return {"input_ids": ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=16)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-style", choices=["labeled", "answer_sentence"], default="labeled")
    parser.add_argument("--prefix-mode", choices=["none", "fcp", "fcp_context"], default="none")
    parser.add_argument("--context-source", choices=["oracle", "oracle_dpr_top5"], default="oracle")
    args = parser.parse_args()
    args.revision = model_revision(args.model, args.revision)

    rows = list(iter_jsonl(args.train_data))
    if args.max_examples:
        rows = rows[:args.max_examples]
    if not rows:
        parser.error("No training examples supplied")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    encoded = [
        encode(row, tokenizer, args.max_length, args.prompt_style, args.prefix_mode, args.context_source)
        for row in rows
    ]
    lengths = [len(row["input_ids"]) for row in encoded]
    stats = {
        "model": args.model, "revision": args.revision,
        "examples": len(encoded), "max_length": max(lengths),
        "mean_length": sum(lengths) / len(lengths),
        "at_limit": sum(length == args.max_length for length in lengths),
        "prompt_style": args.prompt_style, "prefix_mode": args.prefix_mode,
        "context_source": args.context_source,
        "batch_size": args.batch_size, "gradient_accumulation": args.gradient_accumulation,
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "train_data_stats.json").write_text(json.dumps(stats, indent=2) + "\n")

    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    train_args = TrainingArguments(
        output_dir=str(output),
        num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate, weight_decay=0.01, warmup_ratio=0.03,
        lr_scheduler_type="cosine", bf16=True, logging_steps=20,
        save_strategy="no", report_to="none", remove_unused_columns=False,
        seed=args.seed, data_seed=args.seed,
    )
    trainer = Trainer(model=model, args=train_args, train_dataset=Dataset.from_list(encoded),
                      data_collator=CausalCollator(tokenizer))
    result = trainer.train()
    metrics = dict(result.metrics)
    if torch.cuda.is_available():
        metrics["peak_cuda_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        metrics["peak_cuda_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
    (output / "train_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)


if __name__ == "__main__":
    main()
