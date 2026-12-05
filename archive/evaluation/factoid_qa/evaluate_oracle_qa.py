#!/usr/bin/env python3
"""Greedy short-answer evaluation for oracle-context QA."""

import argparse
from eval.resources import model_revision
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from archive.evaluation.factoid_qa.common import iter_jsonl, write_jsonl
from archive.evaluation.factoid_qa.fcp_qa_prompt import encode_context_prompt
from archive.evaluation.factoid_qa.oracle_qa import clean_generation, exact_match, prompt_text, token_f1
from archive.evaluation.factoid_qa.train_oracle_qa import empty_facts_prefix


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-input-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--few-shot-data")
    parser.add_argument("--num-shots", type=int, default=0)
    parser.add_argument("--max-demo-context-tokens", type=int, default=256)
    parser.add_argument("--prefix-mode", choices=["none", "fcp", "fcp_context"], default="none")
    args = parser.parse_args()
    args.revision = model_revision(args.model, args.revision)
    if args.prefix_mode == "fcp_context" and args.num_shots:
        parser.error("fcp_context currently supports zero-shot evaluation only")

    rows = list(iter_jsonl(args.data))
    demonstrations = []
    if args.num_shots:
        demo_path = args.few_shot_data or args.data
        demonstrations = list(iter_jsonl(demo_path))[:args.num_shots]
        if demo_path == args.data:
            demo_ids = {row["id"] for row in demonstrations}
            rows = [row for row in rows if row["id"] not in demo_ids]
    if args.max_examples:
        rows = rows[:args.max_examples]
    if not rows:
        parser.error("No evaluation examples remain")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Batch size and generation length must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left", use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    results = []
    truncated = 0
    oracle_answer_retained = 0
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        demo_parts = []
        for demo in demonstrations:
            demo_context_ids = tokenizer(str(demo["context"]), add_special_tokens=False)["input_ids"]
            compact_context = tokenizer.decode(
                demo_context_ids[:args.max_demo_context_tokens], skip_special_tokens=True)
            compact_demo = dict(demo, context=compact_context)
            demo_parts.append(prompt_text(compact_demo) + str(demo["target"]) + "\n\n")
        demo_text = "".join(demo_parts)
        encoded_prompts = []
        was_truncated = []
        for row in batch:
            if args.prefix_mode == "fcp_context":
                ids, clipped = encode_context_prompt(
                    tokenizer, row["context"], row["query"], args.max_input_length,
                )
                encoded_prompts.append(ids)
                was_truncated.append(clipped)
                continue
            fcp = empty_facts_prefix(tokenizer) if args.prefix_mode == "fcp" else ""
            prefix = tokenizer(fcp + demo_text + "Context:",
                               add_special_tokens=(args.prefix_mode == "none"))["input_ids"]
            context = tokenizer(str(row["context"]), add_special_tokens=False)["input_ids"]
            suffix = tokenizer(f"\nQuestion:{row['query']}\nAnswer:",
                               add_special_tokens=False)["input_ids"]
            budget = args.max_input_length - len(prefix) - len(suffix)
            if budget <= 0:
                raise ValueError("few-shot demonstrations and question exceed input budget")
            was_truncated.append(len(context) > budget)
            encoded_prompts.append(prefix + context[:budget] + suffix)
        truncated += sum(was_truncated)
        width = max(len(ids) for ids in encoded_prompts)
        input_ids = []
        attention_mask = []
        for ids in encoded_prompts:
            pad = width - len(ids)
            input_ids.append([tokenizer.pad_token_id] * pad + ids)
            attention_mask.append([0] * pad + [1] * len(ids))
        inputs = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long, device=model.device),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=model.device),
        }
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False,
                                       max_new_tokens=args.max_new_tokens,
                                       pad_token_id=tokenizer.pad_token_id,
                                       eos_token_id=tokenizer.eos_token_id)
        predictions = tokenizer.batch_decode(
            generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for row, prediction, input_ids in zip(batch, predictions, inputs["input_ids"]):
            pred = clean_generation(prediction)
            visible = tokenizer.decode(input_ids, skip_special_tokens=True)
            retained = any(str(answer).casefold() in visible.casefold() for answer in row["answers"])
            oracle_answer_retained += int(retained)
            results.append({
                "id": row["id"], "dataset": row["dataset"], "prediction": pred,
                "answers": row["answers"], "exact_match": exact_match(pred, row["answers"]),
                "f1": token_f1(pred, row["answers"]), "answer_visible_after_truncation": retained,
            })
        print(f"generated {min(start + len(batch), len(rows))}/{len(rows)}", flush=True)
    write_jsonl(args.output, results)
    metrics = {
        "model": args.model, "revision": args.revision,
        "examples": len(results),
        "num_shots": len(demonstrations),
        "demonstration_ids": [row["id"] for row in demonstrations],
        "exact_match": 100 * sum(row["exact_match"] for row in results) / len(results),
        "f1": 100 * sum(row["f1"] for row in results) / len(results),
        "truncated_rate": truncated / len(results),
        "answer_visible_after_truncation_rate": oracle_answer_retained / len(results),
    }
    Path(args.output).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
