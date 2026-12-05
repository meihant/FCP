#!/usr/bin/env python3
import argparse
from eval.resources import model_revision
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from archive.evaluation.factoid_qa.common import iter_jsonl, write_jsonl
from archive.evaluation.factoid_qa.oracle_zeroshot import prompt_for, qa_scores


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant", choices=["baseline_raw", "fcp_raw", "fcp_triples"], required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-input-length", type=int, default=8192)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()
    args.revision = model_revision(args.model, args.revision)
    rows = list(iter_jsonl(args.data))
    if not rows:
        ap.error("No evaluation examples supplied")
    if args.batch_size < 1 or args.max_new_tokens < 1:
        ap.error("Batch size and generation length must be positive")
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    prompts = [prompt_for(row, tok, args.variant) for row in rows]
    lengths = [len(tok(p, add_special_tokens=args.variant == "baseline_raw")["input_ids"])
               for p in prompts]
    overflow = [i for i, n in enumerate(lengths) if n > args.max_input_length]
    oracle_missing = []
    if args.variant in {"baseline_raw", "fcp_raw"}:
        for i, (row, prompt) in enumerate(zip(rows, prompts)):
            oracle_text = row["passages"][row["oracle_position"] - 1]["text"]
            if oracle_text not in prompt:
                oracle_missing.append(i)
    else:
        for i, (row, prompt) in enumerate(zip(rows, prompts)):
            oracle_triples = row["passages"][row["oracle_position"] - 1]["triples"]
            if any(t not in prompt for t in oracle_triples):
                oracle_missing.append(i)
    audit = {
        "model": args.model, "revision": args.revision,
        "examples": len(rows), "variant": args.variant,
        "prompt_tokens_p50": float(np.percentile(lengths, 50)),
        "prompt_tokens_p90": float(np.percentile(lengths, 90)),
        "prompt_tokens_p95": float(np.percentile(lengths, 95)),
        "prompt_tokens_p99": float(np.percentile(lengths, 99)),
        "prompt_tokens_max": max(lengths),
        "overflow_count": len(overflow), "overflow_rate": len(overflow) / len(rows),
        "oracle_complete_count": len(rows) - len(oracle_missing),
        "oracle_complete_rate": (len(rows) - len(oracle_missing)) / len(rows),
    }
    Path(args.output).with_suffix(".audit.json").parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).with_suffix(".audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)
    if overflow or oracle_missing:
        raise RuntimeError(f"prompt audit failed: overflow={overflow[:10]} oracle_missing={oracle_missing[:10]}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    out = []
    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start:start + args.batch_size]
        batch_prompts = prompts[start:start + args.batch_size]
        inputs = tok(batch_prompts, return_tensors="pt", padding=True, truncation=False,
                     add_special_tokens=args.variant == "baseline_raw").to(model.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens)
        texts = tok.batch_decode(generated[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for row, pred, length in zip(batch_rows, texts, lengths[start:start + len(batch_rows)]):
            # A zero-shot checkpoint may immediately emit EOS.  That is a valid
            # (incorrect) empty prediction, not a parser failure.
            lines = pred.strip().splitlines()
            pred = lines[0].strip() if lines else ""
            em, f1 = qa_scores(pred, row["answers"])
            out.append({"id": row["id"], "dataset": row["dataset"], "prediction": pred,
                        "answers": row["answers"], "em": em, "f1": f1,
                        "oracle_position": row["oracle_position"], "prompt_tokens": length})
        print(f"evaluated {len(out)}/{len(rows)}", flush=True)
    write_jsonl(args.output, out)
    summary = {**audit, "em": sum(x["em"] for x in out) / len(out),
               "f1": sum(x["f1"] for x in out) / len(out)}
    Path(args.output).with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
