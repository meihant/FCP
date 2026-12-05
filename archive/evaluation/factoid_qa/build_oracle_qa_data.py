#!/usr/bin/env python3
"""Build oracle-context train/dev data for supervised factual QA."""

import argparse
import json
from pathlib import Path

from archive.evaluation.factoid_qa.build_oracle_dpr10 import source_examples
from archive.evaluation.factoid_qa.common import write_jsonl


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["nq", "triviaqa", "hotpotqa", "squad_open"], required=True)
    ap.add_argument("--split", choices=["train", "validation"], required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--kilt-index")
    args = ap.parse_args()
    rows = []
    for item in source_examples(args.dataset, args.split, args.limit, args.kilt_index):
        oracle = item["oracle"]
        rows.append({
            "id": item["id"], "dataset": item["dataset"], "split": args.split,
            "query": item["query"], "answers": item["answers"],
            "context": oracle["text"], "context_title": oracle["title"],
            "oracle_source": oracle["source"], "target": item["answers"][0],
        })
        if len(rows) % 1000 == 0:
            print(f"built {len(rows)}", flush=True)
    if not rows:
        raise RuntimeError(f"no rows for {args.dataset}:{args.split}")
    write_jsonl(args.output, rows)
    stats = {"dataset": args.dataset, "split": args.split, "examples": len(rows),
             "prompt": "Context:{oracle context}\\nQuestion:{question}\\nAnswer:"}
    Path(args.output).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
