#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Export gold labels for LingProbe tasks.

This mirrors knowprobe/generate_goldens.py, but goldens are mostly the
original task labels for classification/regression tasks and the good/bad
sentence pairs for BLiMP.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_from_disk

from archive.evaluation.linguistic_competence.lingprobe.util import (
    DEFAULT_TASKS,
    TASKS,
    TaskSpec,
    has_saved_dataset,
    parse_tasks,
    save_json,
    task_disk_path,
    write_jsonl,
)


def select_split(ds, task: TaskSpec):
    """Select split. Inputs: ds, task."""
    if task.name == "blimp":
        raise ValueError("BLiMP is handled separately.")
    split = task.eval_split
    if split is None:
        raise ValueError(f"Task {task.name} has no eval split")
    if split not in ds:
        raise KeyError(f"Split {split!r} not found for {task.name}. Available: {list(ds.keys())}")
    return split, ds[split]


def export_task_goldens(data_dir: Path, output_dir: Path, task_name: str, max_samples: int = 0) -> Dict[str, Any]:
    """Export task goldens. Inputs: data_dir, output_dir, task_name, max_samples."""
    task = TASKS[task_name]
    out_dir = output_dir / task_name

    if task.name == "blimp":
        root = task_disk_path(data_dir, "blimp")
        manifest_path = root / "blimp_manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing BLiMP manifest: {manifest_path}")
        import json
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows: List[Dict[str, Any]] = []
        per_config: Dict[str, int] = {}
        for cfg in manifest["configs"]:
            ds = load_from_disk(str(root / cfg))
            split_ds = ds[task.eval_split]
            if max_samples and max_samples > 0:
                split_ds = split_ds.select(range(min(max_samples, len(split_ds))))
            per_config[cfg] = len(split_ds)
            for i, ex in enumerate(split_ds):
                rows.append({
                    "idx": i,
                    "subset": cfg,
                    "sentence_good": ex[task.good_field],
                    "sentence_bad": ex[task.bad_field],
                    "gold": 1,
                })
        write_jsonl(out_dir / "goldens_eval.jsonl", rows)
        summary = {"task": task_name, "n": len(rows), "per_config": per_config, "path": str(out_dir / "goldens_eval.jsonl")}
        save_json(out_dir / "goldens_summary.json", summary)
        return summary

    path = task_disk_path(data_dir, task_name)
    if not has_saved_dataset(path):
        raise FileNotFoundError(f"Missing cached dataset for {task_name}: {path}")
    ds = load_from_disk(str(path))
    split_name, split_ds = select_split(ds, task)
    if max_samples and max_samples > 0:
        split_ds = split_ds.select(range(min(max_samples, len(split_ds))))

    rows: List[Dict[str, Any]] = []
    for i, ex in enumerate(split_ds):
        item: Dict[str, Any] = {"idx": int(ex.get("idx", i)), "split": split_name}
        if task.label_field and task.label_field in ex:
            item["gold"] = ex[task.label_field]
        for f in task.text_fields:
            if f in ex:
                item[f] = ex[f]
        rows.append(item)

    write_jsonl(out_dir / f"goldens_{split_name}.jsonl", rows)
    summary = {"task": task_name, "split": split_name, "n": len(rows), "path": str(out_dir / f"goldens_{split_name}.jsonl")}
    save_json(out_dir / "goldens_summary.json", summary)
    return summary


def run(args: argparse.Namespace) -> None:
    """Run. Inputs: args."""
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    task_names = parse_tasks(args.tasks)
    summaries = []
    for task_name in task_names:
        summaries.append(export_task_goldens(data_dir, output_dir, task_name, args.max_samples))
        print(summaries[-1])
    save_json(output_dir / "goldens_summary.json", summaries)
    print(f"[DONE] goldens: {output_dir}")


def parse_args() -> argparse.Namespace:
    """Parse and validate the command-line options for this workflow."""
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--data_dir", default="./lingprobe_data")
    p.add_argument("--output_dir", default="./runs/goldens")
    p.add_argument("--max_samples", type=int, default=0)
    return p.parse_args()


def main() -> None:
    """Parse command-line arguments and execute this module's documented workflow."""
    run(parse_args())


if __name__ == "__main__":
    main()
