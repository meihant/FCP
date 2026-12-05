#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Recompute LingProbe metrics from saved prediction files.

This mirrors knowprobe/evaluate.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

from archive.evaluation.linguistic_competence.lingprobe.util import (
    DEFAULT_TASKS,
    TASKS,
    TaskSpec,
    compute_lm_ranking_metrics,
    compute_metrics,
    parse_tasks,
    read_jsonl,
    save_json,
)


def prediction_path_for_task(root: Path, task: TaskSpec) -> Path:
    """Prediction path for task. Inputs: root, task."""
    if task.name == "sts_h":
        return root / f"{task.name}_from_{task.base_checkpoint_task}" / f"preds_{task.eval_split}.jsonl"
    if task.name == "blimp":
        return root / "blimp" / "preds_eval.jsonl"
    return root / task.name / f"preds_{task.eval_split}.jsonl"


def evaluate_task(root: Path, task: TaskSpec) -> Optional[Dict[str, Any]]:
    """Evaluate task. Inputs: root, task."""
    pred_path = prediction_path_for_task(root, task)
    if not pred_path.exists():
        print(f"[WARN] missing predictions for {task.name}: {pred_path}")
        return None
    rows = read_jsonl(pred_path)
    if task.task_type == "lm_ranking":
        metrics = compute_lm_ranking_metrics(rows)
        per_config: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            per_config.setdefault(str(r.get("subset", "unknown")), []).append(r)
        per_config_metrics = {k: compute_lm_ranking_metrics(v) for k, v in per_config.items()}
        out = {
            "task": task.name,
            "prediction_file": str(pred_path),
            **metrics,
            "per_config": per_config_metrics,
        }
    else:
        preds, labels = [], []
        for r in rows:
            if "prediction" in r and "gold" in r:
                preds.append(r["prediction"])
                labels.append(r["gold"])
        metrics = compute_metrics(task, preds, labels)
        out = {"task": task.name, "prediction_file": str(pred_path), **metrics}

    out_dir = pred_path.parent
    save_json(out_dir / "eval_from_saved_preds.json", out)
    print(out)
    return out


def run(args: argparse.Namespace) -> None:
    """Run. Inputs: args."""
    root = Path(args.output_dir) / args.model_name
    if not root.exists():
        raise FileNotFoundError(f"Cannot find model output dir: {root}")
    task_names = parse_tasks(args.tasks)
    summaries: List[Dict[str, Any]] = []
    for task_name in task_names:
        out = evaluate_task(root, TASKS[task_name])
        if out is not None:
            summaries.append(out)
    save_json(root / "eval_summary.json", summaries)
    print(f"[SAVED] eval summary: {root / 'eval_summary.json'}")


def parse_args() -> argparse.Namespace:
    """Parse and validate the command-line options for this workflow."""
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--output_dir", default="./runs")
    return p.parse_args()


def main() -> None:
    """Parse command-line arguments and execute this module's documented workflow."""
    run(parse_args())


if __name__ == "__main__":
    main()
