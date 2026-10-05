#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared utilities for LingProbe.

The package mirrors the knowprobe file layout:
  - obtain_eval_data.py
  - generate_goldens.py
  - generate_predictions.py
  - evaluate.py
  - util.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ============================================================
# Task definitions
# ============================================================

@dataclass(frozen=True)
class TaskSpec:
    name: str
    category: str
    task_type: str  # classification | regression | external_classification | lm_ranking
    metric_kind: str
    source: str = "hf"  # hf | github | local
    hf_dataset: Optional[str] = None
    hf_config: Optional[str] = None
    text_fields: Tuple[str, ...] = ()
    label_field: Optional[str] = "label"
    num_labels: int = 2
    train_split: Optional[str] = "train"
    eval_split: Optional[str] = "validation"
    uses_prompt: bool = False
    base_checkpoint_task: Optional[str] = None
    good_field: Optional[str] = None
    bad_field: Optional[str] = None
    note: str = ""


TASKS: Dict[str, TaskSpec] = {
    # -----------------------------
    # Paraphrase classification
    # -----------------------------
    "mrpc": TaskSpec(
        name="mrpc",
        category="paraphrase",
        task_type="classification",
        source="hf",
        hf_dataset="nyu-mll/glue",
        hf_config="mrpc",
        text_fields=("sentence1", "sentence2"),
        label_field="label",
        num_labels=2,
        train_split="train",
        eval_split="validation",
        metric_kind="accuracy_f1",
    ),
    "qqp": TaskSpec(
        name="qqp",
        category="paraphrase",
        task_type="classification",
        source="hf",
        hf_dataset="nyu-mll/glue",
        hf_config="qqp",
        text_fields=("question1", "question2"),
        label_field="label",
        num_labels=2,
        train_split="train",
        eval_split="validation",
        metric_kind="accuracy_f1",
    ),
    "paws": TaskSpec(
        name="paws",
        category="paraphrase",
        task_type="classification",
        source="hf",
        hf_dataset="paws",
        hf_config="labeled_final",
        text_fields=("sentence1", "sentence2"),
        label_field="label",
        num_labels=2,
        train_split="train",
        eval_split="test",
        metric_kind="accuracy_f1",
    ),
    "sts_h": TaskSpec(
        name="sts_h",
        category="paraphrase_hard",
        task_type="external_classification",
        source="hf",
        hf_dataset="impresso-project/sts-h-paraphrase-detection",
        hf_config=None,
        text_fields=("sentence1", "sentence2"),
        label_field="label",
        num_labels=2,
        train_split=None,
        eval_split="train",
        metric_kind="accuracy_f1_error_rate",
        base_checkpoint_task="paws",
        note="Eval-only PARAPHRASUS STS-H. By default, evaluated with the PAWS fine-tuned checkpoint.",
    ),

    # -----------------------------
    # Semantic similarity regression
    # -----------------------------
    "stsb": TaskSpec(
        name="stsb",
        category="semantic_similarity",
        task_type="regression",
        source="hf",
        hf_dataset="nyu-mll/glue",
        hf_config="stsb",
        text_fields=("sentence1", "sentence2"),
        label_field="label",
        num_labels=1,
        train_split="train",
        eval_split="validation",
        metric_kind="pearson_spearman",
    ),
    "sick_r": TaskSpec(
        name="sick_r",
        category="semantic_similarity",
        task_type="regression",
        source="hf",
        hf_dataset="RobZamp/sick",
        hf_config=None,
        text_fields=("sentence_A", "sentence_B"),
        label_field="relatedness_score",
        num_labels=1,
        train_split="train",
        eval_split="test",
        metric_kind="pearson_spearman",
    ),

    # -----------------------------
    # Syntax / grammar
    # -----------------------------
    "cola": TaskSpec(
        name="cola",
        category="syntax",
        task_type="classification",
        source="hf",
        hf_dataset="nyu-mll/glue",
        hf_config="cola",
        text_fields=("sentence",),
        label_field="label",
        num_labels=2,
        train_split="train",
        eval_split="validation",
        metric_kind="matthews_correlation",
    ),
    "blimp": TaskSpec(
        name="blimp",
        category="syntax",
        task_type="lm_ranking",
        source="hf",
        hf_dataset="nyu-mll/blimp",
        hf_config=None,
        text_fields=(),
        label_field=None,
        num_labels=0,
        train_split=None,
        eval_split="train",
        metric_kind="pairwise_accuracy",
        good_field="sentence_good",
        bad_field="sentence_bad",
        note="No fine-tuning. Pairwise LM likelihood ranking over BLiMP minimal pairs.",
    ),

    # -----------------------------
    # Word sense disambiguation
    # -----------------------------
    "wic": TaskSpec(
        name="wic",
        category="wsd",
        task_type="classification",
        source="hf",
        hf_dataset="aps/super_glue",
        hf_config="wic",
        text_fields=("word", "sentence1", "sentence2"),
        label_field="label",
        num_labels=2,
        train_split="train",
        eval_split="validation",
        metric_kind="accuracy",
        uses_prompt=True,
        note="HF/SuperGLUE test labels are hidden, so LingProbe uses validation as the fixed eval split.",
    ),
    "wic_tsv": TaskSpec(
        name="wic_tsv",
        category="wsd",
        task_type="classification",
        source="github",
        hf_dataset=None,
        hf_config=None,
        text_fields=("target", "context", "definition", "hypernyms"),
        label_field="label",
        num_labels=2,
        train_split="train",
        # The public GitHub Test split does not include gold labels.
        # Following the LingProbe rule, use Development as the fixed eval split.
        eval_split="validation",
        metric_kind="accuracy",
        uses_prompt=True,
        note="Loaded from semantic-web-company/wic-tsv GitHub repo. Public Test has no gold labels, so eval uses Development/validation.",
    ),
}

DEFAULT_TASKS: Tuple[str, ...] = (
    "mrpc", "qqp", "paws", "sts_h", "stsb", "sick_r", "cola", "blimp", "wic", "wic_tsv"
)
DEFAULT_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)
TASK_GROUPS: Dict[str, Tuple[str, ...]] = {
    "linguistic_competence": ("mrpc", "paws", "cola", "blimp"),
}
SUPERVISED_TASKS: Tuple[str, ...] = tuple(
    k for k, v in TASKS.items() if v.task_type in {"classification", "regression"}
)
EVAL_ONLY_TASKS: Tuple[str, ...] = tuple(
    k for k, v in TASKS.items() if v.task_type in {"external_classification", "lm_ranking"}
)


# ============================================================
# Basic IO
# ============================================================

def parse_tasks(tasks_arg: str) -> List[str]:
    """Parse tasks. Inputs: tasks_arg."""
    if tasks_arg.strip().lower() in {"all", "default"}:
        return list(DEFAULT_TASKS)
    requested = [x.strip().lower() for x in tasks_arg.split(",") if x.strip()]
    names: List[str] = []
    for name in requested:
        for task_name in TASK_GROUPS.get(name, (name,)):
            if task_name not in names:
                names.append(task_name)
    bad = [x for x in names if x not in TASKS]
    if bad:
        raise ValueError(
            f"Unknown tasks: {bad}. Supported tasks: {sorted(TASKS)}; "
            f"groups: {sorted(TASK_GROUPS)}"
        )
    return names


def save_json(path: Path, obj: Any) -> None:
    """Save json. Inputs: path, obj."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> Any:
    """Load json. Inputs: path."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    """Write jsonl. Inputs: path, rows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Read jsonl. Inputs: path."""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def task_disk_path(data_dir: Path, task_name: str) -> Path:
    """Task disk path. Inputs: data_dir, task_name."""
    return data_dir / task_name


def has_saved_dataset(path: Path) -> bool:
    """Has saved dataset. Inputs: path."""
    return path.exists() and (path / "dataset_dict.json").exists()


def set_all_seeds(seed: int) -> None:
    """Set all seeds. Inputs: seed."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


# ============================================================
# Text builders
# ============================================================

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


def apply_facts_text_template(tokenizer: Any, query: str, facts: str = "") -> str:
    """Use the same empty-facts ChatML prefix as the previous NLU script."""
    if getattr(tokenizer, "chat_template", None) is None:
        tokenizer.chat_template = CHATML_TEMPLATE
    messages = [{"role": "user", "content": build_user_content(facts)}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt + query


TASK_DESCRIPTIONS: Dict[str, str] = {
    "mrpc": "Determine whether the two sentences are semantically equivalent paraphrases.",
    "qqp": "Determine whether the two questions are semantically equivalent duplicates.",
    "paws": "Determine whether the two sentences are semantically equivalent paraphrases, even when they share many words.",
    "sts_h": "Determine whether the two highly similar sentences are strict paraphrases.",
    "stsb": "Predict the semantic similarity score of the two sentences on the original STS-B scale.",
    "sick_r": "Predict the semantic relatedness score of the two sentences on the original SICK-R scale.",
    "cola": "Determine whether the sentence is grammatically acceptable.",
    "wic": "Determine whether the target word has the same meaning in both contexts.",
    "wic_tsv": "Determine whether the given sense definition matches the target word in the context.",
}


def build_nlu_query(task: TaskSpec, example: Dict[str, Any]) -> str:
    """Build nlu query. Inputs: task, example."""
    desc = TASK_DESCRIPTIONS.get(task.name, f"Solve the {task.name} task.")
    lines = ["Task:", desc]

    if task.name == "wic":
        lines.extend([
            f"Target word: {example.get('word', '')}",
            f"Sentence 1: {example.get('sentence1', '')}",
            f"Sentence 2: {example.get('sentence2', '')}",
        ])
    elif task.name == "wic_tsv":
        hyper = example.get("hypernyms", "")
        if isinstance(hyper, (list, tuple)):
            hyper = "; ".join(str(x) for x in hyper)
        lines.extend([
            f"Target word: {example.get('target', '')}",
            f"Context: {example.get('context', '')}",
            f"Candidate sense definition: {example.get('definition', '')}",
            f"Candidate hypernyms: {hyper}",
        ])
    elif len(task.text_fields) == 1:
        lines.append(f"Sentence: {example.get(task.text_fields[0], '')}")
    elif len(task.text_fields) >= 2:
        lines.append(f"Sentence 1: {example.get(task.text_fields[0], '')}")
        lines.append(f"Sentence 2: {example.get(task.text_fields[1], '')}")
    else:
        for k, v in example.items():
            if k != task.label_field:
                lines.append(f"{k}: {v}")
    return "\n".join(lines)


# ============================================================
# Metrics
# ============================================================

def safe_div(num: float, den: float) -> float:
    """Safe div. Inputs: num, den."""
    return float(num) / float(den) if den else 0.0


def binary_f1(preds: np.ndarray, labels: np.ndarray, positive_label: int = 1) -> float:
    """Binary f1. Inputs: preds, labels, positive_label."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    tp = int(((preds == positive_label) & (labels == positive_label)).sum())
    fp = int(((preds == positive_label) & (labels != positive_label)).sum())
    fn = int(((preds != positive_label) & (labels == positive_label)).sum())
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    return safe_div(2.0 * precision * recall, precision + recall)


def matthews_corrcoef_binary(preds: np.ndarray, labels: np.ndarray) -> float:
    """Matthews corrcoef binary. Inputs: preds, labels."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return safe_div(tp * tn - fp * fn, denom)


def accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    """Accuracy. Inputs: preds, labels."""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    if len(labels) == 0:
        return 0.0
    return float((preds == labels).mean())


def pearson_corr(preds: np.ndarray, labels: np.ndarray) -> float:
    """Pearson corr. Inputs: preds, labels."""
    x = np.asarray(preds, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(x) == 0 or np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def rankdata_average(x: np.ndarray) -> np.ndarray:
    """Small scipy-free average-rank implementation for Spearman."""
    x = np.asarray(x)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(preds: np.ndarray, labels: np.ndarray) -> float:
    """Spearman corr. Inputs: preds, labels."""
    x = np.asarray(preds, dtype=float)
    y = np.asarray(labels, dtype=float)
    if len(x) == 0:
        return 0.0
    return pearson_corr(rankdata_average(x), rankdata_average(y))


def compute_metrics(task: TaskSpec, preds: Sequence[Any], labels: Sequence[Any]) -> Dict[str, float]:
    """Compute metrics. Inputs: task, preds, labels."""
    if task.task_type == "regression":
        p = np.asarray(preds, dtype=float)
        y = np.asarray(labels, dtype=float)
        mask = np.isfinite(p) & np.isfinite(y)
        p = p[mask]
        y = y[mask]
        pearson = pearson_corr(p, y)
        spearman = spearman_corr(p, y)
        return {
            "n": int(len(y)),
            "pearson": float(pearson),
            "spearman": float(spearman),
            "pearson_spearman_avg": float((pearson + spearman) / 2.0),
        }

    p = np.asarray(preds).astype(int)
    y = np.asarray(labels).astype(int)
    mask = y >= 0
    p = p[mask]
    y = y[mask]
    if len(y) == 0:
        return {"n": 0}

    if task.metric_kind == "matthews_correlation":
        return {
            "n": int(len(y)),
            "matthews_correlation": float(matthews_corrcoef_binary(p, y)),
            "accuracy": accuracy(p, y),
        }
    if task.metric_kind == "accuracy":
        return {"n": int(len(y)), "accuracy": accuracy(p, y)}

    out = {
        "n": int(len(y)),
        "accuracy": accuracy(p, y),
        "f1": float(binary_f1(p, y)),
    }
    if "error_rate" in task.metric_kind:
        out["error_rate"] = float(1.0 - out["accuracy"])
    return out


def compute_lm_ranking_metrics(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Compute lm ranking metrics. Inputs: rows."""
    correct = [int(bool(r.get("correct", False))) for r in rows]
    if not correct:
        return {"n": 0, "pairwise_accuracy": 0.0}
    return {"n": int(len(correct)), "pairwise_accuracy": float(np.mean(correct))}


# ============================================================
# Dataset normalization helpers
# ============================================================

def normalize_label_value(x: Any) -> int:
    """Normalize label value. Inputs: x."""
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, float) and x.is_integer():
        return int(x)
    s = str(x).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "paraphrase", "equivalent", "duplicate"}:
        return 1
    if s in {"0", "false", "f", "no", "n", "non-paraphrase", "not_paraphrase", "not equivalent", "not_duplicate"}:
        return 0
    return int(float(s))


def infer_pair_fields(columns: Sequence[str]) -> Tuple[str, str]:
    """Infer pair fields. Inputs: columns."""
    candidates = [
        ("sentence1", "sentence2"),
        ("sent1", "sent2"),
        ("text1", "text2"),
        ("text_a", "text_b"),
        ("sentence_A", "sentence_B"),
        ("s1", "s2"),
    ]
    cols = set(columns)
    for a, b in candidates:
        if a in cols and b in cols:
            return a, b
    text_like = [c for c in columns if any(k in c.lower() for k in ["sentence", "sent", "text"])]
    if len(text_like) >= 2:
        return text_like[0], text_like[1]
    raise ValueError(f"Cannot infer pair fields from columns: {list(columns)}")


def infer_label_field(columns: Sequence[str]) -> str:
    """Infer label field. Inputs: columns."""
    candidates = ["label", "paraphrase_label", "paraphrase", "gold", "is_paraphrase", "target"]
    cols = set(columns)
    for c in candidates:
        if c in cols:
            return c
    for c in columns:
        if "label" in c.lower() or "gold" in c.lower():
            return c
    raise ValueError(f"Cannot infer label field from columns: {list(columns)}")


def clone_or_update_repo(repo_url: str, repo_dir: Path, allow_download: bool) -> None:
    """Clone or update repo. Inputs: repo_url, repo_dir, allow_download."""
    if repo_dir.exists() and (repo_dir / ".git").exists():
        return
    if repo_dir.exists() and any(repo_dir.iterdir()):
        # User may have manually unpacked the repo.
        return
    if not allow_download:
        raise FileNotFoundError(
            f"Missing external repo at {repo_dir}. Run with --allow_download or clone {repo_url} there."
        )
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(repo_dir)], check=True)


# WiC-TSV parser based on the official repo's reader.
def _read_tsv(input_file: Path, quotechar: Optional[str] = None) -> List[List[str]]:
    """Read tsv. Inputs: input_file, quotechar."""
    with input_file.open("r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t", quotechar=quotechar)
        return [line for line in reader]


def read_wic_tsv_folder(folder: Path) -> List[Dict[str, Any]]:
    """Read wic tsv folder. Inputs: folder."""
    examples_path = next(folder.glob("*_examples.txt"))
    hypernyms_path = next(folder.glob("*_hypernyms.txt"))
    defs_path = next(folder.glob("*_definitions.txt"))
    labels_path = None
    try:
        labels_path = next(folder.glob("*_labels.txt"))
    except StopIteration:
        labels_path = None

    examples = _read_tsv(examples_path)
    hypernyms_rows = _read_tsv(hypernyms_path)
    defs_rows = _read_tsv(defs_path)
    labels_rows = _read_tsv(labels_path) if labels_path else None

    rows: List[Dict[str, Any]] = []
    for i, ex in enumerate(examples):
        if len(ex) < 3:
            continue
        target = ex[0].strip()
        target_index = ex[1].strip()
        context = ex[2].strip()
        hypernyms = [h.replace("_", " ").strip() for h in hypernyms_rows[i]] if i < len(hypernyms_rows) else []
        definition = defs_rows[i][0].strip() if i < len(defs_rows) and defs_rows[i] else ""
        item: Dict[str, Any] = {
            "idx": i,
            "target": target,
            "target_index": target_index,
            "context": context,
            "hypernyms": hypernyms,
            "definition": definition,
        }
        if labels_rows is not None and i < len(labels_rows):
            item["label"] = int(labels_rows[i][0].strip().upper() == "T")
        rows.append(item)
    return rows


def task_to_dict(task: TaskSpec) -> Dict[str, Any]:
    """Task to dict. Inputs: task."""
    d = asdict(task)
    d["text_fields"] = list(task.text_fields)
    return d
