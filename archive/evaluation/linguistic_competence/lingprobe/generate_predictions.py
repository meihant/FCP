#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate LingProbe predictions.

This is the LingProbe counterpart of knowprobe/generate_predictions.py.

Modes by task:
  - classification: supervised fine-tuning + eval split prediction.
  - regression: supervised fine-tuning with num_labels=1 + eval split prediction.
  - sts_h: eval-only, using the PAWS checkpoint by default.
  - blimp: eval-only LM likelihood ranking; no fine-tuning.
"""

from __future__ import annotations

import argparse
from eval.resources import model_revision
import inspect
import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import DatasetDict, load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from archive.evaluation.linguistic_competence.lingprobe.obtain_eval_data import prepare_one_task
from archive.evaluation.linguistic_competence.lingprobe.util import (
    DEFAULT_TASKS,
    TASKS,
    TaskSpec,
    apply_facts_text_template,
    build_nlu_query,
    compute_lm_ranking_metrics,
    compute_metrics,
    has_saved_dataset,
    parse_tasks,
    save_json,
    set_all_seeds,
    task_disk_path,
    write_jsonl,
)


# ============================================================
# Dataset loading / tokenization
# ============================================================

def ensure_task_data(data_dir: Path, task_name: str, allow_download: bool, blimp_configs: str = "all") -> None:
    """Ensure task data. Inputs: data_dir, task_name, allow_download, blimp_configs."""
    if task_name == "blimp":
        manifest = task_disk_path(data_dir, "blimp") / "blimp_manifest.json"
        if manifest.exists():
            return
    else:
        if has_saved_dataset(task_disk_path(data_dir, task_name)):
            return
    prepare_one_task(data_dir, task_name, allow_download=allow_download, blimp_configs=blimp_configs)


def load_task_dataset(data_dir: Path, task: TaskSpec) -> DatasetDict:
    """Load task dataset. Inputs: data_dir, task."""
    path = task_disk_path(data_dir, task.name)
    if not has_saved_dataset(path):
        raise FileNotFoundError(f"Missing cached dataset for {task.name}: {path}")
    return load_from_disk(str(path))


def select_split_samples(dataset, max_samples: Optional[int], seed: int):
    """Select split samples. Inputs: dataset, max_samples, seed."""
    if max_samples is None or max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(max_samples))


def ensure_tokenizer_padding(tokenizer) -> None:
    """Ensure tokenizer padding. Inputs: tokenizer."""
    if tokenizer.pad_token is not None:
        return
    if tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    else:
        tokenizer.add_special_tokens({"pad_token": "<|pad|>"})


def load_tokenizer(model_path: str, trust_remote_code: bool, revision=None):
    """Load tokenizer. Inputs: model_path, trust_remote_code."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=model_revision(model_path, revision), use_fast=True, trust_remote_code=trust_remote_code)
    ensure_tokenizer_padding(tokenizer)
    return tokenizer


def load_seq_model(model_path: str, task: TaskSpec, tokenizer, trust_remote_code: bool, revision=None):
    """Load seq model. Inputs: model_path, task, tokenizer, trust_remote_code."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        revision=model_revision(model_path, revision),
        num_labels=task.num_labels,
        ignore_mismatched_sizes=True,
        trust_remote_code=trust_remote_code,
    )
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.num_labels = task.num_labels
    if task.task_type == "regression":
        model.config.problem_type = "regression"
    return model


def build_text_input(task: TaskSpec, example: Dict[str, Any], tokenizer=None, use_facts_text_template: bool = False) -> str:
    """Build text input. Inputs: task, example, tokenizer, use_facts_text_template."""
    if use_facts_text_template:
        query = build_nlu_query(task, example)
        return apply_facts_text_template(tokenizer, query=query, facts="")
    if task.uses_prompt:
        return build_nlu_query(task, example)
    # For single-field tasks only. Pair tasks are tokenized as pairs.
    if len(task.text_fields) == 1:
        return str(example[task.text_fields[0]])
    return build_nlu_query(task, example)


def tokenize_and_select(
    raw_ds: DatasetDict,
    task: TaskSpec,
    tokenizer,
    max_length: int,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
    seed: int,
    use_facts_text_template: bool,
) -> Tuple[DatasetDict, DatasetDict]:
    """Tokenize and select. Inputs: raw_ds, task, tokenizer, max_length, max_train_samples, max_eval_samples, seed, use_facts_text_template."""
    selected_raw = DatasetDict()
    tokenized = DatasetDict()

    split_names = []
    if task.train_split is not None:
        split_names.append(task.train_split)
    if task.eval_split is not None and task.eval_split not in split_names:
        split_names.append(task.eval_split)

    for split in split_names:
        if split not in raw_ds:
            raise KeyError(f"Task {task.name} requires split {split!r}, available={list(raw_ds.keys())}")
        split_ds = raw_ds[split]
        if split == task.train_split:
            split_ds = select_split_samples(split_ds, max_train_samples, seed)
        else:
            split_ds = select_split_samples(split_ds, max_eval_samples, seed)
        selected_raw[split] = split_ds

        def preprocess(batch):
            """Preprocess. Inputs: batch."""
            n = len(batch[next(iter(batch.keys()))])
            use_single_prompt = use_facts_text_template or task.uses_prompt
            if use_single_prompt:
                texts = []
                for i in range(n):
                    example = {k: batch[k][i] for k in batch.keys()}
                    texts.append(build_text_input(task, example, tokenizer=tokenizer, use_facts_text_template=use_facts_text_template))
                enc = tokenizer(texts, truncation=True, max_length=max_length)
            elif len(task.text_fields) == 1:
                enc = tokenizer(batch[task.text_fields[0]], truncation=True, max_length=max_length)
            elif len(task.text_fields) >= 2:
                enc = tokenizer(batch[task.text_fields[0]], batch[task.text_fields[1]], truncation=True, max_length=max_length)
            else:
                texts = []
                for i in range(n):
                    example = {k: batch[k][i] for k in batch.keys()}
                    texts.append(build_nlu_query(task, example))
                enc = tokenizer(texts, truncation=True, max_length=max_length)

            if task.label_field and task.label_field in batch:
                if task.task_type == "regression":
                    enc["labels"] = [float(x) for x in batch[task.label_field]]
                else:
                    enc["labels"] = [int(x) for x in batch[task.label_field]]
            return enc

        tok = split_ds.map(preprocess, batched=True, remove_columns=list(split_ds.column_names))
        tokenized[split] = tok
    return selected_raw, tokenized


# ============================================================
# Metrics / saving
# ============================================================

def compute_trainer_metrics(task: TaskSpec):
    """Compute trainer metrics. Inputs: task."""
    def _fn(eval_pred):
        """Fn. Inputs: eval_pred."""
        logits, labels = eval_pred
        if task.task_type == "regression":
            preds = np.asarray(logits).reshape(-1)
            return compute_metrics(task, preds, labels)
        preds = np.argmax(logits, axis=-1)
        return compute_metrics(task, preds, labels)
    return _fn


def save_predictions_jsonl(path: Path, raw_split, logits: np.ndarray, task: TaskSpec, split: str) -> List[Dict[str, Any]]:
    """Save predictions jsonl. Inputs: path, raw_split, logits, task, split."""
    rows: List[Dict[str, Any]] = []
    for i in range(len(raw_split)):
        ex = raw_split[int(i)]
        if task.task_type == "regression":
            pred: Any = float(np.asarray(logits[i]).reshape(-1)[0])
            logit_out: Any = pred
        else:
            arr = np.asarray(logits[i]).astype(float)
            pred = int(np.argmax(arr))
            logit_out = [float(x) for x in arr.tolist()]
        item: Dict[str, Any] = {
            "idx": int(ex.get("idx", i)) if isinstance(ex, dict) else int(i),
            "split": split,
            "prediction": pred,
            "logits": logit_out,
        }
        for f in task.text_fields:
            if isinstance(ex, dict) and f in ex:
                item[f] = ex[f]
        if isinstance(ex, dict) and task.label_field and task.label_field in ex:
            gold = ex[task.label_field]
            item["gold"] = float(gold) if task.task_type == "regression" else int(gold)
        rows.append(item)
    write_jsonl(path, rows)
    return rows


def metrics_from_prediction_rows(task: TaskSpec, rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Metrics from prediction rows. Inputs: task, rows."""
    preds, labels = [], []
    for r in rows:
        if "prediction" in r and "gold" in r:
            preds.append(r["prediction"])
            labels.append(r["gold"])
    return compute_metrics(task, preds, labels)


def make_training_args(output_dir: Path, args: argparse.Namespace) -> TrainingArguments:
    """Make training args. Inputs: output_dir, args."""
    sig = inspect.signature(TrainingArguments.__init__)
    params = set(sig.parameters.keys())
    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "num_train_epochs": args.num_train_epochs,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "logging_steps": args.logging_steps,
        "save_strategy": "no",
        "load_best_model_at_end": False,
        "seed": args.seed,
        "data_seed": args.seed,
        "fp16": args.fp16,
        "bf16": args.bf16,
        "remove_unused_columns": True,
        "dataloader_num_workers": args.dataloader_num_workers,
        "report_to": "none",
    }
    if "eval_strategy" in params:
        kwargs["eval_strategy"] = "epoch"
    elif "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "epoch"
    for k in ["lr_scheduler_type", "optim", "max_grad_norm", "group_by_length"]:
        if k in params and hasattr(args, k):
            v = getattr(args, k)
            if v is not None:
                kwargs[k] = v
    kwargs = {k: v for k, v in kwargs.items() if k in params}
    return TrainingArguments(**kwargs)


# ============================================================
# Supervised fine-tuning and prediction
# ============================================================

def run_supervised_task(model_path: str, model_name: str, task: TaskSpec, args: argparse.Namespace) -> Dict[str, Any]:
    """Run supervised task. Inputs: model_path, model_name, task, args."""
    print("=" * 100)
    print(f"[SUPERVISED] model={model_name} task={task.name} type={task.task_type}")
    data_dir = Path(args.data_dir)
    output_root = Path(args.output_dir) / model_name
    out_dir = output_root / task.name
    ckpt_dir = out_dir / "checkpoint-last"

    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_ds = load_task_dataset(data_dir, task)
    tokenizer = load_tokenizer(model_path if not args.skip_train else str(ckpt_dir), args.trust_remote_code,
                               revision=None if args.skip_train else args.revision)
    selected_raw, tok_ds = tokenize_and_select(
        raw_ds=raw_ds,
        task=task,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        use_facts_text_template=args.use_facts_text_template,
    )

    if task.train_split is None or task.eval_split is None:
        raise ValueError(f"Task {task.name} is not a supervised train/eval task")
    if task.train_split not in tok_ds or task.eval_split not in tok_ds:
        raise ValueError(f"Missing required splits for {task.name}: {list(tok_ds)}")
    if "labels" not in tok_ds[task.train_split].column_names:
        raise ValueError(f"Train split for {task.name} has no labels")

    if args.skip_train:
        if not ckpt_dir.exists():
            raise FileNotFoundError(f"--skip_train requested but checkpoint does not exist: {ckpt_dir}")
        model = load_seq_model(str(ckpt_dir), task, tokenizer, args.trust_remote_code)
    else:
        model = load_seq_model(model_path, task, tokenizer, args.trust_remote_code, revision=args.revision)

    training_args = make_training_args(out_dir / "trainer", args)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tok_ds[task.train_split],
        eval_dataset=tok_ds[task.eval_split],
        data_collator=data_collator,
        compute_metrics=compute_trainer_metrics(task),
        processing_class=tokenizer,
    )

    if not args.skip_train:
        print(f"[TRAIN] {model_name}/{task.name}")
        trainer.train()
        print(f"[SAVE] {ckpt_dir}")
        trainer.save_model(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))

    print(f"[PREDICT] {task.name}/{task.eval_split}")
    result = trainer.predict(tok_ds[task.eval_split])
    logits = result.predictions
    pred_path = out_dir / f"preds_{task.eval_split}.jsonl"
    rows = save_predictions_jsonl(pred_path, selected_raw[task.eval_split], logits, task, task.eval_split)
    metrics = metrics_from_prediction_rows(task, rows)
    save_json(out_dir / f"eval_{task.eval_split}.json", metrics)

    summary = {
        "model_name": model_name,
        "model_path": model_path,
        "revision": args.revision,
        "task": task.name,
        "task_type": task.task_type,
        "train_split": task.train_split,
        "eval_split": task.eval_split,
        "metrics": metrics,
        "output_dir": str(out_dir),
        "checkpoint_dir": str(ckpt_dir),
        "prediction_file": str(pred_path),
        "use_facts_text_template": bool(args.use_facts_text_template),
    }
    save_json(out_dir / "eval.json", summary)
    del trainer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# ============================================================
# STS-H external eval from PAWS checkpoint
# ============================================================

def run_external_classification_task(model_name: str, task: TaskSpec, args: argparse.Namespace) -> Dict[str, Any]:
    """Run external classification task. Inputs: model_name, task, args."""
    print("=" * 100)
    print(f"[EXTERNAL EVAL] task={task.name} using base checkpoint task={task.base_checkpoint_task}")
    if task.base_checkpoint_task is None:
        raise ValueError(f"External task {task.name} requires base_checkpoint_task")

    output_root = Path(args.output_dir) / model_name
    ckpt_dir = Path(args.sts_h_checkpoint) if args.sts_h_checkpoint else output_root / task.base_checkpoint_task / "checkpoint-last"
    if not ckpt_dir.exists():
        raise FileNotFoundError(
            f"Cannot evaluate {task.name}: base checkpoint not found: {ckpt_dir}. "
            f"Run task '{task.base_checkpoint_task}' first, or pass --sts_h_checkpoint."
        )

    out_dir = output_root / f"{task.name}_from_{task.base_checkpoint_task}"
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_ds = load_task_dataset(Path(args.data_dir), task)
    if task.eval_split not in raw_ds:
        raise KeyError(f"Task {task.name} requires split {task.eval_split!r}, got {list(raw_ds)}")

    tokenizer = load_tokenizer(str(ckpt_dir), args.trust_remote_code)
    _, tok_ds = tokenize_and_select(
        raw_ds=raw_ds,
        task=task,
        tokenizer=tokenizer,
        max_length=args.max_length,
        max_train_samples=None,
        max_eval_samples=args.max_eval_samples,
        seed=args.seed,
        use_facts_text_template=args.use_facts_text_template,
    )
    eval_raw = raw_ds[task.eval_split]
    if args.max_eval_samples and args.max_eval_samples > 0:
        eval_raw = eval_raw.select(range(min(args.max_eval_samples, len(eval_raw))))

    model = load_seq_model(str(ckpt_dir), task, tokenizer, args.trust_remote_code)
    training_args = make_training_args(out_dir / "trainer_eval_only", args)
    # External eval only: disable Trainer eval loop.
    # We only use Trainer.predict() here.  make_training_args() sets
    # eval_strategy='epoch' for supervised fine-tuning, but external eval
    # does not pass eval_dataset to Trainer, which causes recent
    # Transformers versions to raise an error.
    try:
        from transformers.trainer_utils import IntervalStrategy
        _no_eval_strategy = IntervalStrategy.NO
    except Exception:
        _no_eval_strategy = "no"

    if hasattr(training_args, "eval_strategy"):
        training_args.eval_strategy = _no_eval_strategy
    if hasattr(training_args, "evaluation_strategy"):
        training_args.evaluation_strategy = _no_eval_strategy
    if hasattr(training_args, "do_eval"):
        training_args.do_eval = False

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        processing_class=tokenizer,
    )
    result = trainer.predict(tok_ds[task.eval_split])
    pred_path = out_dir / f"preds_{task.eval_split}.jsonl"
    rows = save_predictions_jsonl(pred_path, eval_raw, result.predictions, task, task.eval_split)
    metrics = metrics_from_prediction_rows(task, rows)
    save_json(out_dir / f"eval_{task.eval_split}.json", metrics)

    summary = {
        "model_name": model_name,
        "task": task.name,
        "task_type": task.task_type,
        "base_checkpoint_task": task.base_checkpoint_task,
        "checkpoint_dir": str(ckpt_dir),
        "eval_split": task.eval_split,
        "metrics": metrics,
        "output_dir": str(out_dir),
        "prediction_file": str(pred_path),
    }
    save_json(out_dir / "eval.json", summary)
    del trainer
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# ============================================================
# BLiMP LM ranking
# ============================================================

def avg_logprob_sentences(model, tokenizer, sentences: Sequence[str], device: torch.device, max_length: int) -> List[float]:
    """Avg logprob sentences. Inputs: model, tokenizer, sentences, device, max_length."""
    enc = tokenizer(
        list(sentences),
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
        logits = out.logits
        shift_logits = logits[:, :-1, :]
        shift_labels = enc["input_ids"][:, 1:]
        shift_mask = enc.get("attention_mask", torch.ones_like(enc["input_ids"]))[:, 1:]
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        token_log_probs = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
        token_log_probs = token_log_probs * shift_mask
        lengths = shift_mask.sum(dim=-1).clamp(min=1)
        scores = token_log_probs.sum(dim=-1) / lengths
    return [float(x) for x in scores.detach().cpu().tolist()]


def run_blimp_task(model_path: str, model_name: str, args: argparse.Namespace) -> Dict[str, Any]:
    """Run blimp task. Inputs: model_path, model_name, args."""
    task = TASKS["blimp"]
    print("=" * 100)
    print(f"[BLIMP] LM ranking model={model_name}")
    root = task_disk_path(Path(args.data_dir), "blimp")
    manifest_path = root / "blimp_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing BLiMP manifest: {manifest_path}. Run obtain_eval_data.py first.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    configs = manifest["configs"]
    if args.blimp_eval_configs.strip().lower() != "all":
        requested = {x.strip() for x in args.blimp_eval_configs.split(",") if x.strip()}
        configs = [c for c in configs if c in requested]

    out_dir = Path(args.output_dir) / model_name / "blimp"
    if out_dir.exists() and args.overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_path, args.trust_remote_code, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(model_path, revision=args.revision, trust_remote_code=args.trust_remote_code)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    all_rows: List[Dict[str, Any]] = []
    per_config: Dict[str, Dict[str, float]] = {}
    for cfg in configs:
        ds = load_from_disk(str(root / cfg))
        split_ds = ds[task.eval_split]
        if args.max_eval_samples and args.max_eval_samples > 0:
            split_ds = split_ds.select(range(min(args.max_eval_samples, len(split_ds))))
        rows: List[Dict[str, Any]] = []
        for start in range(0, len(split_ds), args.lm_batch_size):
            batch = split_ds[start:start + args.lm_batch_size]
            good = batch[task.good_field]
            bad = batch[task.bad_field]
            good_scores = avg_logprob_sentences(model, tokenizer, good, device, args.max_length)
            bad_scores = avg_logprob_sentences(model, tokenizer, bad, device, args.max_length)
            for j, (sg, sb, gs, bs) in enumerate(zip(good, bad, good_scores, bad_scores)):
                rows.append({
                    "idx": int(start + j),
                    "subset": cfg,
                    "sentence_good": sg,
                    "sentence_bad": sb,
                    "score_good": float(gs),
                    "score_bad": float(bs),
                    "prediction": int(gs > bs),
                    "gold": 1,
                    "correct": bool(gs > bs),
                })
        per_config[cfg] = compute_lm_ranking_metrics(rows)
        all_rows.extend(rows)
        print(f"[BLIMP] {cfg}: {per_config[cfg]}")

    pred_path = out_dir / "preds_eval.jsonl"
    write_jsonl(pred_path, all_rows)
    overall = compute_lm_ranking_metrics(all_rows)
    summary = {
        "model_name": model_name,
        "model_path": model_path,
        "revision": args.revision,
        "task": "blimp",
        "metrics": overall,
        "per_config": per_config,
        "prediction_file": str(pred_path),
        "output_dir": str(out_dir),
    }
    save_json(out_dir / "eval.json", summary)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# ============================================================
# Top-level
# ============================================================

def run(args: argparse.Namespace) -> None:
    """Run. Inputs: args."""
    if not args.model_path:
        raise ValueError("--model_path is required")
    if not args.model_name:
        raise ValueError("--model_name is required")
    args.revision = model_revision(args.model_path, getattr(args, 'revision', None))
    set_seed(args.seed)
    set_all_seeds(args.seed)

    task_names = parse_tasks(args.tasks)
    data_dir = Path(args.data_dir)
    for task_name in task_names:
        ensure_task_data(data_dir, task_name, args.allow_download, args.blimp_configs)

    summaries: List[Dict[str, Any]] = []
    for task_name in task_names:
        task = TASKS[task_name]
        if task.task_type in {"classification", "regression"}:
            summaries.append(run_supervised_task(args.model_path, args.model_name, task, args))
        elif task.task_type == "external_classification":
            summaries.append(run_external_classification_task(args.model_name, task, args))
        elif task.task_type == "lm_ranking":
            summaries.append(run_blimp_task(args.model_path, args.model_name, args))
        else:
            raise ValueError(f"Unsupported task type: {task.task_type}")

    out_path = Path(args.output_dir) / args.model_name / "predict_summary.json"
    save_json(out_path, summaries)
    print(f"[SAVED] predict summary: {out_path}")
    print("[DONE] generate_predictions")


def parse_args() -> argparse.Namespace:
    """Parse and validate the command-line options for this workflow."""
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--revision", default=None)
    p.add_argument("--model_name", required=True)
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--data_dir", default="./lingprobe_data")
    p.add_argument("--output_dir", default="./runs")
    p.add_argument("--allow_download", action="store_true")
    p.add_argument("--blimp_configs", default="all", help="Configs to download during setup when BLiMP is requested.")
    p.add_argument("--blimp_eval_configs", default="all", help="Configs to evaluate when BLiMP is requested.")
    p.add_argument("--sts_h_checkpoint", default=None, help="Optional classifier checkpoint for STS-H; defaults to runs/<model>/paws/checkpoint-last.")

    p.add_argument("--max_length", type=int, default=256)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_eval_samples", type=int, default=0)
    p.add_argument("--lm_batch_size", type=int, default=8)

    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.06)
    p.add_argument("--per_device_train_batch_size", type=int, default=16)
    p.add_argument("--per_device_eval_batch_size", type=int, default=32)
    p.add_argument("--gradient_accumulation_steps", type=int, default=1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--lr_scheduler_type", default="linear")
    p.add_argument("--optim", default=None)
    p.add_argument("--group_by_length", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--dataloader_num_workers", type=int, default=2)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--skip_train", action="store_true", help="Load checkpoint-last for supervised tasks and only predict.")
    p.add_argument("--use_facts_text_template", action="store_true")
    args = p.parse_args()
    args.max_train_samples = args.max_train_samples or None
    args.max_eval_samples = args.max_eval_samples or None
    if args.fp16 and args.bf16:
        raise ValueError("Use at most one of --fp16 and --bf16")
    return args


def main() -> None:
    """Parse command-line arguments and execute this module's documented workflow."""
    run(parse_args())


if __name__ == "__main__":
    main()
