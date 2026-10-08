#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Baseline training: SmolLM2 from scratch with normal next-token prediction.

Input JSONL / JSONL.GZ format:
  {"facts": "...", "text": "..."}

This baseline only uses:
  text

It does NOT use:
  facts
  chat template
  instruction format
  assistant-only loss masking

Objective:
  standard causal language modeling
  labels = input_ids
"""

import os
import json
import gzip
import argparse
from pathlib import Path
from typing import List, Dict, Any

import torch
from torch.utils.data import IterableDataset

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    set_seed,
)

def is_main_process():
    """Return whether this process is the distributed logging rank."""
    return int(os.environ.get("RANK", "0")) == 0

DEFAULT_WORKDIR = "."
DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2"


# Keep the same tokenizer size as our facts-to-text model for fair comparison.
# These tokens are not used in text-only baseline training.
SPECIAL_TOKENS = [
    "[Start]",
    "[Mid-SR]",
    "[Mid-RO]",
    "[End]",
    "<|im_start|>",
    "<|im_end|>",
]


def print_rank0(*args, **kwargs):
    """Print only from the main distributed process."""
    if is_main_process():
        print(*args, **kwargs)


def list_jsonl_files(path: Path) -> List[Path]:
    """List input JSONL shards in deterministic filename order."""
    if path.is_file():
        return [path]

    if not path.is_dir():
        raise FileNotFoundError(f"Data path does not exist: {path}")

    files = []

    for p in sorted(path.iterdir()):
        if not p.is_file():
            continue

        name = p.name

        if not (name.endswith(".jsonl") or name.endswith(".jsonl.gz")):
            continue

        if ".err." in name:
            print_rank0(f"[SKIP] error file: {p}")
            continue

        files.append(p)

    if not files:
        raise FileNotFoundError(f"No jsonl/jsonl.gz files found in: {path}")

    return files


def open_jsonl(path: Path):
    """Open plain or gzip-compressed JSONL as UTF-8 text."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


class StreamingTextDataset(IterableDataset):
    """
    Streaming dataset for normal causal LM training.

    Each global worker reads a sample-level shard:
      sample_id % global_num_workers == global_worker_id

    This avoids loading all JSON into CPU memory and keeps sharding
    consistent with the facts-to-text training script.
    """

    def __init__(
        self,
        data_path: str,
        tokenizer,
        text_field: str,
        cutoff_len: int,
        repeat: bool = True,
    ):
        """Store configuration and initialize the required local state."""
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.text_field = text_field
        self.cutoff_len = cutoff_len
        self.repeat = repeat
        self.files = list_jsonl_files(self.data_path)

        print_rank0(">>> Training files:")
        for f in self.files:
            print_rank0(f"  - {f}")

    def _encode_example(self, obj: Dict[str, Any]):
        """Encode a source record with the applicable training labels."""
        text = obj.get(self.text_field, "")

        if not str(text).strip():
            return None

        text = str(text).strip()

        if self.tokenizer.eos_token:
            text = text + self.tokenizer.eos_token

        enc = self.tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.cutoff_len,
        )

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        if not input_ids:
            return None

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.copy(),
        }

    def __iter__(self):
        """Yield deterministically sharded training records across workers."""
        rank = int(os.environ.get("RANK", "0"))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is None:
            worker_id = 0
            num_workers = 1
        else:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers

        global_worker_id = rank * num_workers + worker_id
        global_num_workers = world_size * num_workers
        print_rank0(
            f">>> Sample-level sharding enabled: "
            f"num_files={len(self.files)}, world_size={world_size}, "
            f"num_workers={num_workers}, global_num_workers={global_num_workers}"
        )

        while True:
            sample_id = 0

            for file_path in self.files:
                with open_jsonl(file_path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue

                        if sample_id % global_num_workers != global_worker_id:
                            sample_id += 1
                            continue

                        sample_id += 1

                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue

                        ex = self._encode_example(obj)
                        if ex is not None:
                            yield ex

            if not self.repeat:
                break


class CausalLMCollator:
    """
    Dynamic padding collator for causal LM.
    """

    def __init__(self, tokenizer, label_pad_token_id: int = -100):
        """Store configuration and initialize the required local state."""
        self.tokenizer = tokenizer
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features: List[Dict[str, List[int]]]):
        """Pad a training batch while masking padding labels."""
        max_len = max(len(x["input_ids"]) for x in features)
        pad_id = self.tokenizer.pad_token_id

        input_ids = []
        attention_mask = []
        labels = []

        for x in features:
            ids = x["input_ids"]
            mask = x["attention_mask"]
            lab = x["labels"]

            pad_len = max_len - len(ids)

            input_ids.append(ids + [pad_id] * pad_len)
            attention_mask.append(mask + [0] * pad_len)
            labels.append(lab + [self.label_pad_token_id] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def build_tokenizer(base_model: str, output_dir: Path):
    """Load the tokenizer and register the training special tokens."""
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        use_fast=True,
        trust_remote_code=True,
    )

    tokenizer.add_special_tokens(
        {
            "additional_special_tokens": SPECIAL_TOKENS,
        }
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    output_dir.mkdir(parents=True, exist_ok=True)
    if is_main_process():
        tokenizer.save_pretrained(output_dir)

    return tokenizer


def build_model_from_scratch(base_model: str, tokenizer):
    """Initialize random model weights from architecture configuration."""
    config = AutoConfig.from_pretrained(
        base_model,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=True,
    )

    model.resize_token_embeddings(len(tokenizer))

    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.bos_token_id = tokenizer.bos_token_id

    return model


def parse_args():
    """Parse explicit data, model, and training options."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workdir",
        type=str,
        default=DEFAULT_WORKDIR,
    )

    parser.add_argument(
        "--data_file",
        type=str,
        default=f"{DEFAULT_WORKDIR}/data/fineweb_edu_triple_2B",
    )

    parser.add_argument(
        "--base_model",
        type=str,
        default=DEFAULT_BASE_MODEL,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="runs/baseline",
    )

    parser.add_argument("--text_field", type=str, default="text")

    parser.add_argument("--cutoff_len", type=int, default=4096)
    parser.add_argument("--max_steps", type=int, default=8000)
    parser.add_argument("--learning_rate", type=float, default=3e-4)

    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)

    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--save_total_limit", type=int, default=3)

    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Trainer checkpoint directory to resume from.",
    )

    parser.add_argument("--dataloader_num_workers", type=int, default=0)

    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main():
    """Run train smollm2 baseline using explicit command-line inputs."""
    args = parse_args()
    set_seed(args.seed)

    workdir = Path(args.workdir)
    data_file = Path(args.data_file)
    output_dir = Path(args.output_dir)

    cache_dir = workdir / "cache"
    os.environ.setdefault("HF_HOME", str(cache_dir / "hf_home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir / "datasets"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    output_dir.mkdir(parents=True, exist_ok=True)

    print_rank0("=" * 80)
    print_rank0("Baseline: SmolLM2 normal next-token prediction from scratch")
    print_rank0("=" * 80)
    print_rank0(f"Workdir      : {workdir}")
    print_rank0(f"Data file    : {data_file}")
    print_rank0(f"Base config  : {args.base_model}")
    print_rank0(f"Output dir   : {output_dir}")
    print_rank0(f"Text field   : {args.text_field}")
    print_rank0(f"Cutoff len   : {args.cutoff_len}")
    print_rank0(f"Max steps    : {args.max_steps}")
    print_rank0("=" * 80)

    print_rank0(">>> Loading tokenizer...")
    tokenizer = build_tokenizer(
        base_model=args.base_model,
        output_dir=output_dir,
    )

    print_rank0("Tokenizer size:", len(tokenizer))
    print_rank0("Special tokens:", tokenizer.additional_special_tokens)

    print_rank0(">>> Initializing model from scratch...")
    model = build_model_from_scratch(
        base_model=args.base_model,
        tokenizer=tokenizer,
    )

    print_rank0(f"Total params    : {sum(p.numel() for p in model.parameters()):,}")
    print_rank0(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    print_rank0(">>> Building streaming text dataset...")

    train_dataset = StreamingTextDataset(
        data_path=str(data_file),
        tokenizer=tokenizer,
        text_field=args.text_field,
        cutoff_len=args.cutoff_len,
        repeat=True,
    )

    data_collator = CausalLMCollator(
        tokenizer=tokenizer,
        label_pad_token_id=-100,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,

        do_train=True,
        do_eval=False,

        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,

        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,

        bf16=args.bf16,
        fp16=False,

        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        accelerator_config={"dispatch_batches": False},

        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
    )

    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    print_rank0(">>> Start baseline training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print_rank0(">>> Saving final model and tokenizer...")
    trainer.save_model(str(output_dir))

    if is_main_process():
        tokenizer.save_pretrained(str(output_dir))

    print_rank0("=" * 80)
    print_rank0("Done.")
    print_rank0(f"Saved to: {output_dir}")
    print_rank0("=" * 80)


if __name__ == "__main__":
    main()
