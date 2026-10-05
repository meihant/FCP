#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train an FCP causal language model from configuration with factual reconstruction.

Working dir:
  .

Expected JSONL format:
  {"facts": "...", "text": "..."}

Default input:
  ./data/train.jsonl

Main features:
  1. Initialize SmolLM2-135M model weights from scratch.
  2. Load SmolLM2 tokenizer.
  3. Add triple markers as special tokens:
       [Start], [Mid-SR], [Mid-RO], [End]
  4. Add ChatML-style special tokens:
       <|im_start|>, <|im_end|>
  5. Use tokenizer.apply_chat_template().
  6. Train only on assistant response tokens.
"""

import os
import json
import gzip
import argparse
import hashlib
import random
from pathlib import Path
from typing import Dict, List, Any

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    set_seed,
)

def is_main_process():
    """Return whether this process is rank zero in distributed training."""
    return int(os.environ.get("RANK", "0")) == 0

DEFAULT_WORKDIR = "."
DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M"

TRIPLE_SPECIAL_TOKENS = [
    "[Start]",
    "[Mid-SR]",
    "[Mid-RO]",
    "[End]",
]

CHAT_SPECIAL_TOKENS = [
    "<|im_start|>",
    "<|im_end|>",
]

CHATML_TEMPLATE = """{% for message in messages %}{% if message['role'] == 'system' %}<|im_start|>system
{{ message['content'] }}<|im_end|>
{% elif message['role'] == 'user' %}<|im_start|>user
{{ message['content'] }}<|im_end|>
{% elif message['role'] == 'assistant' %}<|im_start|>assistant
{{ message['content'] }}<|im_end|>
{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant
{% endif %}"""


def open_jsonl(path: Path):
    """Open a plain or gzip-compressed JSONL file as a UTF-8 text stream."""
    if str(path).endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")

'''
def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    data = []

    with open_jsonl(path) as f:
        for line_id, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except Exception as e:
                print(f"[WARN] skip invalid json line {line_id}: {e}")
                continue

            data.append(obj)

    return data
'''
def list_jsonl_files(path: Path) -> List[Path]:
    """
    If path is a file, read this file.
    If path is a directory, read all *.jsonl.gz and *.jsonl files inside it.

    By default, skip *.err.jsonl.gz files.
    """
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

        # Skip error files.
        if ".err." in name:
            print(f"[SKIP] error file: {p}")
            continue

        files.append(p)

    if not files:
        raise FileNotFoundError(f"No jsonl/jsonl.gz files found in: {path}")

    return files


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Read either:
      1. a single jsonl/jsonl.gz file
      2. a directory containing multiple jsonl/jsonl.gz files
    """
    data = []
    files = list_jsonl_files(path)

    print(">>> Reading training files:")
    for p in files:
        print(f"  - {p}")

    for file_path in files:
        n_before = len(data)

        with open_jsonl(file_path) as f:
            for line_id, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    obj = json.loads(line)
                except Exception as e:
                    print(f"[WARN] skip invalid json line {line_id} in {file_path}: {e}")
                    continue

                data.append(obj)

        n_after = len(data)
        print(f">>> Loaded {n_after - n_before} examples from {file_path}")

    print(f">>> Total loaded examples: {len(data)}")
    return data

def normalize_facts(facts: str) -> str:
    """Normalize serialized factual triples before constructing the training prefix."""
    facts = str(facts).strip()

    # Keep one triple per line if the input already has lines.
    lines = [x.strip() for x in facts.splitlines() if x.strip()]

    if len(lines) > 1:
        return "\n".join(lines)

    # If all triples are concatenated, make [End] a line boundary.
    facts = facts.replace("[End]", "[End]\n")
    lines = [x.strip() for x in facts.splitlines() if x.strip()]
    return "\n".join(lines)


def build_user_content(facts: str) -> str:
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


def random_token_ids_for_facts(tokenizer, facts: str, count: int, seed: int) -> List[int]:
    """Return a deterministic, non-special random-token prefix of exactly count IDs."""
    candidates = getattr(tokenizer, "_random_prefix_candidate_ids", None)
    if candidates is None:
        blocked = set(tokenizer.all_special_ids)
        candidates = [token_id for token_id in range(len(tokenizer)) if token_id not in blocked]
        tokenizer._random_prefix_candidate_ids = candidates
    if not candidates:
        raise ValueError("Tokenizer has no non-special token IDs for random-prefix sampling")

    digest = hashlib.sha256(f"{seed}\0{facts}".encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], byteorder="big", signed=False))
    return [candidates[rng.randrange(len(candidates))] for _ in range(count)]


def encode_facts_to_text_example(
    obj,
    tokenizer,
    facts_field: str,
    text_field: str,
    cutoff_len: int,
    prefix_mode: str = "semantic",
    random_prefix_seed: int = 42,
    replacement_ids_fn=None,
):
    """Tokenize a reconstruction example and mask every prompt token with -100.

    Return None for missing evidence or passage text. The optional random-prefix
    control replaces only the facts span and preserves its token length.
    """
    facts = normalize_facts(obj.get(facts_field, ""))
    text = str(obj.get(text_field, "")).strip()
    if not facts or not text:
        return None

    user_content = build_user_content(facts)
    prompt_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": text},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )

    prompt_encoding = tokenizer(
        prompt_text,
        add_special_tokens=False,
        truncation=True,
        max_length=cutoff_len,
        return_offsets_mapping=(prefix_mode == "random"),
    )
    full_encoding = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=cutoff_len,
        return_offsets_mapping=(prefix_mode == "random"),
    )
    prompt_ids = prompt_encoding["input_ids"]
    full_ids = full_encoding["input_ids"]

    if prefix_mode == "random":
        facts_start = prompt_text.rfind(facts)
        if facts_start < 0 or full_text[facts_start : facts_start + len(facts)] != facts:
            raise ValueError("Could not locate factual-triple span in rendered chat template")
        facts_end = facts_start + len(facts)

        def fact_positions(offsets):
            """Fact positions. Inputs: offsets."""
            return [
                i
                for i, (start, end) in enumerate(offsets)
                if end > start and start < facts_end and end > facts_start
            ]

        prompt_positions = fact_positions(prompt_encoding["offset_mapping"])
        full_positions = fact_positions(full_encoding["offset_mapping"])
        if len(prompt_positions) != len(full_positions):
            raise ValueError(
                "Triple token span differs between prompt and full sequence: "
                f"{len(prompt_positions)} != {len(full_positions)}"
            )
        replacements = (
            replacement_ids_fn(tokenizer, facts, text, len(prompt_positions), random_prefix_seed)
            if replacement_ids_fn is not None else
            random_token_ids_for_facts(tokenizer, facts, len(prompt_positions), random_prefix_seed)
        )
        if len(replacements) != len(prompt_positions):
            raise ValueError("Replacement must preserve the exact triple-token span length")
        for position, token_id in zip(prompt_positions, replacements):
            prompt_ids[position] = token_id
        for position, token_id in zip(full_positions, replacements):
            full_ids[position] = token_id

    labels = full_ids.copy()
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


class FactsToTextSFTDataset(Dataset):
    def __init__(
        self,
        data: List[Dict[str, Any]],
        tokenizer,
        facts_field: str,
        text_field: str,
        cutoff_len: int,
        repeat: bool = True,
        skip_seen_samples: int = 0,
        manifest_path: str = None,
        prefix_mode: str = "semantic",
        random_prefix_seed: int = 42,
    ):
        """Initialize the object and retain the supplied configuration."""
        self.data = data
        self.tokenizer = tokenizer
        self.facts_field = facts_field
        self.text_field = text_field
        self.cutoff_len = cutoff_len
        self.repeat = repeat
        self.prefix_mode = prefix_mode
        self.random_prefix_seed = random_prefix_seed

    def __len__(self):
        """Return the number of examples available in this dataset."""
        return len(self.data)

    def __getitem__(self, idx):
        """Return the indexed example in the representation expected by the trainer."""
        return encode_facts_to_text_example(
            self.data[idx], self.tokenizer, self.facts_field, self.text_field,
            self.cutoff_len, self.prefix_mode, self.random_prefix_seed,
        )

class StreamingFactsToTextSFTDataset(torch.utils.data.IterableDataset):
    def __init__(
        self,
        data_path: str,
        tokenizer,
        facts_field: str,
        text_field: str,
        cutoff_len: int,
        repeat: bool = True,
        skip_seen_samples: int = 0,
        manifest_path: str = None,
        prefix_mode: str = "semantic",
        random_prefix_seed: int = 42,
    ):
        """Initialize the object and retain the supplied configuration."""
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.facts_field = facts_field
        self.text_field = text_field
        self.cutoff_len = cutoff_len
        self.repeat = repeat
        self.skip_seen_samples = int(skip_seen_samples)
        self.manifest_path = manifest_path
        self.prefix_mode = prefix_mode
        self.random_prefix_seed = random_prefix_seed
        self.files = self._list_files(self.data_path)

        (
            self.start_file_idx,
            self.start_line_offset,
            self.start_sample_id,
            self.fast_resume_enabled,
        ) = self._resolve_fast_start()

        print(
            f"[StreamingDataset] skip_seen_samples={self.skip_seen_samples}, "
            f"start_file_idx={self.start_file_idx}, "
            f"start_line_offset={self.start_line_offset}, "
            f"start_sample_id={self.start_sample_id}, "
            f"fast_resume_enabled={self.fast_resume_enabled}",
            flush=True,
        )

    def _list_files(self, path: Path):
        """List files. Inputs: path."""
        if path.is_file():
            return [path]

        files = []
        for p in sorted(path.iterdir()):
            if not p.is_file():
                continue
            if not (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz")):
                continue
            if ".err." in p.name:
                continue
            if p.name == "_manifest_line_counts.json":
                continue
            files.append(p)

        if not files:
            raise FileNotFoundError(f"No jsonl/jsonl.gz files found in {path}")

        return files

    def _resolve_fast_start(self):
        """
        Fast resume for deterministic, non-shuffled streaming.

        If a manifest exists, convert global skip_seen_samples into:
          - start_file_idx
          - start_line_offset

        If no valid manifest exists, fall back to slow line-by-line skipping.
        """
        if self.skip_seen_samples <= 0:
            return 0, 0, 0, True

        manifest_path = self.manifest_path

        if manifest_path is None and self.data_path.is_dir():
            candidate = self.data_path / "_manifest_line_counts.json"
            if candidate.exists():
                manifest_path = str(candidate)

        if not manifest_path:
            print("[StreamingDataset] No manifest_path; fallback to slow skip.", flush=True)
            return 0, 0, 0, False

        manifest_path = Path(manifest_path)
        if not manifest_path.exists():
            print(f"[StreamingDataset] Manifest not found: {manifest_path}; fallback to slow skip.", flush=True)
            return 0, 0, 0, False

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        manifest_files = manifest.get("files", [])
        manifest_paths = [str(Path(x["path"])) for x in manifest_files]
        current_paths = [str(Path(x)) for x in self.files]

        if manifest_paths != current_paths:
            print("[StreamingDataset] Manifest file order does not match current files; fallback to slow skip.", flush=True)
            return 0, 0, 0, False

        total = sum(int(x["num_lines"]) for x in manifest_files)
        if total <= 0:
            print("[StreamingDataset] Empty manifest; fallback to slow skip.", flush=True)
            return 0, 0, 0, False

        # File position wraps if skip exceeds one full pass.
        remain = self.skip_seen_samples % total if self.repeat else self.skip_seen_samples

        for i, item in enumerate(manifest_files):
            n = int(item["num_lines"])
            if remain >= n:
                remain -= n
                continue

            # Keep start_sample_id as the original global skip count.
            # This preserves deterministic rank/worker modulo sharding.
            return i, remain, self.skip_seen_samples, True

        return len(self.files), 0, self.skip_seen_samples, True

    def _open_file(self, path: Path):
        """Open file. Inputs: path."""
        if str(path).endswith(".gz"):
            return gzip.open(path, "rt", encoding="utf-8")
        return open(path, "r", encoding="utf-8")

    def _encode_example(self, obj):
        """Encode example. Inputs: obj."""
        return encode_facts_to_text_example(
            obj, self.tokenizer, self.facts_field, self.text_field,
            self.cutoff_len, self.prefix_mode, self.random_prefix_seed,
        )

    def __iter__(self):
        """Stream examples deterministically across distributed ranks and workers.

        Honor the saved global sample offset, skip malformed JSON records, and
        repeat the corpus when requested for step-budgeted training.
        """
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

        if self.fast_resume_enabled:
            sample_id = self.start_sample_id
        else:
            sample_id = 0

        first_pass = True

        while True:
            if first_pass and self.fast_resume_enabled:
                file_iter = enumerate(self.files[self.start_file_idx:], start=self.start_file_idx)
            else:
                file_iter = enumerate(self.files)

            for file_idx, file_path in file_iter:
                with self._open_file(file_path) as f:
                    for line_idx, line in enumerate(f):
                        # Fast manifest-based skip inside the first resumed file.
                        if (
                            first_pass
                            and self.fast_resume_enabled
                            and file_idx == self.start_file_idx
                            and line_idx < self.start_line_offset
                        ):
                            continue

                        line = line.strip()
                        if not line:
                            continue

                        # Slow fallback skip if manifest is unavailable.
                        if (not self.fast_resume_enabled) and sample_id < self.skip_seen_samples:
                            sample_id += 1
                            continue

                        # Deterministic non-shuffled sharding across DDP ranks and dataloader workers.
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

            first_pass = False

            if not self.repeat:
                break


def build_tokenizer(base_model: str, output_dir: Path):
    """Build tokenizer. Inputs: base_model, output_dir."""
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        use_fast=True,
        trust_remote_code=True,
    )

    tokenizer.chat_template = CHATML_TEMPLATE

    special_tokens = {
        "additional_special_tokens": TRIPLE_SPECIAL_TOKENS + CHAT_SPECIAL_TOKENS,
    }

    tokenizer.add_special_tokens(special_tokens)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "right"

    output_dir.mkdir(parents=True, exist_ok=True)
    if int(os.environ.get("RANK", "0")) == 0:
        tokenizer.save_pretrained(output_dir)

    return tokenizer


def build_model_from_scratch(base_model: str, tokenizer):
    """Initialize random model weights from the base architecture and resize token embeddings."""
    config = AutoConfig.from_pretrained(
        base_model,
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_config(
        config,
        trust_remote_code=True,
    )

    model.resize_token_embeddings(len(tokenizer))

    if hasattr(model, "config"):
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.eos_token_id = tokenizer.eos_token_id
        model.config.bos_token_id = tokenizer.bos_token_id

    return model

class FixedLengthSeq2SeqCollator:
    def __init__(self, tokenizer, max_length: int, label_pad_token_id: int = -100):
        """Initialize the object and retain the supplied configuration."""
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_pad_token_id = label_pad_token_id

    def __call__(self, features):
        """Process the supplied input using the configured model and return the result."""
        input_ids = []
        attention_mask = []
        labels = []

        pad_id = self.tokenizer.pad_token_id

        for x in features:
            ids = x["input_ids"][:self.max_length]
            mask = x["attention_mask"][:self.max_length]
            lab = x["labels"][:self.max_length]

            pad_len = self.max_length - len(ids)

            input_ids.append(ids + [pad_id] * pad_len)
            attention_mask.append(mask + [0] * pad_len)
            labels.append(lab + [self.label_pad_token_id] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class StepProgressTrainer(Trainer):
    """
    Trainer with cleaner logging for IterableDataset.

    HuggingFace Trainer often prints epoch=0.0 for IterableDataset because
    the dataset has no reliable __len__. For long streaming training, step
    and max_steps are more meaningful than epoch.
    """
    def log(self, logs, start_time=None):
        """Log. Inputs: logs, start_time."""
        logs = dict(logs)

        # Remove misleading epoch for streaming / iterable datasets.
        logs.pop("epoch", None)

        step = int(self.state.global_step)
        max_steps = int(getattr(self.args, "max_steps", 0) or 0)

        logs["step"] = step

        if max_steps > 0:
            logs["max_steps"] = max_steps
            logs["progress_pct"] = round(100.0 * step / max_steps, 4)

        # Keep log_history compatible with Trainer.
        output = dict(logs)
        output["step"] = step
        self.state.log_history.append(output)

        self.control = self.callback_handler.on_log(
            self.args,
            self.state,
            self.control,
            logs,
        )



def parse_args():
    """Parse and validate the command-line options for this workflow."""
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workdir",
        type=str,
        default=DEFAULT_WORKDIR,
    )

    parser.add_argument(
        "--data_file",
        type=str,
        default=f"{DEFAULT_WORKDIR}/data/train.jsonl",
    )

    parser.add_argument(
        "--base_model",
        type=str,
        default=DEFAULT_BASE_MODEL,
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default=f"{DEFAULT_WORKDIR}/outputs/smollm2-135m-facts2text-scratch-sft",
    )

    parser.add_argument("--facts_field", type=str, default="facts")
    parser.add_argument("--text_field", type=str, default="text")
    parser.add_argument(
        "--prefix_mode", choices=("semantic", "random"), default="semantic",
        help="Use factual triples, or replace their token IDs with an equal-length random prefix.",
    )
    parser.add_argument("--random_prefix_seed", type=int, default=42)

    parser.add_argument("--cutoff_len", type=int, default=2048)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--learning_rate", type=float, default=3e-4)

    parser.add_argument("--per_device_train_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)

    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_steps", type=int, default=1000)
    parser.add_argument("--save_total_limit", type=int, default=3)

    parser.add_argument("--bf16", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--max_steps", type=int, default=8000)
    parser.add_argument("--dataloader_num_workers", type=int, default=0)

    # Resume training from a HuggingFace Trainer checkpoint.
    # Use "auto" to resume from the latest checkpoint under output_dir.
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Streaming dataset resume offset.
    # -1: infer from checkpoint trainer_state.json.
    #  0: do not skip; restart data stream from beginning.
    # >0: skip this many raw stream samples before yielding.
    # Streaming resume offset.
    # "auto": infer consumed samples from checkpoint trainer_state.json.
    # "0": resume model state but restart stream from the beginning.
    # Any positive integer: skip exactly that many raw stream samples.
    # "-1" is still accepted as a backward-compatible alias for "auto".
    parser.add_argument("--skip_seen_samples", type=str, default="auto")

    # Optional line-count manifest for fast streaming resume.
    # If omitted, the dataset will look for _manifest_line_counts.json under data_file.
    parser.add_argument("--manifest_path", type=str, default=None)

    return parser.parse_args()


def resolve_resume_checkpoint(output_dir: Path, resume_from_checkpoint):
    """Resolve resume checkpoint. Inputs: output_dir, resume_from_checkpoint."""
    if resume_from_checkpoint is None:
        return None

    if resume_from_checkpoint == "auto":
        from transformers.trainer_utils import get_last_checkpoint
        return get_last_checkpoint(str(output_dir))

    return resume_from_checkpoint


def infer_skip_seen_samples(args, output_dir: Path, resume_ckpt):
    """
    Resolve streaming resume offset.

    args.skip_seen_samples supports:
      - "auto": infer consumed samples from checkpoint trainer_state.json
      - "infer": same as "auto"
      - "-1": backward-compatible alias for "auto"
      - "0": resume model state but restart the data stream
      - positive integer string: manually skip exactly N raw stream samples

    Auto formula:
      global_step * per_device_train_batch_size * gradient_accumulation_steps * world_size
    """
    raw_offset = str(args.skip_seen_samples).strip().lower()

    if raw_offset in {"auto", "infer", "-1"}:
        if not resume_ckpt:
            print("[WARN] skip_seen_samples=auto but no checkpoint found; using 0")
            return 0

        state_path = Path(resume_ckpt) / "trainer_state.json"
        if not state_path.exists():
            print(f"[WARN] Cannot find trainer_state.json at {state_path}; using 0")
            return 0

        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)

        global_step = int(state.get("global_step", 0))
        world_size = int(os.environ.get("WORLD_SIZE", "1"))

        consumed = (
            global_step
            * int(args.per_device_train_batch_size)
            * int(args.gradient_accumulation_steps)
            * world_size
        )

        print("=" * 80)
        print(">>> Resume data offset inferred from checkpoint")
        print(f"Checkpoint              : {resume_ckpt}")
        print(f"global_step             : {global_step}")
        print(f"world_size              : {world_size}")
        print(f"per_device_batch_size   : {args.per_device_train_batch_size}")
        print(f"gradient_accum_steps    : {args.gradient_accumulation_steps}")
        print(f"skip_seen_samples       : {consumed}")
        print("=" * 80)

        return consumed

    try:
        manual_offset = int(raw_offset)
    except ValueError:
        raise ValueError(
            f"Invalid --skip_seen_samples={args.skip_seen_samples!r}. "
            'Use "auto", "-1", "0", or a non-negative integer.'
        )

    if manual_offset < 0:
        raise ValueError(
            f"Invalid --skip_seen_samples={manual_offset}. "
            'Use "auto", "-1", "0", or a non-negative integer.'
        )

    print("=" * 80)
    print(">>> Resume data offset manually specified")
    print(f"skip_seen_samples       : {manual_offset}")
    print("=" * 80)

    return manual_offset


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    args = parse_args()
    set_seed(args.seed)

    workdir = Path(args.workdir)
    data_file = Path(args.data_file)
    output_dir = Path(args.output_dir)

    cache_dir = workdir / "cache"
    os.environ.setdefault("HF_HOME", str(cache_dir / "hf_home"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(cache_dir / "datasets"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "transformers"))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    output_dir.mkdir(parents=True, exist_ok=True)

    resume_ckpt = resolve_resume_checkpoint(output_dir, args.resume_from_checkpoint)
    skip_seen_samples = infer_skip_seen_samples(args, output_dir, resume_ckpt)

    print("=" * 80)
    print("Train FCP factual reconstruction from scratch")
    print("=" * 80)
    print(f"Workdir      : {workdir}")
    print(f"Data file    : {data_file}")
    print(f"Base config  : {args.base_model}")
    print(f"Output dir   : {output_dir}")
    print(f"Facts field  : {args.facts_field}")
    print(f"Text field   : {args.text_field}")
    print(f"Prefix mode  : {args.prefix_mode}")
    if args.prefix_mode == "random":
        print(f"Random seed  : {args.random_prefix_seed}")
    print(f"Cutoff len   : {args.cutoff_len}")
    print("=" * 80)

    print(">>> Loading tokenizer and adding special tokens...")
    tokenizer = build_tokenizer(
        base_model=args.base_model,
        output_dir=output_dir,
    )

    print("Tokenizer size:", len(tokenizer))
    print("Special tokens:", tokenizer.all_special_tokens)
    print("Chat template:")
    print(tokenizer.chat_template)

    print(">>> Initializing model from scratch...")
    model = build_model_from_scratch(
        base_model=args.base_model,
        tokenizer=tokenizer,
    )

    num_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total params    : {num_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    #print(">>> Loading data...")
    #raw_data = read_jsonl(data_file)

    #raw_data = [
    #    x for x in raw_data
    #    if str(x.get(args.facts_field, "")).strip()
    #    and str(x.get(args.text_field, "")).strip()
    #]

    #print(f"Training examples: {len(raw_data)}")
    #train_dataset = FactsToTextSFTDataset(
    #    data=raw_data,
    #    tokenizer=tokenizer,
    #    facts_field=args.facts_field,
    #    text_field=args.text_field,
    #    cutoff_len=args.cutoff_len,
    #)
    print(">>> Building streaming dataset...")

    train_dataset = StreamingFactsToTextSFTDataset(
        data_path=str(data_file),
        tokenizer=tokenizer,
        facts_field=args.facts_field,
        text_field=args.text_field,
        cutoff_len=args.cutoff_len,
        repeat=True,
        skip_seen_samples=skip_seen_samples,
        manifest_path=args.manifest_path,
        prefix_mode=args.prefix_mode,
        random_prefix_seed=args.random_prefix_seed,
    )

    #data_collator = FixedLengthSeq2SeqCollator(
    #    tokenizer=tokenizer,
    #    max_length=args.cutoff_len,
    #    label_pad_token_id=-100,
    #)
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        label_pad_token_id=-100,
        return_tensors="pt",
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),

        do_train=True,
        do_eval=False,

        num_train_epochs=args.num_train_epochs,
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
        max_steps=args.max_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        accelerator_config={"dispatch_batches": False},
        gradient_checkpointing=True,

        # We handle streaming data skipping ourselves through skip_seen_samples.
        # This avoids Trainer iterating through thousands of old batches on resume.
        ignore_data_skip=True,
    )

    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    trainer = StepProgressTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
    )

    print(">>> Start training...")

    resume_ckpt = args.resume_from_checkpoint
    if resume_ckpt == "auto":
        from transformers.trainer_utils import get_last_checkpoint
        resume_ckpt = get_last_checkpoint(str(output_dir))

    if resume_ckpt:
        print(f">>> Resuming from checkpoint: {resume_ckpt}")
        trainer.train(resume_from_checkpoint=resume_ckpt)
    else:
        print(">>> No checkpoint specified. Starting from scratch.")
        trainer.train()

    print(">>> Saving final model and tokenizer...")
    trainer.save_model(str(output_dir))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(output_dir))

    print("=" * 80)
    print("Done.")
    print(f"Saved to: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
