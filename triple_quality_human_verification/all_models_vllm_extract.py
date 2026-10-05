#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import csv
import json
import argparse
import asyncio
from pathlib import Path
from typing import List, Tuple

import torch

from triples_extraction_pipeline.text2fact_high_recall import LocalGenerator, VLLMBatchGenerator
from triples_extraction_pipeline.find_triple_block import find_last_clean_triple_block
# from find_triple_bloc import find_last_clean_triple_block


Triple = Tuple[str, str, str]


TRIPLE_LINE_RE = re.compile(
    r"^\s*\[Start\](.*?)\[Mid-SR\](.*?)\[Mid-RO\](.*?)\[End\]\s*$"
)


def read_text(path: Path) -> str:
    """Read and strip a UTF-8 source document."""
    return path.read_text(encoding="utf-8").strip()


def safe_model_name(model_path: str) -> str:
    """Convert a model identifier to a filesystem-safe output directory name."""
    name = model_path.rstrip("/").split("/")[-1]
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name)


def get_txt_files(input_dir: Path) -> List[Path]:
    """List input text files in deterministic numeric-document order."""
    return sorted(
        input_dir.glob("*.txt"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )


def normalize_field(x: str) -> str:
    """Normalize field. Inputs: x."""
    x = str(x).strip()
    x = x.replace("\t", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", x)


def dedup(triples: List[Triple]) -> List[Triple]:
    """Normalize triple fields and remove case-insensitive duplicate triples."""
    seen = set()
    out = []

    for s, r, o in triples:
        s, r, o = normalize_field(s), normalize_field(r), normalize_field(o)

        if not s or not r or not o:
            continue

        key = (s.lower(), r.lower(), o.lower())
        if key not in seen:
            seen.add(key)
            out.append((s, r, o))

    return out


def parse_triples_with_existing_finder(text: str) -> List[Triple]:
    """
    Use existing find_last_clean_triple_block() to locate the last clean
    [Start]...[Mid-SR]...[Mid-RO]...[End] block, then parse each line.
    """
    if not text:
        return []

    result = find_last_clean_triple_block(text)
    if result is None:
        return []

    start, end = result
    block = text[start:end]

    triples = []
    for line in block.splitlines():
        m = TRIPLE_LINE_RE.match(line)
        if not m:
            continue
        triples.append((m.group(1), m.group(2), m.group(3)))

    return dedup(triples)


def write_tsv(path: Path, triples: List[Triple]):
    """Write triples as a tab-separated table with a subject/relation/object header."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["subject", "relation", "object"])
        writer.writerows(triples)


def write_raw(path: Path, result: dict):
    """Persist the raw model response and extraction metadata as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_model_list(args) -> List[str]:
    """Combine CLI and file model lists, preserving order and rejecting empty lists."""
    models = []

    if args.models:
        models.extend(args.models)

    if args.model_list_file:
        for line in Path(args.model_list_file).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                models.append(line)

    # deduplicate while preserving order
    seen = set()
    out = []
    for m in models:
        if m not in seen:
            seen.add(m)
            out.append(m)

    if not out:
        raise ValueError("No models provided. Use --models or --model_list_file.")

    return out


def extract_triples_from_result(result: dict) -> List[Triple]:
    """
    Prefer parsed knowledge_triples from text2fact_high_recall.py.
    If error occurs, fallback to raw LLM_output.
    """
    if "knowledge_triples" in result:
        triples = parse_triples_with_existing_finder(result.get("knowledge_triples", ""))
        if triples:
            return triples

    if "LLM_output" in result:
        triples = parse_triples_with_existing_finder(result.get("LLM_output", ""))
        if triples:
            return triples

    return []


def run_local_for_one_model(model_path: str, txt_files: List[Path], output_dir: Path, args):
    """Run local for one model. Inputs: model_path, txt_files, output_dir, args."""
    model_name = safe_model_name(model_path)
    model_out = output_dir / model_name
    raw_out = model_out / "raw_results"

    print("=" * 80)
    print(f"Loading local model: {model_path}")
    print(f"Output dir: {model_out}")
    print("=" * 80)

    generator = LocalGenerator(model_path=model_path, think=args.think)

    for txt_path in txt_files:
        doc_id = txt_path.stem
        out_tsv = model_out / f"{doc_id}_pred.tsv"
        out_raw = raw_out / f"{doc_id}_raw.json"

        if out_tsv.exists() and not args.overwrite:
            print(f"[skip] {out_tsv}")
            continue

        print(f"[generate] model={model_name} doc={doc_id} file={txt_path.name}")

        text = read_text(txt_path)
        result = generator(text)

        write_raw(out_raw, result)

        if "error" in result:
            print(f"  error: {result['error']}")

        triples = extract_triples_from_result(result)
        write_tsv(out_tsv, triples)

        print(f"  triples: {len(triples)}")
        print(f"  saved: {out_tsv}")

    del generator

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


async def run_vllm_for_one_model(model_path: str, txt_files: List[Path], output_dir: Path, args):
    """Run vllm for one model. Inputs: model_path, txt_files, output_dir, args."""
    model_name = safe_model_name(model_path)
    model_out = output_dir / model_name
    raw_out = model_out / "raw_results"

    print("=" * 80)
    print(f"Using vLLM model: {model_path}")
    print(f"API URL: {args.api_url}")
    print(f"Output dir: {model_out}")
    print("=" * 80)

    generator = VLLMBatchGenerator(
        base_url=args.api_url,
        model_name=model_path,
        think=args.think,
    )

    pending_files = []
    pending_texts = []

    for txt_path in txt_files:
        doc_id = txt_path.stem
        out_tsv = model_out / f"{doc_id}_pred.tsv"

        if out_tsv.exists() and not args.overwrite:
            print(f"[skip] {out_tsv}")
            continue

        pending_files.append(txt_path)
        pending_texts.append(read_text(txt_path))

    if not pending_texts:
        print("No pending files.")
        return

    print(f"[batch generate] {len(pending_texts)} documents")
    results = await generator(pending_texts)

    for txt_path, result in zip(pending_files, results):
        doc_id = txt_path.stem
        out_tsv = model_out / f"{doc_id}_pred.tsv"
        out_raw = raw_out / f"{doc_id}_raw.json"

        write_raw(out_raw, result)

        if "error" in result:
            print(f"[error] doc={doc_id}: {result['error']}")

        triples = extract_triples_from_result(result)
        write_tsv(out_tsv, triples)

        print(f"[saved] doc={doc_id} triples={len(triples)} path={out_tsv}")


def build_arg_parser():
    """Build arg parser."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", choices=["local", "vllm_batch"], default="local")
    parser.add_argument("--input_dir", type=str, default=".")
    parser.add_argument("--output_dir", type=str, default="pred_outputs")

    parser.add_argument("--models", type=str, nargs="*", default=None)
    parser.add_argument("--model_list_file", type=str, default=None)

    parser.add_argument("--api_url", type=str, default=os.getenv("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    return parser


async def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    args = build_arg_parser().parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    txt_files = get_txt_files(input_dir)
    models = parse_model_list(args)

    print(f"Input dir: {input_dir}")
    print(f"Found txt files: {len(txt_files)}")
    for p in txt_files:
        print(f"  - {p.name}")

    print(f"Models: {len(models)}")
    for m in models:
        print(f"  - {m}")

    for model_path in models:
        if args.mode == "local":
            run_local_for_one_model(model_path, txt_files, output_dir, args)
        else:
            await run_vllm_for_one_model(model_path, txt_files, output_dir, args)


if __name__ == "__main__":
    asyncio.run(main())
