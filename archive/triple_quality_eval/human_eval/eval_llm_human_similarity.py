#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate similarity between LLM TSV annotations and human TSV annotations.

LLM annotation format:
  LLM_annotation/Qwen3-8B/0.tsv
  LLM_annotation/Qwen3-8B/1.tsv

Human annotation format:
  human_annotation/0_annotator_a.tsv
  human_annotation/0_annotator_b.tsv

Each TSV file should contain triples:
  subject relation object
or:
  id subject relation object
or with header:
  subject relation object
"""

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

from archive.triple_quality_eval.human_eval.triple_similarity_local import (
    Triple,
    VLLMJudgeClient,
    compute_llm_similarity_matrix,
    compute_bertscore_similarity_matrix,
    compute_edit_similarity_matrix,
    evaluate_from_matrix,
)


SUBJECT_NAMES = {"subject", "subj", "s"}
RELATION_NAMES = {"relation", "predicate", "rel", "p"}
OBJECT_NAMES = {"object", "obj", "o"}


def safe_f1(p: float, r: float) -> float:
    """Compute harmonic-mean F1, returning zero when precision and recall are both zero."""
    return 0.0 if p + r == 0 else 2 * p * r / (p + r)


def clean_cell(x: str) -> str:
    """Clean cell. Inputs: x."""
    return str(x).strip().strip('"').strip("'")


def normalize_header(x: str) -> str:
    """Normalize header. Inputs: x."""
    return x.strip().lower().replace(" ", "_")


def is_header(row: List[str]) -> bool:
    """Is header. Inputs: row."""
    names = {normalize_header(x) for x in row}
    return bool(names & SUBJECT_NAMES) and bool(names & OBJECT_NAMES)


def find_col(header: List[str], candidates: set) -> Optional[int]:
    """Find col. Inputs: header, candidates."""
    header = [normalize_header(x) for x in header]
    for i, h in enumerate(header):
        if h in candidates:
            return i
    return None


def load_tsv_triples(path: Path, deduplicate: bool = True) -> List[Triple]:
    """Load tsv triples. Inputs: path, deduplicate."""
    rows = []

    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            row = [x.strip() for x in row]
            if not row or all(x == "" for x in row):
                continue
            rows.append(row)

    if not rows:
        return []

    triples: List[Triple] = []

    # Case 1: has header
    if is_header(rows[0]):
        header = rows[0]
        s_col = find_col(header, SUBJECT_NAMES)
        r_col = find_col(header, RELATION_NAMES)
        o_col = find_col(header, OBJECT_NAMES)

        if s_col is None or r_col is None or o_col is None:
            raise ValueError(f"Cannot find subject/relation/object columns in {path}")

        data_rows = rows[1:]
        col_ids = (s_col, r_col, o_col)

    # Case 2: no header
    else:
        first = rows[0]

        # Format: subject relation object
        if len(first) == 3:
            col_ids = (0, 1, 2)

        # Format: id subject relation object
        elif len(first) >= 4 and re.fullmatch(r"\d+", first[0]):
            col_ids = (1, 2, 3)

        # Fallback: use first 3 columns
        elif len(first) >= 3:
            col_ids = (0, 1, 2)

        else:
            raise ValueError(f"Cannot parse TSV triple format: {path}")

        data_rows = rows

    for row in data_rows:
        if len(row) <= max(col_ids):
            continue

        s = clean_cell(row[col_ids[0]])
        r = clean_cell(row[col_ids[1]])
        o = clean_cell(row[col_ids[2]])

        if not s or not r or not o:
            continue

        triples.append((s, r, o))

    if deduplicate:
        seen = set()
        unique = []
        for t in triples:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        triples = unique

    return triples


def collect_llm_tsv_files(model_dir: Path, example_ids=None) -> Dict[int, Path]:
    """
    Collect LLM files like:
      0_pred.tsv
      1_pred.tsv
      24_pred.tsv
    """
    files = {}

    for p in sorted(model_dir.glob("*.tsv")):
        m = re.match(r"^(\d+)(?:_pred)?\.tsv$", p.name)
        if m:
            ex_id = int(m.group(1))
            if example_ids is not None and ex_id not in example_ids:
                continue
            files[int(m.group(1))] = p

    return files


def collect_human_tsv_files(human_dir: Path, annotator: str, example_ids=None) -> Dict[int, Path]:
    """
    Collect human files like:
      0_annotator_a.tsv
      0_annotator_b.tsv
      0_annotator_c.tsv
    """
    files = {}

    pattern = re.compile(rf"^(\d+)_{re.escape(annotator)}\.tsv$")

    for p in sorted(human_dir.glob("*.tsv")):
        m = pattern.match(p.name)
        if m:
            ex_id = int(m.group(1))
            if example_ids is not None and ex_id not in example_ids:
                continue
            files[int(m.group(1))] = p

    return files


def get_llm_models(llm_annotation_dir: Path, selected: List[str]) -> List[str]:
    """Get llm models. Inputs: llm_annotation_dir, selected."""
    all_models = sorted([p.name for p in llm_annotation_dir.iterdir() if p.is_dir()])

    if len(selected) == 1 and selected[0].lower() == "all":
        return all_models

    missing = [m for m in selected if m not in all_models]
    if missing:
        print(f"[WARN] Missing LLM model directories: {missing}")

    return [m for m in selected if m in all_models]


def get_human_annotators(human_annotation_dir: Path, selected: List[str]) -> List[str]:
    """Get human annotators. Inputs: human_annotation_dir, selected."""
    if len(selected) == 1 and selected[0].lower() == "all":
        names = set()

        for p in human_annotation_dir.glob("*.tsv"):
            m = re.match(r"^\d+_([^./]+)\.tsv$", p.name)
            if m:
                names.add(m.group(1))

        return sorted(names)

    return selected


def build_similarity_function(args):
    """Build similarity function. Inputs: args."""
    if args.method == "llm":
        judge = VLLMJudgeClient(
            base_url=args.vllm_base_url,
            model=args.vllm_model,
            model_path=args.vllm_model_path,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            timeout=args.vllm_timeout,
        )

        def compute(predictions: List[Triple], references: List[Triple]) -> np.ndarray:
            """Compute. Inputs: predictions, references."""
            return compute_llm_similarity_matrix(
                predictions=predictions,
                references=references,
                judge=judge,
                batch_size=args.llm_judge_batch_size,
            )

        return compute
    elif args.method == "bert":
        def compute(predictions: List[Triple], references: List[Triple]) -> np.ndarray:
            """Compute. Inputs: predictions, references."""
            return compute_bertscore_similarity_matrix(
                predictions=predictions,
                references=references,
                bert_model=args.bert_model,
                lang=args.lang,
                batch_size=args.batch_size,
                triple_text_mode=args.triple_text_mode,
            )

        return compute

    elif args.method == "edit":
        def compute(predictions: List[Triple], references: List[Triple]) -> np.ndarray:
            """Compute. Inputs: predictions, references."""
            return compute_edit_similarity_matrix(
                predictions=predictions,
                references=references,
                edit_metric=args.edit_metric,
                remove_stopwords=args.remove_stopwords,
                triple_text_mode=args.triple_text_mode,
            )

        return compute

    else:
        raise ValueError(f"Unknown method: {args.method}")


def evaluate_one_pair(
    llm_model: str,
    human_annotator: str,
    llm_files: Dict[int, Path],
    human_files: Dict[int, Path],
    compute_similarity,
    args,
) -> Dict:
    """Evaluate one pair. Inputs: llm_model, human_annotator, llm_files, human_files, compute_similarity, args."""
    common_ids = sorted(set(llm_files) & set(human_files))

    total_pred = 0
    total_ref = 0
    total_aligned_pred = 0
    total_aligned_ref = 0
    total_pred_best_score = 0.0
    total_ref_best_score = 0.0

    macro_soft_f1 = []
    macro_hard_f1 = []

    example_results = []

    for ex_id in common_ids:
        pred_triples = load_tsv_triples(
            llm_files[ex_id],
            deduplicate=not args.keep_duplicates,
        )
        ref_triples = load_tsv_triples(
            human_files[ex_id],
            deduplicate=not args.keep_duplicates,
        )

        sim_matrix = compute_similarity(pred_triples, ref_triples)

        result = evaluate_from_matrix(
            predictions=pred_triples,
            references=ref_triples,
            sim_matrix=sim_matrix,
            threshold=args.threshold,
            hide_unaligned_best_match=args.hide_unaligned_best_match,
        )

        result["example_id"] = ex_id
        result["llm_model"] = llm_model
        result["human_annotator"] = human_annotator
        result["llm_file"] = str(llm_files[ex_id])
        result["human_file"] = str(human_files[ex_id])

        example_results.append(result)

        total_pred += result["num_predictions"]
        total_ref += result["num_references"]
        total_aligned_pred += result["num_aligned_predictions"]
        total_aligned_ref += result["num_aligned_references"]

        total_pred_best_score += sum(result["prediction_best_scores"])
        total_ref_best_score += sum(result["reference_best_scores"])

        macro_soft_f1.append(result["soft_f1"])
        macro_hard_f1.append(result["hard_f1"])

    micro_soft_precision = total_pred_best_score / total_pred if total_pred > 0 else 0.0
    micro_soft_recall = total_ref_best_score / total_ref if total_ref > 0 else 0.0
    micro_soft_f1 = safe_f1(micro_soft_precision, micro_soft_recall)

    micro_hard_precision = total_aligned_pred / total_pred if total_pred > 0 else 0.0
    micro_hard_recall = total_aligned_ref / total_ref if total_ref > 0 else 0.0
    micro_hard_f1 = safe_f1(micro_hard_precision, micro_hard_recall)

    overall = {
        "llm_model": llm_model,
        "human_annotator": human_annotator,
        "method": args.method,
        "threshold": args.threshold,

        "num_common_examples": len(common_ids),
        "total_predictions": total_pred,
        "total_references": total_ref,

        "micro_soft_precision": micro_soft_precision,
        "micro_soft_recall": micro_soft_recall,
        "micro_soft_f1": micro_soft_f1,

        "micro_hard_precision": micro_hard_precision,
        "micro_hard_recall": micro_hard_recall,
        "micro_hard_f1": micro_hard_f1,

        "macro_soft_f1": float(np.mean(macro_soft_f1)) if macro_soft_f1 else 0.0,
        "macro_hard_f1": float(np.mean(macro_hard_f1)) if macro_hard_f1 else 0.0,

        "missing_in_llm": sorted(set(human_files) - set(llm_files)),
        "missing_in_human": sorted(set(llm_files) - set(human_files)),
    }

    return {
        "overall": overall,
        "examples": example_results,
    }


def save_summary_csv(rows: List[Dict], path: Path):
    """Save summary csv. Inputs: rows, path."""
    fields = [
        "llm_model",
        "human_annotator",
        "method",
        "threshold",
        "num_common_examples",
        "total_predictions",
        "total_references",
        "micro_soft_precision",
        "micro_soft_recall",
        "micro_soft_f1",
        "micro_hard_precision",
        "micro_hard_recall",
        "micro_hard_f1",
        "macro_soft_f1",
        "macro_hard_f1",
    ]

    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def print_summary(rows: List[Dict]):
    """Print summary. Inputs: rows."""
    print()
    print(f"{'LLM':35s} {'Human':10s} {'Simi_Metric':>4s} {'Soft-F1':>8s} {'Hard-F1':>8s}")
    print("-" * 75)

    for r in rows:
        print(
            f"{r['llm_model'][:35]:35s} "
            f"{r['human_annotator'][:10]:10s} "
            f"{r['method']:10s} "
            f"{r['macro_soft_f1']:8.4f} "
            f"{r['macro_hard_f1']:8.4f}"
        )


def build_arg_parser():
    """Build arg parser."""
    parser = argparse.ArgumentParser()

    parser.add_argument("--llm_annotation_dir", default="LLM_annotation")
    parser.add_argument("--human_annotation_dir", default="human_annotation")

    parser.add_argument(
        "--llm_annotation_models",
        nargs="+",
        default=["all"],
        help="LLM annotation model names, e.g. Qwen3-8B Qwen3-14B, or all.",
    )

    parser.add_argument(
        "--human_annotators",
        nargs="+",
        default=["annotator_a"],
        help="Human annotator names, e.g. annotator_a annotator_b annotator_c, or all.",
    )

    parser.add_argument("--output_dir", default="llm_human_similarity_results")
    parser.add_argument(
        "--first_n",
        type=int,
        default=None,
        help="Only evaluate the first N example ids, e.g. --first_n 10 means ids 0-9.",
    )
    parser.add_argument("--save_details", action="store_true")
    parser.add_argument("--keep_duplicates", action="store_true")

    parser.add_argument(
        "--method",
        choices=["edit", "bert", "llm"],
        default="edit",
    )

    parser.add_argument("--threshold", type=float, default=0.8)

    parser.add_argument(
        "--triple_text_mode",
        choices=["plain", "structured", "tuple"],
        default="plain",
    )

    parser.add_argument("--hide_unaligned_best_match", action="store_true")

    # edit
    parser.add_argument(
        "--edit_metric",
        choices=["levenshtein", "token_sort", "token_set", "partial"],
        default="token_set",
    )
    parser.add_argument("--remove_stopwords", action="store_true")

    # bert
    parser.add_argument("--bert_model", default="roberta-large")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--batch_size", type=int, default=32)

    # llm judge
    parser.add_argument(
        "--vllm_base_url",
        type=str,
        default="http://localhost:8008/v1/completions",
        help="vLLM OpenAI-compatible completions endpoint.",
    )

    parser.add_argument(
        "--vllm_model",
        type=str,
        default="qwen3-8b-judge",
        help="Served model name of the vLLM judge.",
    )
    parser.add_argument(
        "--vllm_model_path",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Local judge model path. Used for tokenizer/chat-template construction.",
    )

    parser.add_argument(
        "--llm_judge_batch_size",
        type=int,
        default=32,
        help="Batch size for vLLM judge prompts.",
    )

    parser.add_argument(
        "--vllm_timeout",
        type=int,
        default=600,
        help="HTTP timeout for vLLM requests.",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    return parser


def main():
    """Parse command-line arguments and execute this module's documented workflow."""
    args = build_arg_parser().parse_args()

    llm_annotation_dir = Path(args.llm_annotation_dir)
    human_annotation_dir = Path(args.human_annotation_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    llm_models = get_llm_models(llm_annotation_dir, args.llm_annotation_models)
    human_annotators = get_human_annotators(human_annotation_dir, args.human_annotators)
    selected_example_ids = None
    if args.first_n is not None:
        selected_example_ids = list(range(args.first_n))
    print("LLM annotation models:", llm_models)
    print("Human annotators:", human_annotators)
    print("Similarity method:", args.method)

    compute_similarity = build_similarity_function(args)

    summary_rows = []

    for llm_model in llm_models:
        model_dir = llm_annotation_dir / llm_model
        llm_files = collect_llm_tsv_files(model_dir,selected_example_ids)

        print(f"\nLoaded {len(llm_files)} LLM TSV files for {llm_model}")

        for human_annotator in human_annotators:
            human_files = collect_human_tsv_files(human_annotation_dir, human_annotator,selected_example_ids)

            print(f"Comparing {llm_model} with human {human_annotator}: {len(human_files)} human TSV files")

            result = evaluate_one_pair(
                llm_model=llm_model,
                human_annotator=human_annotator,
                llm_files=llm_files,
                human_files=human_files,
                compute_similarity=compute_similarity,
                args=args,
            )

            summary_rows.append(result["overall"])

            if args.save_details:
                safe_llm = re.sub(r"[^A-Za-z0-9_.-]+", "_", llm_model)
                safe_human = re.sub(r"[^A-Za-z0-9_.-]+", "_", human_annotator)

                detail_path = output_dir / f"{safe_llm}__vs__{safe_human}.json"

                with open(detail_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)

    summary_path = output_dir / "summary.csv"
    save_summary_csv(summary_rows, summary_path)

    print_summary(summary_rows)

    print(f"\nSaved summary to: {summary_path}")

    if args.save_details:
        print(f"Saved detailed results to: {output_dir}")


if __name__ == "__main__":
    main()
