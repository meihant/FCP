#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download/cache LingProbe evaluation data.

This is the LingProbe counterpart of knowprobe/obtain_eval_data.py.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

from datasets import Dataset, DatasetDict, get_dataset_config_names, load_dataset, load_from_disk

from archive.evaluation.linguistic_competence.lingprobe.util import (
    DEFAULT_TASKS,
    TASKS,
    TaskSpec,
    clone_or_update_repo,
    has_saved_dataset,
    parse_tasks,
    read_wic_tsv_folder,
    save_json,
    task_disk_path,
    task_to_dict,
)


def load_hf_task(task: TaskSpec) -> DatasetDict:
    """Load hf task. Inputs: task."""
    if task.name == "blimp":
        raise ValueError("BLiMP has multiple configs. Use prepare_blimp().")
    print(f"[LOAD HF] {task.name}: {task.hf_dataset}/{task.hf_config}")
    if task.hf_config is None:
        ds = load_dataset(task.hf_dataset)  # type: ignore[arg-type]
    else:
        ds = load_dataset(task.hf_dataset, task.hf_config)  # type: ignore[arg-type]
    if not isinstance(ds, DatasetDict):
        ds = DatasetDict({"train": ds})
    return ds


def normalize_sts_h(ds: DatasetDict) -> DatasetDict:
    """Normalize STS-H to sentence1/sentence2/label when possible."""
    from archive.evaluation.linguistic_competence.lingprobe.util import infer_label_field, infer_pair_fields, normalize_label_value

    split_name = "train" if "train" in ds else list(ds.keys())[0]
    src = ds[split_name]
    pair_a, pair_b = infer_pair_fields(src.column_names)
    label_field = infer_label_field(src.column_names)

    def convert(ex, idx):
        """Convert. Inputs: ex, idx."""
        out = {
            "idx": int(ex.get("idx", idx)) if isinstance(ex, dict) else int(idx),
            "sentence1": ex[pair_a],
            "sentence2": ex[pair_b],
            "label": normalize_label_value(ex[label_field]),
        }
        for k in ["P1", "P2", "source", "id", "score", "sts_id"]:
            if k in ex:
                out[k] = ex[k]
        return out

    norm = src.map(convert, with_indices=True, remove_columns=list(src.column_names))
    return DatasetDict({"train": norm})



def prepare_sick_r(data_dir: Path, allow_download: bool) -> DatasetDict:
    """Download SICK from Zenodo and normalize it for SICK-R regression.

    RobZamp/sick on HuggingFace uses an old dataset loading script (sick.py).
    Recent `datasets` versions no longer execute dataset scripts, so we download
    the official SICK.zip and convert SICK.txt to a standard DatasetDict.
    """
    task_name = "sick_r"
    out_path = task_disk_path(data_dir, task_name)

    if has_saved_dataset(out_path):
        print(f"[SKIP] {task_name}: found local dataset at {out_path}")
        return load_from_disk(str(out_path))

    if not allow_download:
        raise FileNotFoundError(
            f"Dataset for {task_name} not found at {out_path}. "
            f"Run setup with --allow_download first."
        )

    urls = [
        "https://zenodo.org/records/2787612/files/SICK.zip?download=1",
        "https://zenodo.org/record/2787612/files/SICK.zip?download=1",
    ]
    raw_dir = data_dir / "external_raw" / "sick"
    raw_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / "SICK.zip"
    extract_dir = raw_dir / "extracted"
    sick_txt = extract_dir / "SICK.txt"

    if not sick_txt.exists():
        if not zip_path.exists():
            last_error = None
            for attempt in range(1, 6):
                for url in urls:
                    print(f"[DOWNLOAD] SICK-R attempt={attempt}: {url}")
                    try:
                        tmp_path = zip_path.with_suffix(".zip.tmp")
                        if tmp_path.exists():
                            tmp_path.unlink()
                        urllib.request.urlretrieve(url, tmp_path)
                        tmp_path.replace(zip_path)
                        last_error = None
                        break
                    except Exception as e:
                        last_error = e
                        print(f"[WARN] SICK-R download failed: {repr(e)}")
                if zip_path.exists():
                    break
                sleep_s = min(60, 5 * attempt)
                print(f"[WAIT] retry SICK-R download after {sleep_s}s")
                time.sleep(sleep_s)

            if not zip_path.exists():
                raise RuntimeError(
                    "Failed to download SICK.zip from Zenodo after retries. "
                    f"You can manually download it to {zip_path} and rerun setup. "
                    f"Last error: {repr(last_error)}"
                )

        if extract_dir.exists():
            shutil.rmtree(extract_dir)
        extract_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    if not sick_txt.exists():
        matches = list(extract_dir.rglob("SICK.txt"))
        if matches:
            sick_txt = matches[0]
        else:
            raise FileNotFoundError(f"Cannot find SICK.txt after extracting {zip_path}")

    split_key_to_name = {
        "TRAIN": "train",
        "TRIAL": "validation",
        "TEST": "test",
    }

    label_map = {
        "entailment": 0,
        "neutral": 1,
        "contradiction": 2,
    }

    rows_by_split: Dict[str, List[Dict[str, object]]] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    with sick_txt.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            split_key = row.get("SemEval_set", "").strip().upper()
            split = split_key_to_name.get(split_key)
            if split is None:
                continue

            label_str = row.get("entailment_label", "").strip().lower()
            rows_by_split[split].append({
                "id": row.get("pair_ID", ""),
                "sentence_A": row.get("sentence_A", ""),
                "sentence_B": row.get("sentence_B", ""),
                "label": label_map.get(label_str, -1),
                "relatedness_score": float(row.get("relatedness_score", "nan")),
                "entailment_AB": row.get("entailment_AB", ""),
                "entailment_BA": row.get("entailment_BA", ""),
                "sentence_A_original": row.get("sentence_A_original", ""),
                "sentence_B_original": row.get("sentence_B_original", ""),
                "sentence_A_dataset": row.get("sentence_A_dataset", ""),
                "sentence_B_dataset": row.get("sentence_B_dataset", ""),
            })

    ds_dict: Dict[str, Dataset] = {}
    for split, rows in rows_by_split.items():
        if not rows:
            raise ValueError(f"SICK-R split {split} is empty after parsing {sick_txt}")
        ds_dict[split] = Dataset.from_list(rows)
        print(f"[SICK-R] {split}: {len(rows)} examples")

    ds = DatasetDict(ds_dict)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_path))
    save_json(out_path / "lingprobe_task_spec.json", task_to_dict(TASKS[task_name]))
    print(f"[SAVED] {task_name}: {out_path}")
    return ds

def prepare_wic_tsv(data_dir: Path, allow_download: bool) -> DatasetDict:
    """Prepare wic tsv. Inputs: data_dir, allow_download."""
    task_name = "wic_tsv"
    out_path = task_disk_path(data_dir, task_name)
    if has_saved_dataset(out_path):
        print(f"[SKIP] {task_name}: found local dataset at {out_path}")
        return load_from_disk(str(out_path))

    repo_dir = data_dir / "external_repos" / "wic-tsv"
    clone_or_update_repo(
        "https://github.com/semantic-web-company/wic-tsv.git",
        repo_dir=repo_dir,
        allow_download=allow_download,
    )

    candidates = [repo_dir / "data" / "en", repo_dir / "data"]
    base = next((p for p in candidates if p.exists()), None)
    if base is None:
        raise FileNotFoundError(f"Cannot find WiC-TSV data folder under {repo_dir}")

    split_map = {
        "train": ["Training", "train"],
        "validation": ["Development", "dev", "validation"],
        "test": ["Test", "test"],
    }
    ds_dict: Dict[str, Dataset] = {}
    for out_split, names in split_map.items():
        split_dir = next((base / n for n in names if (base / n).exists()), None)
        if split_dir is None:
            print(f"[WARN] WiC-TSV split {out_split} not found under {base}; skip")
            continue
        rows = read_wic_tsv_folder(split_dir)
        ds_dict[out_split] = Dataset.from_list(rows)
        print(f"[WIC-TSV] {out_split}: {len(rows)} examples from {split_dir}")

    if "train" not in ds_dict or "test" not in ds_dict:
        raise ValueError(f"WiC-TSV requires at least train and test splits, got {list(ds_dict)}")

    ds = DatasetDict(ds_dict)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_path))
    save_json(out_path / "lingprobe_task_spec.json", task_to_dict(TASKS[task_name]))
    print(f"[SAVED] {task_name}: {out_path}")
    return ds


def prepare_blimp(data_dir: Path, allow_download: bool, blimp_configs: str = "all") -> None:
    """Prepare blimp. Inputs: data_dir, allow_download, blimp_configs."""
    task = TASKS["blimp"]
    out_root = task_disk_path(data_dir, "blimp")
    manifest_path = out_root / "blimp_manifest.json"
    if manifest_path.exists():
        print(f"[SKIP] blimp: found manifest at {manifest_path}")
        return
    if not allow_download:
        raise FileNotFoundError(
            f"BLiMP data not found at {out_root}. Run setup with --allow_download first."
        )

    if blimp_configs.strip().lower() == "all":
        configs = get_dataset_config_names(task.hf_dataset)  # type: ignore[arg-type]
    else:
        configs = [x.strip() for x in blimp_configs.split(",") if x.strip()]

    out_root.mkdir(parents=True, exist_ok=True)
    saved_configs: List[str] = []
    for cfg in configs:
        cfg_path = out_root / cfg
        if has_saved_dataset(cfg_path):
            saved_configs.append(cfg)
            continue
        print(f"[LOAD HF] blimp/{cfg}")
        ds = load_dataset(task.hf_dataset, cfg)  # type: ignore[arg-type]
        if not isinstance(ds, DatasetDict):
            ds = DatasetDict({"train": ds})
        ds.save_to_disk(str(cfg_path))
        saved_configs.append(cfg)
        print(f"[SAVED] blimp/{cfg}: {cfg_path}")

    save_json(manifest_path, {"task": "blimp", "configs": saved_configs, "task_spec": task_to_dict(task)})
    print(f"[SAVED] blimp manifest: {manifest_path}")


def prepare_one_task(data_dir: Path, task_name: str, allow_download: bool, blimp_configs: str = "all") -> None:
    """Prepare one task. Inputs: data_dir, task_name, allow_download, blimp_configs."""
    task = TASKS[task_name]
    if task.name == "blimp":
        prepare_blimp(data_dir, allow_download=allow_download, blimp_configs=blimp_configs)
        return
    if task.name == "wic_tsv":
        prepare_wic_tsv(data_dir, allow_download=allow_download)
        return
    if task.name == "sick_r":
        prepare_sick_r(data_dir, allow_download=allow_download)
        return

    out_path = task_disk_path(data_dir, task_name)
    if has_saved_dataset(out_path):
        print(f"[SKIP] {task_name}: found local dataset at {out_path}")
        return
    if not allow_download:
        raise FileNotFoundError(
            f"Dataset for {task_name} not found at {out_path}. Run setup with --allow_download first."
        )

    ds = load_hf_task(task)
    if task.name == "sts_h":
        ds = normalize_sts_h(ds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_to_disk(str(out_path))
    save_json(out_path / "lingprobe_task_spec.json", task_to_dict(task))
    print(f"[SAVED] {task_name}: {out_path}")


def run(args: argparse.Namespace) -> None:
    """Run. Inputs: args."""
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    task_names = parse_tasks(args.tasks)
    for task_name in task_names:
        prepare_one_task(
            data_dir=data_dir,
            task_name=task_name,
            allow_download=args.allow_download,
            blimp_configs=args.blimp_configs,
        )
    manifest = {"tasks": task_names, "task_specs": {k: task_to_dict(TASKS[k]) for k in task_names}}
    save_json(data_dir / "lingprobe_manifest.json", manifest)
    print(f"[DONE] setup: {data_dir}")


def parse_args() -> argparse.Namespace:
    """Parse and validate the command-line options for this workflow."""
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--data_dir", default="./lingprobe_data")
    p.add_argument("--allow_download", action="store_true")
    p.add_argument("--blimp_configs", default="all")
    return p.parse_args()


def main() -> None:
    """Parse command-line arguments and execute this module's documented workflow."""
    run(parse_args())


if __name__ == "__main__":
    main()
