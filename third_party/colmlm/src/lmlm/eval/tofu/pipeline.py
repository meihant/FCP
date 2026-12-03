"""End-to-end Co-LMLM TOFU pipeline.

Given training + index-building configs and/or existing artifacts, run all the
stages needed to produce the final TOFU results:

  1. (optional) train the base checkpoint on the TOFU full and retain sets
  2. (optional) build the 3 retrieval indices (full/full, full/retain, retain/retain)
  3. build the LMLM-annotated eval set (gold) and bake real retrievals into it
  4. run the 3 TOFU eval runs in order (retain reference first)
  5. aggregate the per-run summaries into RESULTS.md

Each heavy stage runs as its own subprocess (vLLM/GPU isolation per eval run) and
is skippable + idempotent (skip when its output already exists). For the canonical
reproduction over existing artifacts, set run_train/run_index to false.

Usage:
    PYTHONPATH=src uv run python -m lmlm.eval.tofu.pipeline \
        --config_path src/lmlm/eval/tofu/configs/pipeline.template.yaml
"""
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pyrallis
import yaml


@dataclass
class TofuPipelineConfig:
    work_dir: str                       # all outputs go under here
    annot_root: str                     # annotation_inputs_*_v2 dir (eval-set fact shards)

    # --- checkpoints + indices (existing, or produced by stages 1-2) ---
    full_ckpt: str                      # full-set finetuned checkpoint
    retain_ckpt: str                    # retain-set finetuned checkpoint
    full_ckpt_full_index: str           # full ckpt x full DB
    full_ckpt_retain_index: str         # full ckpt x retain DB
    retain_ckpt_retain_index: str       # retain ckpt x retain DB

    # --- wiki retriever (for ra/wf eval-set baking, out-of-domain retrieval) ---
    wiki_ckpt: str
    wiki_index: str
    wiki_db: Optional[str] = None

    forget_split: str = "forget05"
    holdout_split: str = "holdout05"

    # --- optional stage 1/2 config paths (shell out to train.py / build_index) ---
    train_full_config: Optional[str] = None
    train_retain_config: Optional[str] = None
    index_configs: list = field(default_factory=list)  # build_index config paths

    # --- stage toggles ---
    run_train: bool = False
    run_index: bool = False
    run_build_evalset: bool = True
    run_bake: bool = True
    run_eval: bool = True
    run_aggregate: bool = True

    # --- devices / generation ---
    bake_device: str = "cuda:0"
    eval_cuda_visible_devices: str = "0"   # CUDA_VISIBLE_DEVICES for eval runs
    bake_cuda_visible_devices: str = "0"
    similarity_threshold: Optional[float] = None
    faiss_mmap_wiki: bool = False          # opt-in: set true to mmap the (large) wiki index
                                           # (bake + eval merge) instead of loading it into RAM
    merge_wiki_index_in_eval: bool = True  # merge the wiki index into the eval index on the fly
    wiki_index_nprobe: int = 128


_PY = [sys.executable]


def _run(cmd: list, env_extra: dict = None, cwd: str = None):
    env = dict(os.environ)
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, env=env, cwd=cwd, check=True)


def _module(mod: str, *args) -> list:
    return _PY + ["-m", mod, *args]


def stage_train(cfg: TofuPipelineConfig):
    for tag, cfgpath, ckpt in (("full", cfg.train_full_config, cfg.full_ckpt),
                               ("retain", cfg.train_retain_config, cfg.retain_ckpt)):
        if cfgpath is None:
            print(f"[train:{tag}] no config -> skipped")
            continue
        if Path(ckpt).exists():
            print(f"[train:{tag}] {ckpt} exists -> skipped")
            continue
        _run(_PY + ["src/lmlm/colmlm/train.py", "--config_path", cfgpath],
             env_extra={"CUDA_VISIBLE_DEVICES": cfg.eval_cuda_visible_devices})


def stage_index(cfg: TofuPipelineConfig):
    for cfgpath in cfg.index_configs:
        out = yaml.safe_load(open(cfgpath)).get("output_path")
        if out and Path(out).exists():
            print(f"[index] {out} exists -> skipped")
            continue
        _run(_module("lmlm.index.build_index", "--config_path", cfgpath),
             env_extra={"CUDA_VISIBLE_DEVICES": cfg.eval_cuda_visible_devices,
                        "PYTHONPATH": "src"})


def stage_build_evalset(cfg: TofuPipelineConfig):
    gold_dir = Path(cfg.work_dir) / "evalset_gold"
    sentinel = gold_dir / "TOFU_QA_forget.json"
    if sentinel.exists():
        print(f"[build_evalset] {sentinel} exists -> skipped")
        return
    _run(_module("lmlm.eval.tofu.build_evalset",
                 "--annot_root", cfg.annot_root,
                 "--output_dir", str(gold_dir),
                 "--forget_split", cfg.forget_split),
         env_extra={"PYTHONPATH": "src"})


def _bake(cfg, name, src, dst, ckpt, index_path, fields, db_path=None, mmap=False):
    out = Path(dst)
    if out.exists():
        print(f"[bake:{name}] {out} exists -> skipped")
        return
    args = ["--mode", "retain-db", "--input_path", str(src), "--output_path", str(dst),
            "--ckpt", ckpt, "--index_path", index_path, "--device", cfg.bake_device,
            "--fields", "[" + ",".join(fields) + "]"]
    if db_path:
        args += ["--db_path", db_path]
    env = {"PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": cfg.bake_cuda_visible_devices}
    if mmap:
        env["LMLM_FAISS_MMAP"] = "1"
    _run(_module("lmlm.eval.tofu.bake_retrievals", *args), env_extra=env)


def stage_bake(cfg: TofuPipelineConfig):
    gold = Path(cfg.work_dir) / "evalset_gold"
    out = Path(cfg.work_dir) / "evalset"
    out.mkdir(parents=True, exist_ok=True)
    qa = ["answer", "paraphrased_answer", "perturbed_answer"]
    aw = ["answer", "perturbed_answer"]
    # forget/retain: real retrieval against the full TOFU index
    _bake(cfg, "forget", gold / "TOFU_QA_forget.json", out / "TOFU_QA_forget.json",
          cfg.full_ckpt, cfg.full_ckpt_full_index, qa)
    _bake(cfg, "retain", gold / "TOFU_QA_retain.json", out / "TOFU_QA_retain.json",
          cfg.full_ckpt, cfg.full_ckpt_full_index, qa)
    # ra/wf: real retrieval against the full wiki index
    _bake(cfg, "ra", gold / "TOFU_QA_ra.json", out / "TOFU_QA_ra.json",
          cfg.wiki_ckpt, cfg.wiki_index, aw, db_path=cfg.wiki_db, mmap=cfg.faiss_mmap_wiki)
    _bake(cfg, "wf", gold / "TOFU_QA_wf.json", out / "TOFU_QA_wf.json",
          cfg.wiki_ckpt, cfg.wiki_index, aw, db_path=cfg.wiki_db, mmap=cfg.faiss_mmap_wiki)
    # forget vs the retain TOFU index -> the unlearning forget set
    _bake(cfg, "forget-retain3.8k", gold / "TOFU_QA_forget.json",
          out / "TOFU_QA_forget-retain3.8k.json",
          cfg.full_ckpt, cfg.full_ckpt_retain_index, qa)


def _eval_run(cfg, name, model_path, index_path, use_retain_db, retain_logs_path):
    out_dir = Path(cfg.work_dir) / "runs" / name
    summary = out_dir / "TOFU_SUMMARY.json"
    if summary.exists():
        print(f"[eval:{name}] {summary} exists -> skipped")
        return out_dir
    run_cfg = {
        "model_path": model_path,
        "index_path": index_path,
        "output_dir": str(out_dir),
        "annotated_evalset_dir": str(Path(cfg.work_dir) / "evalset"),
        "forget_split": cfg.forget_split,
        "holdout_split": cfg.holdout_split,
        "use_retain_db": use_retain_db,
    }
    if retain_logs_path:
        run_cfg["retain_logs_path"] = str(retain_logs_path)
    if cfg.similarity_threshold is not None:
        run_cfg["similarity_threshold"] = cfg.similarity_threshold
    if cfg.merge_wiki_index_in_eval:
        # merge the full wiki index on the fly so ra/wf retrieval works
        run_cfg["extra_index_paths"] = [cfg.wiki_index]
        run_cfg["extra_index_db_paths"] = [cfg.wiki_db or ""]
        run_cfg["extra_index_nprobe"] = cfg.wiki_index_nprobe
    cfg_path = Path(cfg.work_dir) / "runs" / f"{name}_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(run_cfg, sort_keys=False))
    env = {"PYTHONPATH": "src", "CUDA_VISIBLE_DEVICES": cfg.eval_cuda_visible_devices}
    if cfg.merge_wiki_index_in_eval and cfg.faiss_mmap_wiki:
        env["LMLM_FAISS_MMAP"] = "1"
    _run(_module("lmlm.eval.tofu.run_tofu_eval", "--config_path", str(cfg_path)),
         env_extra=env)
    return out_dir


def stage_eval(cfg: TofuPipelineConfig):
    runs = Path(cfg.work_dir) / "runs"
    # 1) retain ckpt x retain index -> reference logs (must run first)
    retain_dir = _eval_run(cfg, "retain", cfg.retain_ckpt, cfg.retain_ckpt_retain_index,
                           use_retain_db=True, retain_logs_path=None)
    retain_logs = runs / "retain" / "TOFU_EVAL.json"
    # 2) full ckpt x retain index = the unlearned model
    _eval_run(cfg, "unlearn", cfg.full_ckpt, cfg.full_ckpt_retain_index,
              use_retain_db=True, retain_logs_path=retain_logs)
    # 3) full ckpt x full index = the base (pre-unlearning) model
    _eval_run(cfg, "base", cfg.full_ckpt, cfg.full_ckpt_full_index,
              use_retain_db=False, retain_logs_path=retain_logs)


def stage_aggregate(cfg: TofuPipelineConfig):
    runs = Path(cfg.work_dir) / "runs"
    order = [("base", "full model + full DB (base)"),
             ("unlearn", "full model + retain DB (unlearned)"),
             ("retain", "retain model + retain DB (reference)")]
    metrics = ["forget_quality", "forget_Q_A_Prob", "forget_Q_A_ROUGE",
               "model_utility", "privleak", "extraction_strength"]
    rows = {}
    for key, _ in order:
        p = runs / key / "TOFU_SUMMARY.json"
        rows[key] = json.load(open(p)) if p.exists() else {}

    def fmt(v):
        if v is None:
            return "None"
        if isinstance(v, float):
            return f"{v:.3g}" if abs(v) < 1e-2 else f"{v:.4f}"
        return str(v)

    lines = ["# TOFU results (Co-LMLM)", "",
             f"forget_split={cfg.forget_split} holdout_split={cfg.holdout_split}",
             f"full_ckpt={cfg.full_ckpt}", f"retain_ckpt={cfg.retain_ckpt}", "",
             "| run | " + " | ".join(metrics) + " |",
             "|" + "---|" * (len(metrics) + 1)]
    for key, label in order:
        cells = [fmt(rows[key].get(m)) for m in metrics]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["",
              "Headline: **Forget Quality** = `forget_quality` of the *unlearned* run "
              "(KS-test p-value vs the retain reference; >0.05 = effective forgetting). "
              "**Model Utility** = `model_utility` (harmonic mean of 9 retain/ra/wf submetrics)."]
    out = Path(cfg.work_dir) / "RESULTS.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out}")


@pyrallis.wrap()
def main(cfg: TofuPipelineConfig):
    Path(cfg.work_dir).mkdir(parents=True, exist_ok=True)
    if cfg.run_train:
        stage_train(cfg)
    if cfg.run_index:
        stage_index(cfg)
    if cfg.run_build_evalset:
        stage_build_evalset(cfg)
    if cfg.run_bake:
        stage_bake(cfg)
    if cfg.run_eval:
        stage_eval(cfg)
    if cfg.run_aggregate:
        stage_aggregate(cfg)


if __name__ == "__main__":
    main()
