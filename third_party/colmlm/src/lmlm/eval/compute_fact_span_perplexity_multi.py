"""Run compute_fact_span_perplexity.py over many checkpoints in parallel across multiple GPUs.

Designed to evaluate a full training run by pointing at many checkpoints from
the same run (use ``run_name``s like ``step_500``, ``step_1000`` so a
downstream plotting script can recover the x-axis).

Reads an experiments JSON of the form::

    {
        "experiment_a": {
            "step_500":  "/path/to/checkpoint-500",
            "step_1000": "/path/to/checkpoint-1000"
        },
        "experiment_b": {
            "step_500":  "/path/to/checkpoint-500"
        }
    }

and launches one ``compute_fact_span_perplexity.py`` subprocess per
``(experiment, run)`` pair, keeping at most ``len(gpu_ids)`` jobs running
concurrently. Each subprocess is pinned to a single GPU via
``CUDA_VISIBLE_DEVICES``.

Each job writes its results JSON to ``<output_root>/<experiment>/<run>/report.json``
(via ``--output_path``) and its stdout/stderr is captured to
``<output_dir>/compute_fact_span_perplexity.log``. ``model_path`` and
``output_path`` from the base config are overridden per job.

Usage::

    PYTHONPATH=src uv run src/lmlm/eval/compute_fact_span_perplexity_multi.py \\
        --config_path src/lmlm/eval/configs/fact_span_perplexity/multi.yaml
"""
import json
import os
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import pyrallis
from loguru import logger


@dataclass
class MultiFactSpanPerplexityConfig:
    base_config_path: Path
    """Path to the base compute_fact_span_perplexity.py YAML config. Each job
    inherits all fields from this file; ``model_path`` and ``output_path`` are
    overridden per job."""

    experiments_path: Path
    """Path to a JSON file of the form
    ``{experiment_name: {run_name: checkpoint_path}}``."""

    output_root: Path
    """Root directory for outputs. Each job writes its ``report.json`` and log
    under ``<output_root>/<experiment>/<run>/``."""

    gpu_ids: list[int]
    """GPU indices to use. The number of parallel jobs equals
    ``len(gpu_ids)``."""

    skip_existing: bool = True
    """If True, skip a job whose ``<output_dir>/report.json`` already exists."""

    compute_fact_span_perplexity_script: Path = Path("src/lmlm/eval/compute_fact_span_perplexity.py")
    """Path (relative to CWD or absolute) to ``compute_fact_span_perplexity.py``."""


@dataclass
class _Job:
    experiment: str
    run_name: str
    checkpoint_path: str
    output_dir: Path
    log_path: Path
    report_path: Path

    @property
    def label(self) -> str:
        return f"{self.experiment}/{self.run_name}"


def _load_experiments(path: Path) -> dict[str, dict[str, str]]:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(
            f"Experiments JSON must be a dict at the top level, got {type(data).__name__}"
        )
    for exp_name, runs in data.items():
        if not isinstance(runs, dict):
            raise ValueError(
                f"Experiment {exp_name!r} must map to a dict of "
                f"run_name -> checkpoint_path, got {type(runs).__name__}"
            )
        if not runs:
            raise ValueError(f"Experiment {exp_name!r} has no runs")
        for run_name, ckpt in runs.items():
            if not isinstance(ckpt, str) or not ckpt:
                raise ValueError(
                    f"Checkpoint for {exp_name}/{run_name} must be a non-empty "
                    f"string, got {ckpt!r}"
                )
    return data


def _build_jobs(config: MultiFactSpanPerplexityConfig) -> list[_Job]:
    experiments = _load_experiments(config.experiments_path)
    jobs: list[_Job] = []
    for exp_name, runs in experiments.items():
        for run_name, ckpt in runs.items():
            output_dir = config.output_root / exp_name / run_name
            jobs.append(_Job(
                experiment=exp_name,
                run_name=run_name,
                checkpoint_path=ckpt,
                output_dir=output_dir,
                log_path=output_dir / "compute_fact_span_perplexity.log",
                report_path=output_dir / "report.json",
            ))
    return jobs


def _run_compute_fact_span_perplexity(
        job: _Job, gpu_id: int, config: MultiFactSpanPerplexityConfig,
) -> int:
    """Run compute_fact_span_perplexity.py for one job on one GPU. Returns the subprocess exit code."""
    job.output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = "src" + (os.pathsep + existing if existing else "")

    cmd = [
        "uv", "run", str(config.compute_fact_span_perplexity_script),
        "--config_path", str(config.base_config_path),
        "--model_path", job.checkpoint_path,
        "--output_path", str(job.report_path),
    ]

    with open(job.log_path, "w") as log_f:
        log_f.write(f"# CUDA_VISIBLE_DEVICES={gpu_id}\n")
        log_f.write(f"# CMD: {' '.join(cmd)}\n\n")
        log_f.flush()
        proc = subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)

    return proc.returncode


def _worker(
        gpu_id: int,
        job_queue: "queue.Queue[_Job]",
        config: MultiFactSpanPerplexityConfig,
        results: dict[tuple[str, str], str],
        results_lock: threading.Lock,
) -> None:
    while True:
        try:
            job = job_queue.get_nowait()
        except queue.Empty:
            return

        if config.skip_existing and job.report_path.exists():
            logger.info(f"[gpu={gpu_id}] {job.label}: SKIP (report exists)")
            with results_lock:
                results[(job.experiment, job.run_name)] = "skipped"
            continue

        logger.info(f"[gpu={gpu_id}] {job.label}: starting")
        try:
            rc = _run_compute_fact_span_perplexity(job, gpu_id, config)
        except Exception as exc:
            logger.exception(f"[gpu={gpu_id}] {job.label}: subprocess launch failed: {exc}")
            with results_lock:
                results[(job.experiment, job.run_name)] = f"launch_error: {exc}"
            continue

        if rc == 0:
            logger.info(f"[gpu={gpu_id}] {job.label}: ok  log={job.log_path}")
            status = "ok"
        else:
            logger.error(
                f"[gpu={gpu_id}] {job.label}: FAILED (rc={rc})  log={job.log_path}"
            )
            status = f"failed(rc={rc})"
        with results_lock:
            results[(job.experiment, job.run_name)] = status


@pyrallis.wrap()
def main(config: MultiFactSpanPerplexityConfig) -> None:
    if not config.base_config_path.exists():
        raise FileNotFoundError(f"base_config_path not found: {config.base_config_path}")
    if not config.experiments_path.exists():
        raise FileNotFoundError(f"experiments_path not found: {config.experiments_path}")
    if not config.compute_fact_span_perplexity_script.exists():
        raise FileNotFoundError(
            f"compute_fact_span_perplexity_script not found: "
            f"{config.compute_fact_span_perplexity_script}"
        )
    if len(config.gpu_ids) == 0:
        raise ValueError("gpu_ids must contain at least one entry")
    if len(set(config.gpu_ids)) != len(config.gpu_ids):
        raise ValueError(f"gpu_ids must be unique, got {config.gpu_ids}")

    jobs = _build_jobs(config)
    if not jobs:
        raise ValueError(f"No jobs found in {config.experiments_path}")

    logger.info(
        f"Running {len(jobs)} fact-span perplexity jobs on GPUs {config.gpu_ids} "
        f"(parallelism={len(config.gpu_ids)})"
    )
    logger.info(f"Base config: {config.base_config_path}")
    logger.info(f"Output root: {config.output_root}")

    job_queue: "queue.Queue[_Job]" = queue.Queue()
    for job in jobs:
        job_queue.put(job)

    results: dict[tuple[str, str], str] = {}
    results_lock = threading.Lock()

    threads = []
    for gpu_id in config.gpu_ids:
        t = threading.Thread(
            target=_worker,
            args=(gpu_id, job_queue, config, results, results_lock),
            name=f"gpu-{gpu_id}",
            daemon=False,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    n_ok = sum(1 for v in results.values() if v == "ok")
    n_skipped = sum(1 for v in results.values() if v == "skipped")
    n_failed = len(results) - n_ok - n_skipped

    logger.info("=" * 60)
    logger.info(f"Multi fact-span perplexity done: {n_ok} ok, {n_skipped} skipped, {n_failed} failed")
    logger.info("=" * 60)

    if n_failed > 0:
        for (exp, run), status in sorted(results.items()):
            if status not in ("ok", "skipped"):
                logger.error(f"  FAILED: {exp}/{run}: {status}")
        sys.exit(1)


if __name__ == "__main__":
    main()
