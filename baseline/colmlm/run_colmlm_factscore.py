"""Run the Co-LMLM 360M FActScore comparison inside the FCP inference shell."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
from multiprocessing import get_context
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.getenv("FCP_WORK_DIR") or os.getenv("DIR") or REPO / "fcp-work").expanduser().resolve()
ROOT = WORK.parent
EXTRA = ROOT / "envs/colmlm_recovery_20261126"
VENDOR = Path(os.getenv("FCP_COLMLM_SRC") or ROOT / "dependencies/Co-LMLM/src")
ANNOTATOR = Path(os.getenv("COLMLM_ANNOTATOR_MODEL") or ROOT / "colmlm_20b/models/CoLMLM-Fact-Span-Annotator")
MODEL = WORK / "models/Co-LMLM-SmolLM2-360M-20B-8k/checkpoints/20B"
CACHE = WORK / "annotations/colmlm"
sys.path.insert(0, str(REPO))
# Keep the scorer subprocess on the same packages as FCP and Vanilla.
sys.path.extend([str(EXTRA / "packages"), str(ROOT / "envs/keen_qwen35_4b_32k_packages")])
os.environ.setdefault("FACTSCORE_CONFIG", str(WORK / "configs/factscore-npm-128.json"))
os.environ.setdefault("LMLM_PROJECT_DIR", str(ROOT / "colmlm_20b"))
os.environ.setdefault("NLTK_DATA", str(WORK / "envs/fcp_inference_py312/nltk_data"))
os.environ.pop("COLMLM_ANNOTATION_CACHE", None)
for stage in ("AFG", "AFV", "RETRIEVAL"):
    os.environ[f"FACTSCORE_{stage}_BATCH_SIZE"] = "128"

from baseline.colmlm import generation as co
from eval import share
from eval.baseline_cli import print_evidence, print_examples, print_wrapped
from eval.factscore_eval import load_topics

FLAGS = [
    "--dataset", "factscore", "--checkpoint", str(MODEL),
    "--vendor-src", str(VENDOR), "--annotator-model", str(ANNOTATOR),
    "--window", "8192", "--max-new-tokens", "128",
    "--temperature", "0.7", "--top-p", "0.9", "--top-k", "-1",
    "--repetition-penalty", "1.0", "--frequency-penalty", "0.0", "--seed", "42",
    "--local-files-only",
]


def preview(flags):
    """Run one real topic without a full dataset score or a benchmark receipt."""
    args = share.parse_generation_args(co.build_generation_parser(), flags)
    args.dataset = "factscore"
    public, _ = share.load_generation_data(args)
    row = public[0]
    args.full_run = False
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    args.out = Path(tempfile.mkdtemp(prefix="preview-colmlm-360m-", dir=WORK / "results"))
    print("Preview only |", row["topic"], "|", args.out, flush=True)
    co.generate(args, args.dataset, [row])
    pred, = share.read_json_lines(args.out / "predictions.jsonl")
    detail = pred["contextual"]
    audit = pred["index_audit"]
    assert pred["source_id"] == row["source_id"]
    assert audit["index_id"] == "factscore:" + row["source_id"]
    assert pred["generated_text"] == detail["answer"]
    assert detail["num_retrievals"] == len(detail["retrieved"])
    print_evidence(row, pred, 96)
    print_wrapped(row["completion"] + pred["generated_text"], 96, "Biography: ")
    print("Indexed spans:", audit["facts"], "| Retrievals:", detail["num_retrievals"],
          "| Failed:", detail["failed_retrievals"], "| Visible tokens:", len(detail["content_tokens"]))
    hits = iter(detail["retrieved"])
    for i, success in enumerate(detail["retrieval_success"], 1):
        if success:
            hit = next(hits)[0]
            print(f"  {i:2}. HIT   {hit['score']:.4f}  {hit['value'].strip()}")
        else:
            print(f"  {i:2}. MISS")
    if not detail["num_retrievals"]:
        print("No successful retrieval for this topic. See the indexed spans and failed attempts above.")


def configure_nltk():
    """Make the offline Co-LMLM corpora available only in workers that use them."""
    import nltk
    nltk.data.path.append(str(EXTRA / "nltk_data"))


def generate_isolated(args, task, rows):
    """Wait for the generation process and its CUDA context to exit before scoring."""
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"),
                             initializer=configure_nltk) as worker:
        worker.submit(co.generate, args, task, rows).result()
    print("Generation worker exited. Starting FActScore.", flush=True)


def score_only(out):
    """Verify a completed Co-LMLM run and score its predictions without loading the generator."""
    out = out.expanduser().resolve()
    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, source = load_topics()
        receipt = share.read_json(out / "data_receipt.json")
        done = share.read_json(out / "completed.json")
        predictions = out / "predictions.jsonl"
        if (not done["passed"] or done["method"] != "colmlm" or done["n"] != len(rows)
                or receipt.get("smoke") or any(receipt.get(k) != v for k, v in source.items())
                or share.hash_file(predictions) != done["predictions_sha256"]):
            raise ValueError("Expected a complete Co-LMLM run with matching FActScore data and predictions")
        result = out / "score.json"
        if not result.exists():
            subprocess.run([sys.executable, "-u", str(REPO / "eval/evaluation.py"), str(predictions),
                            "--dataset", "factscore", "--output", str(result), "--local-files-only"],
                           check=True)
        score = share.read_json(result)
        if (score["predictions_sha256"] != done["predictions_sha256"] or score["data"] != receipt
                or score["n"] != len(rows) or len(score["decisions"]) != len(rows)):
            raise ValueError("FActScore results do not match the completed run")
        print("FActScore (%)", score["factscore_percent"], "N", score["n"])
        print_examples("factscore", out, rows)


def main():
    """Check local resources, preview a topic, or annotate, generate and score all 500 topics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Documents per annotation/indexing group (default 16). Decoding is sequential.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Inspect all 500 inputs without using the GPU")
    mode.add_argument("--preview", action="store_true", help="Generate the first biography without scoring")
    mode.add_argument("--prepare-only", action="store_true", help="Cache fact spans without generation")
    mode.add_argument("--score-only", type=Path, metavar="RUN_DIR",
                      help="Score existing predictions or display their saved score and first example")
    opts = parser.parse_args()
    if opts.score_only is not None:
        return score_only(opts.score_only)
    if opts.batch_size < 1:
        parser.error("--batch-size must be positive")
    flags = FLAGS + ["--batch-size", str(opts.batch_size)]
    for p in (VENDOR / "lmlm/generate.py", VENDOR / "common.py"):
        if not p.is_file():
            raise FileNotFoundError(p)
    for p in (MODEL, ANNOTATOR):
        share.get_model_identity(p)
    cached = flags + ["--annotation-cache", str(CACHE)]
    if opts.plan:
        return co.main(cached + ["--plan"])
    if opts.preview or opts.prepare_only:
        configure_nltk()
    if opts.preview:
        return preview(flags)
    if opts.prepare_only:
        return co.main(cached + ["--prepare-only"])
    # Free the annotator's GPU memory before loading the answer model.
    subprocess.run([sys.executable, "-u", __file__, "--prepare-only",
                    "--batch-size", str(opts.batch_size)], check=True)
    try:
        co.main(cached + ["--show-examples"], predictor=generate_isolated)
    except subprocess.CalledProcessError as error:
        if Path(error.cmd[1]).name == "evaluation.py":
            out = Path(error.cmd[2]).parent
            print("Resume scoring with", shlex.join([sys.executable, __file__, "--score-only", str(out)]),
                  file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
