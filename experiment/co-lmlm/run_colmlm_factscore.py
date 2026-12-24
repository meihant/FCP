"""Run the Co-LMLM 360M FActScore comparison inside the FCP inference shell."""
import argparse
import os
from pathlib import Path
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
from eval.baseline_cli import print_evidence, print_wrapped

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


def main():
    """Check local resources, preview a topic, or annotate, generate and score all 500 topics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Documents per annotation/indexing group (default 16). Decoding is sequential.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Inspect all 500 inputs without using the GPU")
    mode.add_argument("--preview", action="store_true", help="Generate the first biography without scoring")
    mode.add_argument("--prepare-only", action="store_true", help="Cache fact spans without generation")
    opts = parser.parse_args()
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
    import nltk
    nltk.data.path.append(str(EXTRA / "nltk_data"))
    if opts.preview:
        return preview(flags)
    if opts.prepare_only:
        return co.main(cached + ["--prepare-only"])
    # Free the annotator's GPU memory before loading the answer model.
    subprocess.run([sys.executable, "-u", __file__, "--prepare-only",
                    "--batch-size", str(opts.batch_size)], check=True)
    co.main(cached + ["--show-examples"])


if __name__ == "__main__":
    main()
