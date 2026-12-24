import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.factoid_qa_eval.prepare_dataset import (
    download_benchmark_bundle, build_runtime_records
)
from eval.share import GenerationPipeline, DecodingOptions
from baseline.vanilla.generation import generate_batch
from eval.evaluation import score_dataset_prediction

MODEL = os.environ["MODEL"]
CACHE = os.environ["ROOT"] + "/cache/huggingface/hub"
NUM_EXAMPLES = 5
REPETITION_PENALTY = 1.1
if __name__ == "__main__":
    data, receipt = download_benchmark_bundle(
        task="nq",
        repo_id="meihant/AnonymousModel-mht",
        repo_type="model",
        revision="2da51724821dd5151f304547a7df79923f019c73",
        prefix="factoid_qa_benchmarks_for_base_model/releases/predeepseek-20261203",
        cache_dir=CACHE,
        local_files_only=True,
    )

    rows = build_runtime_records(
        data[:NUM_EXAMPLES], receipt["completion_version"]
    )

    decoding = DecodingOptions(
        temperature=0.0,
        repetition_penalty=REPETITION_PENALTY,
    )

    with GenerationPipeline.from_pretrained(
        MODEL,
        batch_size=5,
        window=8192,
        decoding=decoding,
    ) as engine:
        outputs = generate_batch(engine, rows, 32)
    for i, (row, out) in enumerate(zip(rows, outputs), 1):
        pred = out["generated_text"]
        score = score_dataset_prediction("squad", pred, row)

        print("=" * 80)
        print("Example:", i)
        #print("Question:", row["question"])
        print("Evidence:", row["context"])
        print("Completion:", row["completion"])
        print("Gold:", row["answers"])
        print("Prediction:", pred)
        print("Correct:", score["correct"])
