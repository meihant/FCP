"""Generate and score Vanilla answers from the original evidence and completion."""
import os
import sys
from functools import partial
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval import share
from eval.baseline_cli import build_parser, dispatch_batch, print_examples
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records


CONFIG = dict(
    checkpoint=os.getenv("MODEL"),  # Set MODEL or enter a local checkpoint directory here.
    out=os.getenv("OUT"),           # Output root with one subdirectory per dataset.

    # Run in order. Set checkpoint to the models root or a standard 20B checkpoint.
    architectures=[
        # "smollm135m",
        "smollm360m",
        # "smollm17b",  # SmolLM2-1.7B
        # "gemma1b",    # Gemma-3-1B
    ],
    show_examples=False,  # Print three examples per dataset after all scores.

    # Datasets run in the order listed. Use datasets=["nq"] to run only NQ.
    datasets=[
        "nq",
        "squad",
        "triviaqa",
        "hotpotqa",
        "2wikimultihopqa",
        # "sealqa",
        # "counterfact",
        # "zsre",
        # "nq_swap",
        # "faithfulnessqa",
    ],

    window=8192,             # Maximum total tokens for the prompt and answer.
    batch_size=128,          # Number of examples per batch. Must be positive.
    max_new_tokens=32,       # Maximum tokens per answer. Must be less than window.
    temperature=0.0,         # Use 0 for greedy decoding or a positive value for sampling.
    top_p=1.0,               # Range (0, 1]. Use 1.0 for greedy decoding.
    top_k=-1,                # Use -1 to disable or a positive integer for top-k sampling.
    repetition_penalty=1.0,  # Use 1.0 to disable or a value above 1 to discourage repetition.
    frequency_penalty=0.0,   # Range [-2, 2]. Positive values penalize frequent output tokens. Zero disables the penalty.
    seed=42,                 # Random seed for generation.
    local_files_only=True,   # Use cached datasets only. Set to False to allow downloads.
)


def build_prompt(row):
    """Combine a record's raw evidence and completion into the model prompt."""
    return row['context'] + '\n\n' + row['completion']


def generate_batch(engine, rows, budget, **_):
    """Return full answers in input order, ignoring legacy shared decoder options."""
    inputs = [share.encode_prompt(engine.tokenizer, row, build_prompt(row), budget, engine.window)
              for row in rows]
    answers = engine.generate_rows(inputs, budget)
    for row, answer in zip(rows, answers, strict=True):
        answer['source_id'] = row['source_id']
    return answers


def generate(args, task, rows):
    """Resume a completed dataset or stream new batches through one vLLM engine."""
    if args.full_run and share.validate_prediction_resume(args, task, 'vanilla'):
        return
    with share.GenerationPipeline.from_pretrained(
        args.checkpoint, batch_size=args.batch_size, window=args.window, decoding=args.decoding
    ) as engine:
        predict = partial(generate_batch, engine, budget=args.max_new_tokens)
        share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Build the Vanilla CLI from the editable defaults."""
    return build_parser('vanilla', CONFIG)


def main(argv=None):
    """Run the configured batch or generate directly into a single dataset's output directory."""
    parser = build_generation_parser()
    args = share.parse_generation_args(parser, argv)
    if dispatch_batch(parser, args, CONFIG):
        return
    public, receipt = share.load_generation_data(args)
    share.run_generation(args, argv, public, receipt, generate, settings={})
    if args.show_examples:
        rows = build_runtime_records(public[:3], receipt['completion_version'])
        print_examples(args.dataset, args.out, rows)


if __name__ == '__main__':
    main()
