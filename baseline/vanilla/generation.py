"""Generate vanilla predictions from a pinned factoid QA dataset using vLLM."""
import sys
import json
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval import share


# Edit these settings and run without arguments, or supply the complete CLI instead.
CONFIG = dict(
    checkpoint=None, dataset="nq", out="results/vanilla/nq",
    window=4096,
    batch_size=32, max_new_tokens=32, temperature=0.0,
    top_p=1.0, top_k=-1, repetition_penalty=1.0, seed=42,
)


def build_prompt(row):
    """Continue the original prefix immediately after the raw evidence."""
    return row['context'] + '\n\n' + row['completion']


def generate_batch(engine, rows, budget, *, first_ten=False):
    """Encode the raw prompts, call vLLM and attach the original example IDs."""
    tokenizer = engine.tokenizer
    inputs = [share.encode_prompt(tokenizer, row, build_prompt(row), budget, engine.window)
              for row in rows]
    answers = engine.generate_rows(inputs, budget)
    for row, answer in zip(rows, answers, strict=True):
        answer['source_id'] = row['source_id']
        if first_ten:
            answer['first_10_text'] = tokenizer.decode(
                answer['generated_token_ids'][:10], skip_special_tokens=True,
                clean_up_tokenization_spaces=False)
    return answers


def generate(args, task, rows):
    """Keep one Vanilla checkpoint resident while streaming batches to predictions.jsonl."""
    if args.full_run and share.validate_prediction_resume(args, task, 'vanilla'):
        return
    with share.GenerationPipeline.from_pretrained(
            args.checkpoint, batch_size=args.batch_size, window=args.window,
            decoding=args.decoding) as engine:
        def predict(batch):
            return generate_batch(engine, batch, args.max_new_tokens, first_ten=args.full_run)

        share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Return the Vanilla CLI with the shared dataset and vLLM options."""
    return share.common_parser('vanilla')


def main(argv=None):
    """Read one benchmark release and generate Vanilla answers in dataset order."""
    argv = share.configured_argv(CONFIG, argv)
    args = share.parse_generation_args(build_generation_parser(), argv)
    if args.plan:
        print(json.dumps(dict(required_gpus=1, method='vanilla')))
        return
    public, receipt = share.load_generation_data(args)
    share.run_generation(args, argv, public, receipt, generate, settings={})


if __name__ == '__main__':
    main()
