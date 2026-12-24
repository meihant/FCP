"""Generate and score KLLM answers using anonymized evidence and completions."""
import os
import re
import subprocess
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

    # Set NER_MODEL to a Flair checkpoint or reuse existing per-dataset KLLM maps.
    ner_model=os.getenv("NER_MODEL"),
    representations=os.getenv("KLLM_REPRESENTATIONS"),  # A READY.json folder or a shared cache root.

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


KID = re.compile('<KID_[A-Z0-9]+>')
ENTITY = re.compile('(?:<[A-Z_]+>\\s*)?(<KID_[A-Z0-9]+>)')

def anonymize_inputs(context, query, audit):
    """Replace NER spans and record the first observed name for each ID."""
    bundle = context + '\n\n' + query
    query_start = len(context) + 2
    spans, mapping, previous_end, crossing = ([], {}, 0, 0)
    for item in sorted(audit, key=lambda s: s['start']):
        start, end = (item['start'], item['end'])
        if not previous_end <= start < end <= len(bundle) or bundle[start:end] != item['surface']:
            raise ValueError('Invalid NER offsets/surface')
        previous_end = end
        if not (end <= len(context) or start >= query_start):
            crossing += 1
            continue
        spans.append(item)
        name = item['placeholder']
        if name not in mapping:
            mapping[name] = dict(placeholder=name, surface=item['surface'], field='context' if end <= len(context) else 'query', observed_surfaces=[])
        if item['surface'] not in mapping[name]['observed_surfaces']:
            mapping[name]['observed_surfaces'].append(item['surface'])

    def render(text, offset):
        """Replace spans inside one field while preserving all other characters."""
        parts, cursor = ([], 0)
        for s in spans:
            if offset <= s['start'] < s['end'] <= offset + len(text):
                start, end = (s['start'] - offset, s['end'] - offset)
                parts.extend((text[cursor:start], s['placeholder']))
                cursor = end
        return ''.join(parts) + text[cursor:]
    return dict(context=render(context, 0), query=render(query, query_start), reverse_mapping=list(mapping.values()), crossing_spans_skipped=crossing)

def restore_prediction(prediction, mapping):
    """Restore unambiguous names without consulting the gold answers."""
    typed, bare = ({}, {})
    for entry in mapping:
        typed.setdefault(entry['placeholder'], entry['surface'])
        for kid in KID.findall(entry['placeholder']):
            bare.setdefault(kid, []).append(entry['surface'])
    unknown = []

    def replace(match):
        """Leave ambiguous and missing IDs visible for inspection."""
        full, kid = (match.group(), match.group(1))
        canonical = ' '.join(full.split())
        if canonical in typed:
            return typed[canonical]
        surfaces = bare.get(kid, [])
        if surfaces and len({s.casefold() for s in surfaces}) == 1:
            return surfaces[0]
        unknown.append(kid)
        return full
    return (ENTITY.sub(replace, prediction), unknown)


def representation_folder(root, dataset):
    """Locate a direct, per-dataset or benchmark cache before shared integrity checks."""
    root = root.expanduser()
    for folder in (root, root / dataset / 'kllm', root / f'{dataset}.representations', root / dataset):
        if (folder / 'READY.json').is_file():
            return folder
    raise FileNotFoundError(f'No KLLM READY.json for {dataset} under {root}')


def prepare_anonymous_rows(args, rows, receipt):
    """Run the repository's NER preparation once or use an existing input-bound result."""
    folder = args.representations
    if folder is None:
        folder = args.out.with_name(args.out.name + '.representations')
        if not (folder / 'READY.json').exists():
            command = [
                sys.executable, str(share.EVALUATION_ROOT / 'factoid_qa_eval/prepare_dataset.py'),
                'representations', '--method', 'kllm', '--dataset', args.dataset,
                '--out', str(folder), '--ner-model', args.ner_model,
                '--repo-id', args.repo_id, '--repo-type', args.repo_type,
                '--prefix', args.prefix, '--revision', receipt['revision'],
            ]
            if args.cache_dir:
                command += ['--cache-dir', str(args.cache_dir)]
            if args.local_files_only:
                command.append('--local-files-only')
            subprocess.run(command, check=True)

    proof = share.representation_receipt(folder, args, receipt)
    recorded = proof.get('identity', {}).get('ner_model')
    if args.ner_model and recorded and recorded != args.ner_model:
        raise ValueError('KLLM representations were built with a different NER model')
    index = share.representation_index(folder, proof)
    selected = [index[row['source_id']] for row in rows]
    args.anonymous = {item['source_id']: item for item in selected}
    if args.full_run:
        share.write_json(args.out / 'anonymous.json', selected)
        args.resume_settings['anonymous_data'] = share.hash_file(args.out / 'anonymous.json')
    return rows


def build_prompt(anonymous):
    """Use both anonymized fields, preserving their original separator."""
    return anonymous['context'] + '\n\n' + anonymous['query']


def generate_batch(engine, rows, budget, *, anonymous, **_):
    """Decode anonymized prompts, then restore each answer with its own reverse map."""
    tokenizer = engine.tokenizer
    mapped = [anonymous[row['source_id']] for row in rows]
    inputs = [share.encode_prompt(tokenizer, row, build_prompt(item), budget, engine.window)
              for row, item in zip(rows, mapped, strict=True)]
    answers = engine.generate_rows(inputs, budget)

    for row, item, answer in zip(rows, mapped, answers, strict=True):
        # KID markers are special tokens. Drop only EOS before restoring the names.
        ids = [token for token in answer['generated_token_ids'] if token not in engine.eos_ids]
        raw = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        text, unknown = restore_prediction(raw, item['reverse_mapping'])
        answer.update(source_id=row['source_id'], raw_generated_text=raw,
                      generated_text=text, unknown_identifiers=unknown)
    return answers


def generate(args, task, rows):
    """Keep one KLLM checkpoint resident while writing restored answers."""
    if args.full_run and share.validate_prediction_resume(args, task, 'kllm'):
        return
    with share.GenerationPipeline.from_pretrained(
        args.checkpoint, batch_size=args.batch_size, window=args.window, decoding=args.decoding
    ) as engine:
        predict = partial(generate_batch, engine, budget=args.max_new_tokens, anonymous=args.anonymous)
        share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Accept a Flair model or precomputed KLLM maps alongside the shared generation options."""
    parser = build_parser('kllm', CONFIG)
    parser.add_argument('--ner-model', default=CONFIG['ner_model'] or None)
    parser.add_argument('--representations', type=Path, default=CONFIG['representations'] or None)
    return parser


def main(argv=None):
    """Run a batch or anonymize, generate and restore answers for one dataset."""
    parser = build_generation_parser()
    args = share.parse_generation_args(parser, argv)
    if not args.plan and not (args.ner_model or args.representations):
        parser.error('Set NER_MODEL or KLLM_REPRESENTATIONS, or pass --ner-model or --representations.')
    if dispatch_batch(parser, args, CONFIG):
        return

    if args.representations:
        args.representations = representation_folder(args.representations, args.dataset)
    public, receipt = share.load_generation_data(args)
    share.run_generation(args, argv, public, receipt, generate,
                         settings=dict(ner_model=args.ner_model), prepare=prepare_anonymous_rows)
    if args.show_examples:
        rows = build_runtime_records(public[:3], receipt['completion_version'])
        print_examples(args.dataset, args.out, rows, anonymous=args.anonymous)


if __name__ == '__main__':
    main()
