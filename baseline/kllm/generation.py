"""Generate kllm predictions from a pinned factoid QA dataset using vLLM."""
import sys
import json
import re
import subprocess
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval import share


# Edit these settings and run without arguments, or supply the complete CLI instead.
CONFIG = dict(
    checkpoint=None, dataset="nq", out="results/kllm/nq",
    ner_model=None, representations=None,  # Set one of these paths.
    window=4096,
    batch_size=32, max_new_tokens=32, temperature=0.0,
    top_p=1.0, top_k=-1, repetition_penalty=1.0, seed=42,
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


def generate_batch(engine, rows, budget, *, anonymous, first_ten=False):
    """Decode anonymized prompts, then restore each answer with its own reverse map."""
    tokenizer = engine.tokenizer
    mapped = [anonymous[row['source_id']] for row in rows]
    inputs = [share.encode_prompt(tokenizer, row, build_prompt(item), budget, engine.window)
              for row, item in zip(rows, mapped, strict=True)]
    answers = engine.generate_rows(inputs, budget)

    def decode(ids):
        # The KID markers are special tokens and must survive until restoration.
        return tokenizer.decode([t for t in ids if t not in engine.eos_ids],
                                skip_special_tokens=False, clean_up_tokenization_spaces=False)

    for row, item, answer in zip(rows, mapped, answers, strict=True):
        ids = answer['generated_token_ids']
        mapping = item['reverse_mapping']
        raw = decode(ids)
        text, unknown = restore_prediction(raw, mapping)
        answer.update(source_id=row['source_id'], raw_generated_text=raw,
                      generated_text=text, unknown_identifiers=unknown)
        if first_ten:
            answer['first_10_text'] = restore_prediction(decode(ids[:10]), mapping)[0]
    return answers


def generate(args, task, rows):
    """Keep one KLLM checkpoint resident while writing restored answers."""
    if args.full_run and share.validate_prediction_resume(args, task, 'kllm'):
        return
    with share.GenerationPipeline.from_pretrained(
            args.checkpoint, batch_size=args.batch_size, window=args.window,
            decoding=args.decoding) as engine:
        def predict(batch):
            return generate_batch(engine, batch, args.max_new_tokens,
                                  anonymous=args.anonymous, first_ten=args.full_run)

        share.write_predictions(args, rows, predict)


def build_generation_parser():
    """Accept precomputed maps or a local Flair NER model."""
    parser = share.common_parser('kllm')
    parser.add_argument('--ner-model')
    parser.add_argument('--representations', type=Path)
    return parser


def main(argv=None):
    """Load the benchmark, anonymize inputs and generate restored answers."""
    argv = share.configured_argv(CONFIG, argv)
    parser = build_generation_parser()
    args = share.parse_generation_args(parser, argv)
    if args.plan:
        print(json.dumps(dict(required_gpus=1, method='kllm')))
        return
    if not (args.ner_model or args.representations):
        parser.error('KLLM requires --ner-model or --representations')
    public, receipt = share.load_generation_data(args)
    share.run_generation(args, argv, public, receipt, generate,
                         settings=dict(ner_model=args.ner_model), prepare=prepare_anonymous_rows)


if __name__ == '__main__':
    main()
