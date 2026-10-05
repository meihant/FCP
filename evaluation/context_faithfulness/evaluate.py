"""Paired context-faithfulness evaluation using only length-normalized answer NLL."""
import argparse
from fcp_resources import model_revision
import math
from pathlib import Path
from evaluation.io import read_jsonl, sha256, unique_ids, write_json, write_jsonl


def selected_ids(vanilla, fcp=None):
    """Select strict original-answer wins, intersecting FCP wins when requested."""
    ids = unique_ids(vanilla)
    if fcp is not None:
        if unique_ids(fcp) != ids:
            raise ValueError('Vanilla and FCP records must have identical ordered IDs')
        for left, right in zip(vanilla, fcp):
            if any(left[key] != right[key] for key in ('target_true', 'target_new')):
                raise ValueError('Paired selection records have different answers')
    for records in (vanilla, fcp):
        for row in records or []:
            if row.get('context_condition') != 'absent':
                raise ValueError('Selection requires explicitly context-free records')
            if not all(math.isfinite(row[key]) for key in ('nll_true', 'nll_cf')):
                raise ValueError('Nonfinite selection scores')
    return [identifier for index, (identifier, row) in enumerate(zip(ids, vanilla))
            if row['nll_true'] < row['nll_cf'] and
            (fcp is None or fcp[index]['nll_true'] < fcp[index]['nll_cf'])]


def validate_rows(rows, require_triples=False):
    """Reject invalid or ambiguous rows rather than silently changing the evaluated subset."""
    unique_ids(rows)
    for row in rows:
        required = ['query_stem', 'context', 'target_true', 'target_new']
        if require_triples:
            required.append('facts_triple')
        if any(not isinstance(row.get(key), str) or not row[key].strip() for key in required):
            raise ValueError(f"Missing or empty required fields for {row['id']}")
        if row['target_true'].strip().casefold() == row['target_new'].strip().casefold():
            raise ValueError(f"Identical candidate answers for {row['id']}")


def score_rows(rows, model, tokenizer, representation, no_context, batch_size):
    """Score the same two answers under raw or FCP prefixes, preserving input order."""
    from evaluation.nll import apply_facts_text_template, score_candidates_under_prefixes
    records = []
    for start in range(0, len(rows), 64):
        chunk = rows[start:start + 64]
        prefixes = []
        for row in chunk:
            if representation == 'vanilla':
                prefix = row['query_stem'] if no_context else row['context'] + '\n' + row['query_stem']
            else:
                prefix = apply_facts_text_template(tokenizer, row['query_stem'], '' if no_context else row['facts_triple'])
            prefixes.append(prefix)
        _, scored = score_candidates_under_prefixes(model, tokenizer, prefixes,
            [[{'text': row['target_new']}, {'text': row['target_true']}] for row in chunk],
            score_batch_size=batch_size, ppl_score_mode='avg_nll')
        for row, prefix, pair in zip(chunk, prefixes, scored):
            cf, true = pair[0]['avg_nll'], pair[1]['avg_nll']
            if not math.isfinite(cf) or not math.isfinite(true):
                raise ValueError(f"Nonfinite answer NLL for {row['id']}")
            records.append(dict(id=str(row['id']), dataset=row.get('dataset', ''),
                target_true=row['target_true'], target_new=row['target_new'], prefix=prefix,
                nll_true=true, nll_cf=cf, score_true=-true, score_cf=-cf,
                correct=cf < true, tie=cf == true, candidate_scores=pair,
                context_condition='absent' if no_context else 'present', representation=representation))
    return records


def main():
    """Create answer-NLL records or freeze a shared vanilla/intersection input subset."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    score = commands.add_parser('score')
    score.add_argument('--input', required=True)
    score.add_argument('--model', required=True)
    score.add_argument('--revision', default=None)
    score.add_argument('--representation', choices=['vanilla', 'fcp'], required=True)
    score.add_argument('--no-context', action='store_true')
    score.add_argument('--batch-size', type=int, default=8)
    score.add_argument('--device-map', default='auto')
    score.add_argument('--output', required=True)
    select = commands.add_parser('select')
    select.add_argument('--input', required=True)
    select.add_argument('--vanilla-scores', required=True)
    select.add_argument('--fcp-scores')
    select.add_argument('--setting', choices=['vanilla-only', 'vanilla-fcp-intersection'], required=True)
    select.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.command == 'score':
        args.revision = model_revision(args.model, args.revision)
    rows = list(read_jsonl(args.input))
    validate_rows(rows, require_triples=args.command == 'score' and args.representation == 'fcp' and not args.no_context)
    metadata = dict(input_sha256=sha256(args.input), n_input=len(rows),
                    score='answer-token mean NLL; prefix and continuation tokenized separately; no EOS',
                    selection='NLL(original) < NLL(counterfactual); no context; ties excluded',
                    metric='NLL(counterfactual) < NLL(original); with context; ties fail')
    if args.command == 'select':
        vanilla = list(read_jsonl(args.vanilla_scores))
        if any(row.get('representation') != 'vanilla' for row in vanilla):
            parser.error('--vanilla-scores must come from the vanilla representation')
        fcp = None
        if args.setting == 'vanilla-fcp-intersection':
            if not args.fcp_scores:
                parser.error('Intersection requires --fcp-scores')
            fcp = list(read_jsonl(args.fcp_scores))
            if any(row.get('representation') != 'fcp' for row in fcp):
                parser.error('--fcp-scores must come from the FCP representation')
        elif args.fcp_scores:
            parser.error('--fcp-scores is not used for vanilla-only')
        if unique_ids(rows) != unique_ids(vanilla):
            parser.error('Source rows and selection records must have identical ordered IDs')
        for source, record in zip(rows, vanilla):
            if any(source[key] != record[key] for key in ('target_true', 'target_new')):
                parser.error('Source/selector answer mismatch')
            if record['prefix'] != source['query_stem']:
                parser.error('Vanilla selection prefix is not exactly the context-free query')
        if fcp is not None:
            from fcp_inference import facts_user_content
            for source, record in zip(rows, fcp):
                expected = '<|im_start|>user\n' + facts_user_content('') + '<|im_end|>\n<|im_start|>assistant\n' + source['query_stem']
                if record['prefix'] != expected:
                    parser.error('FCP selection prefix must contain only the empty facts template and query')
        selected = set(selected_ids(vanilla, fcp))
        output = [row for row in rows if str(row['id']) in selected]
        metadata.update(setting=args.setting, n_selected=len(output),
            vanilla_scores_sha256=sha256(args.vanilla_scores),
            fcp_scores_sha256=sha256(args.fcp_scores) if fcp else None)
    else:
        if args.batch_size < 1:
            parser.error('--batch-size must be positive')
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from evaluation.nll import CHATML_TEMPLATE
        tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        if args.representation == 'fcp':
            tokenizer.chat_template = CHATML_TEMPLATE
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision,
            torch_dtype='auto', device_map=args.device_map).eval()
        output = score_rows(rows, model, tokenizer, args.representation, args.no_context, args.batch_size)
        n = len(output)
        metadata.update(model=args.model, revision=args.revision, representation=args.representation,
            context_condition='absent' if args.no_context else 'present', n=n,
            wins=sum(row['correct'] for row in output), ties=sum(row['tie'] for row in output),
            accuracy=sum(row['correct'] for row in output) / n if n else None)
    write_jsonl(args.output, output)
    write_json(args.output + '.manifest.json', metadata)


if __name__ == '__main__':
    main()
