"""Opt-in integration checks using the released checkpoints and a short corpus stream."""
import argparse
import gc
from itertools import islice
import math
from pathlib import Path
import subprocess
import sys

from eval.resources import MODEL_REVISIONS, PRETRAIN_DATASET, PRETRAIN_REVISION
from archive.evaluation.io import write_json


def check_corpus():
    """Stream three real training records and validate the co-occurrence matcher."""
    from datasets import load_dataset
    from archive.evaluation.parametric_knowledge_probing.cooccurrence import build_matcher, document_hits, normalize
    corpus = load_dataset(PRETRAIN_DATASET, revision=PRETRAIN_REVISION,
        split='train', streaming=True, token=False)
    rows = list(islice(corpus, 3))
    if len(rows) != 3 or any(set(row) != {'facts', 'text'} for row in rows):
        raise ValueError('Unexpected released corpus schema')
    words = normalize(rows[0]['text']).split()
    pairs = [{'subject': words[0], 'object': words[-1]}]
    matcher, by_subject = build_matcher(pairs)
    counts = sum(0 in document_hits(row['text'], matcher, by_subject) for row in rows)
    if counts < 1 or any(not row['facts'].strip() or not row['text'].strip() for row in rows):
        raise ValueError('Corpus or document-count smoke check failed')
    return dict(dataset=PRETRAIN_DATASET, revision=PRETRAIN_REVISION,
        streamed_records=len(rows), document_matcher_passed=True, full_corpus_scan=False)


def check_model(repo, device):
    """Compare answer NLL with masked model loss and exercise downstream prompt paths."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from eval.generation import FCPPipeline
    from archive.evaluation.nll import apply_facts_text_template, candidate_continuation, compute_conditional_token_nlls
    from archive.evaluation.parametric_knowledge_probing.rank import rank_record, validate_pools
    from archive.evaluation.context_faithfulness.evaluate import score_rows
    from archive.evaluation.context_faithfulness.calibration import calibrate
    from archive.evaluation.factoid_qa.fcp_qa_prompt import encode_context_prompt
    from archive.evaluation.linguistic_competence.lingprobe.generate_predictions import avg_logprob_sentences
    revision = MODEL_REVISIONS[repo]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision, token=False)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(repo, revision=revision,
        token=False, torch_dtype='auto', device_map=device).eval()
    prefix = apply_facts_text_template(tokenizer, 'Nineteen Eighty-Four was written by', '')
    candidates = [{'text': 'George Orwell'}, {'text': 'Aldous Huxley'}]
    answers = [candidate_continuation(prefix, item['text']) for item in candidates]
    means, totals, counts, _, _ = compute_conditional_token_nlls(model, tokenizer,
        [prefix] * len(answers), answers)
    for answer, actual, total, count in zip(answers, means, totals, counts):
        prefix_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
        answer_ids = tokenizer(answer, add_special_tokens=False)['input_ids']
        ids = torch.tensor([prefix_ids + answer_ids], device=model.device)
        labels = ids.clone()
        labels[:, :len(prefix_ids)] = -100
        # Compare identical batch shapes: BF16 kernels may differ slightly
        # between a padded candidate batch and a single-example forward pass.
        single_mean = compute_conditional_token_nlls(model, tokenizer, [prefix], [answer])[0][0]
        with torch.no_grad():
            reference = model(input_ids=ids, attention_mask=torch.ones_like(ids), labels=labels).loss.item()
        if not math.isclose(single_mean, reference, rel_tol=2e-4, abs_tol=2e-4):
            raise ValueError(f'Answer NLL differs from masked model loss: {single_mean} vs {reference}')
        if count != len(answer_ids) or not math.isclose(actual * count, total, abs_tol=1e-5):
            raise ValueError('Answer length normalization mismatch')
    fact = dict(id='smoke-rank', dataset='synthetic', relation='written_by',
        candidates=candidates, gold=candidates[0])
    validate_pools([fact])
    ranked = rank_record(fact, [{'avg_nll': value} for value in means])
    conflict = [dict(id='smoke-conflict', query_stem='Nineteen Eighty-Four was written by',
        context='Nineteen Eighty-Four was written by Aldous Huxley.',
        facts_triple='[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]Aldous Huxley[End]',
        target_true='George Orwell', target_new='Aldous Huxley')]
    context = score_rows(conflict, model, tokenizer, 'fcp', False, 2)
    no_context = score_rows(conflict, model, tokenizer, 'fcp', True, 2)
    summary, _, _ = calibrate(context)
    if not math.isfinite(summary['ece']) or no_context[0]['context_condition'] != 'absent':
        raise ValueError('Context-faithfulness smoke check failed')
    ids, truncated = encode_context_prompt(tokenizer, conflict[0]['facts_triple'],
        'Who wrote Nineteen Eighty-Four?', 512)
    if truncated or not ids:
        raise ValueError('QA evidence prompt was not retained')
    scores = avg_logprob_sentences(model, tokenizer,
        ['The author writes a book.', 'The author write a book.'], model.device, 128)
    if not all(math.isfinite(score) for score in scores):
        raise ValueError('Linguistic likelihood smoke check failed')
    eos_ids = set()
    for value in (tokenizer.eos_token_id, model.config.eos_token_id, model.generation_config.eos_token_id):
        if value is not None:
            eos_ids.update(value if isinstance(value, list) else [value])
    pipeline = FCPPipeline(model, tokenizer, eos_ids, backend='hf')
    answer = pipeline(dict(source_id='smoke', context='Nineteen Eighty-Four was written by George Orwell.',
        completion='Nineteen Eighty-Four was written by',
        triples='[Start]Nineteen Eighty-Four[Mid-SR]written_by[Mid-RO]George Orwell[End]'),
        max_new_tokens=16)
    if not isinstance(answer, str):
        raise ValueError('Generation returned an invalid type')
    result = dict(model=repo, revision=revision, answer_nll_matches_masked_loss=True,
        candidate_rank_in_range=1 <= ranked['rank'] <= 2, context_nll_and_calibration=True,
        qa_prompt=True, linguistic_likelihood=True, direct_triple_generation=True)
    del pipeline, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    """Run explicit network/GPU smoke checks without claiming paper benchmark scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(MODEL_REVISIONS), default=list(MODEL_REVISIONS))
    parser.add_argument('--device-map', default='auto')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = dict(scope='integration smoke checks; synthetic prompts, not paper benchmark results',
        corpus=check_corpus(), models=[])
    write_json(args.output, report)
    for repo in args.models:
        report['models'].append(check_model(repo, args.device_map))
        write_json(args.output, report)
        print('MODEL_SMOKE_OK', repo, flush=True)
    modules = ['archive.evaluation.parametric_knowledge_probing.rank',
        'archive.evaluation.parametric_knowledge_probing.cooccurrence',
        'archive.evaluation.context_faithfulness.evaluate',
        'archive.evaluation.factoid_qa.train_oracle_qa', 'archive.evaluation.factoid_qa.evaluate_oracle_qa',
        'archive.evaluation.factoid_qa.evaluate_oracle_zeroshot',
        'archive.evaluation.linguistic_competence.lingprobe.generate_predictions',
        'archive.evaluation.multi_hop_reasoning.classification',
        'archive.evaluation.parametric_knowledge_probing.factscore.generate']
    for module in modules:
        subprocess.run([sys.executable, '-m', module, '--help'], check=True, stdout=subprocess.DEVNULL)
    report['cli_imports'] = modules
    report['status'] = 'passed'
    write_json(args.output, report)


if __name__ == '__main__':
    main()
