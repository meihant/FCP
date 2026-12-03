from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.share import EVALUATION_ROOT
from eval.share import MAX_ANSWER_TOKENS
from eval.share import activate_colmlm_dependency
from eval.share import generate_cached_answers
from eval.share import get_runtime_versions
from eval.share import hash_file
from eval.share import load_generation_model
from eval.share import load_prediction_batch
from eval.share import load_runtime_records
from eval.share import read_json
from eval.evaluation import rescore_predictions
from eval.share import restore_prediction
from eval.share import save_prediction_batch
from eval.evaluation import score_dataset_prediction
from eval.share import validate_prediction_resume
from eval.share import verify_cached_generation
from eval.share import write_json
from eval.share import prepare_generation_inputs
import argparse
import json
import time

class FCPPipeline:
    """Generate FCP answers with the same input and decoding policy as evaluation."""

    def __init__(self, model, tokenizer, eos_ids):
        """Retain an evaluation model and its tokenization state.

        Inputs: loaded model, tokenizer and evaluated end-of-sequence IDs.
        Outputs: an FCP pipeline ready for question records.
        """
        self.model = model
        self.tokenizer = tokenizer
        self.eos_ids = eos_ids

    @classmethod
    def from_pretrained(cls, checkpoint):
        """Load the BF16 evaluation model with its registered attention backend.

        Inputs: local checkpoint directory, downloaded separately if needed.
        Outputs: an FCP pipeline using the benchmark loader and seed.
        """
        import torch
        torch.manual_seed(42)
        model, tokenizer, eos_ids, _ = load_generation_model(checkpoint)
        return cls(model, tokenizer, eos_ids)

    def __call__(self, record, *, max_new_tokens=32, return_details=False):
        """Generate an answer from a question-guided extraction result.

        Inputs: one record with source_id/context/completion/triples and fallback
        flags, a positive answer-token budget, and an optional detail flag.
        Outputs: answer text, or the decoder result plus evaluated fallback flags.
        """
        if not isinstance(max_new_tokens, int) or not 0 < max_new_tokens < 4096:
            raise ValueError('max_new_tokens must be a positive integer below 4096')
        rows = prepare_generation_inputs('fcp', [record], self.tokenizer, budget=max_new_tokens)
        prediction = generate_cached_answers(self.model, self.tokenizer, self.eos_ids,
                                             rows, budget=max_new_tokens)[0]
        if return_details:
            return dict(**prediction, fallback_to_raw=rows[0].get('fallback_to_raw', False),
                        input_overflow_fallback=rows[0]['input_overflow_fallback'],
                        max_answer_tokens=max_new_tokens)
        return prediction['generated_text']


def generate_baseline_predictions(task):
    """Generate baseline predictions.

Inputs: task
Outputs: Return the computed result; invalid inputs raise an exception."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=['vanilla', 'fcp', 'kllm', 'raw_fact'], required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--anonymous-data', type=Path)
    a = p.parse_args()
    if validate_prediction_resume(a, task, a.method):
        return
    import torch
    torch.manual_seed(42)
    rows = load_runtime_records(task, a.data)
    anon = {}
    if a.method == 'kllm':
        if a.anonymous_data is None:
            raise ValueError('KLLM requires input-bound representations from the unified entrypoint')
        ap = a.anonymous_data
        aa = read_json(ap)
        assert [r['source_id'] for r in aa] == [r['source_id'] for r in rows]
        anon = {r['source_id']: r for r in aa}
        if a.anonymous_data:
            proof = read_json(ap.with_suffix('.READY.json'))
            assert proof['passed'] and proof['data_sha256'] == hash_file(a.data) and (proof['sha256'] == hash_file(ap))
    model, tok, eos, _ = load_generation_model(a.checkpoint)
    model.config.use_cache = True
    rows = prepare_generation_inputs(a.method, rows, tok, anon, budget=MAX_ANSWER_TOKENS)

    def decode(group):
        """Decode.

Inputs: group
Outputs: Return the computed result; invalid inputs raise an exception."""
        pp = generate_cached_answers(model, tok, eos, group, budget=MAX_ANSWER_TOKENS)
        if a.method == 'kllm':
            for r, out in zip(group, pp):
                raw = tok.decode([t for t in out['generated_token_ids'] if t not in eos], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                restored, unknown = restore_prediction(raw, anon[r['source_id']]['reverse_mapping'])
                out.update(raw_generated_text=raw, generated_text=restored, unknown_identifiers=unknown)
        return pp
    stress = sorted(rows, key=lambda r: len(r['ids']), reverse=True)[:32]
    batch = decode(stress)
    single = decode(stress[:1])
    parity = single[0]['generated_token_ids'] == batch[0]['generated_token_ids']
    diagnostic = dict(singleton_parity=parity, batch32_tokens=batch[0]['generated_token_ids'], batch1_tokens=single[0]['generated_token_ids'], source_id=stress[0]['source_id'])
    write_json(a.out / 'bf16_batch_diagnostic.json', diagnostic)
    reference = verify_cached_generation(model, tok, eos, stress)
    free, total = torch.cuda.mem_get_info()
    assert free / total >= 0.1
    write_json(a.out / 'preflight.json', dict(passed=True, batch=32, **diagnostic, fp32_cache_reference=reference, software=get_runtime_versions(), free_fraction=free / total))
    result = []
    seconds = 0.0
    for off in range(0, len(rows), 32):
        group = rows[off:off + 32]
        existing = load_prediction_batch(a.out, off, group)
        if existing:
            result += existing['predictions']
            seconds += existing['timing']['seconds']
            continue
        torch.cuda.synchronize()
        start = time.perf_counter()
        pp = decode(group)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        batch_rows = [dict(source_id=r['source_id'], match=score_dataset_prediction(task, out['generated_text'], r), fallback_to_raw=r.get('fallback_to_raw', False) if a.method == 'fcp' else False, **out) for r, out in zip(group, pp)]
        for r, item in zip(group, batch_rows):
            item['first_10_text'] = tok.decode(item['generated_token_ids'][:10], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if a.method == 'kllm':
                partial = tok.decode([t for t in item['generated_token_ids'][:10] if t not in eos], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                item['first_10_text'], _ = restore_prediction(partial, anon[r['source_id']]['reverse_mapping'])
            item['first_10_match'] = score_dataset_prediction(task, item['first_10_text'], r)
        save_prediction_batch(a.out, off, group, batch_rows, dict(seconds=elapsed))
        result += batch_rows
        seconds += elapsed
        print('EVAL', task, a.method, min(off + 32, len(rows)), len(rows), flush=True)
    dest = a.out / 'predictions.jsonl'
    dest.write_text(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in result)))
    write_json(a.out / 'completed.json', dict(passed=True, **rescore_predictions(task, result, rows), method=a.method, protocol='evidence20b_32_v1', checkpoint=str(a.checkpoint), checkpoint_config_sha256=hash_file(a.checkpoint / 'config.json'), tokenizer_sha256=hash_file(a.checkpoint / 'tokenizer.json'), input_sha256=hash_file(a.data), predictions_sha256=hash_file(dest), batch=32, dtype='bfloat16', greedy=True, use_cache=True, max_new_tokens=MAX_ANSWER_TOKENS, seconds=seconds, gpu=torch.cuda.get_device_name(), warmup_calls=2, measured_repeats=1, output_tokens=sum((len(p['generated_token_ids']) for p in result)), timing_scope='Generate including prefill; KLLM restoration included; extraction and NER excluded. Not end-to-end latency.'))
import copy
import os

def generate_colmlm_predictions(task):
    """Generate colmlm predictions.

Inputs: task
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--vendor-src', type=Path, required=True)
    p.add_argument('--annotator-model', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    a = p.parse_args()
    a.prompt_policy = 'context_completion_context_index_v1'
    if validate_prediction_resume(a, task, 'colmlm'):
        return
    assert (a.vendor_src / 'lmlm').is_dir()
    activate_colmlm_dependency(a.vendor_src)
    os.environ['COLMLM_ANNOTATOR_MODEL'] = str(a.annotator_model)
    os.environ['LIGER_KERNEL_IMPL_ROPE'] = 'nvidia-triton'
    import torch, faiss
    faiss.omp_set_num_threads(1)
    rows = load_runtime_records(task, a.data)
    from baseline.colmlm.retrieval_validation import install_retrieval_decoder
    from baseline.colmlm.retrieval_validation import verify_retrieval_generation
    from baseline.colmlm.retrieval import GOLDEN_PROMPT_POLICY
    from baseline.colmlm.retrieval import OnlineSystem
    from baseline.colmlm.retrieval import build_golden_prompts
    system = OnlineSystem(a.checkpoint)
    install_retrieval_decoder(system)
    tok = system.loaded.tokenizer
    prompts = build_golden_prompts((r['context'] for r in rows), (r['completion'] for r in rows))
    lengths = [len(tok.encode(t, add_special_tokens=True)) for t in prompts]
    assert max(lengths) <= 4096 - MAX_ANSWER_TOKENS
    chosen = sorted(range(len(rows)), key=lambda i: lengths[i], reverse=True)[:32]
    indexes, _, _ = system.prepare_indexes([rows[i]['context'] for i in chosen], [f'preflight:{i}' for i in chosen])
    sample = [prompts[i] for i in chosen]
    native_results = []
    singleton_diagnostics = []
    for row_number, prompt, index in zip(chosen, sample, indexes):
        system.native.index = index
        system.native.gen.index = index
        native = copy.deepcopy(system.native.generate(prompt))
        native_results.append(native)
        singleton = system.batched.generate([prompt], indexes=[index])[0]
        content_match = native['content_tokens'] == singleton['content_tokens']
        retrieval_match = [h['id'] for event in native['retrieved'] for h in event] == [h['id'] for h in singleton['retrieved']]
        singleton_diagnostics.append(dict(source_id=rows[row_number]['source_id'], native=native, singleton=singleton, content_match=content_match, retrieval_match=retrieval_match))
        if not (content_match and retrieval_match):
            write_json(a.out / 'native_singleton_mismatch.json', dict(source_id=rows[row_number]['source_id'], native=native, singleton=singleton, content_match=content_match, retrieval_match=retrieval_match))
    write_json(a.out / 'bf16_native_singleton_diagnostics.json', singleton_diagnostics)
    batched = system.batched.generate(sample, indexes=indexes, audit=True)
    audit = verify_retrieval_generation(system, sample, indexes, dict(system.batched.audit), native_results, batched)
    free, total = torch.cuda.mem_get_info()
    assert free / total >= 0.1
    write_json(a.out / 'preflight.json', dict(passed=True, state_audit=audit, batch=32, prompt_policy=GOLDEN_PROMPT_POLICY, singleton_parity_dtype='float32', singleton_parity=audit['fp32_native_singleton']['passed'], bf16_singleton_mismatches=sum((not (d['content_match'] and d['retrieval_match']) for d in singleton_diagnostics)), free_fraction=free / total))
    result = []
    timings = []
    for off in range(0, len(rows), 32):
        group = rows[off:off + 32]
        existing = load_prediction_batch(a.out, off, group)
        if existing:
            result += existing['predictions']
            timings.append(existing['timing'])
            continue
        pp, aa, tt = system.run([r['context'] for r in group], [r['completion'] for r in group], [task + ':' + r['source_id'] for r in group])
        batch_rows = [dict(source_id=r['source_id'], contextual=o, index_audit=x, match=score_dataset_prediction(task, o['answer'], r)) for r, o, x in zip(group, pp, aa)]
        tt = dict(n=len(group), **tt)
        save_prediction_batch(a.out, off, group, batch_rows, tt)
        result += batch_rows
        timings.append(tt)
        print('ONLINE', task, min(off + 32, len(rows)), len(rows), flush=True)
    path = a.out / 'predictions.jsonl'
    path.write_text(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in result)))
    write_json(a.out / 'timings.json', timings)
    write_json(a.out / 'completed.json', dict(passed=True, **rescore_predictions(task, result, rows), protocol='evidence20b_32_v1', method='colmlm_online', cache_rollback_policy='compact_sliding_attention_v1', checkpoint=str(a.checkpoint), checkpoint_config_sha256=hash_file(a.checkpoint / 'config.json'), tokenizer_sha256=hash_file(a.checkpoint / 'tokenizer.json'), input_sha256=hash_file(a.data), predictions_sha256=hash_file(path), batch=32, dtype='bfloat16', greedy=True, use_cache=True, max_content_tokens=MAX_ANSWER_TOKENS, index_scope='per_question_supplied_context', context_cache=False, prompt_policy=GOLDEN_PROMPT_POLICY, context_usage='generation_and_index', retrieval_policy=dict(retrieval_top_k=1, similarity_threshold=0.7, max_retrievals=None, version='top1_cosine07_unlimited_v1', fallback='native rollback and ordinary greedy generation', raw_budget='remaining 4096-token window'), seconds_per_query=sum((t['seconds'] for t in timings)) / len(rows), timing_scope='Online context annotation, encoding, index build, retrieval, fact injection and generation; resident loading and preflight excluded.'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.factoid_qa_eval.prepare_dataset import TASKS
from eval.factoid_qa_eval.prepare_dataset import add_hub_arguments
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
from eval.share import get_evaluation_code_identity
from eval.factoid_qa_eval.prepare_dataset import load_benchmark_arguments
import fcntl
import hashlib
import subprocess

def get_model_identity(path):
    """Get model identity.

Inputs: path
Outputs: Return the computed result; invalid inputs raise an exception."""
    path = Path(path).resolve()
    if not (path / 'config.json').is_file() or not list(path.glob('*.safetensors')):
        raise ValueError('Checkpoint must contain config.json and local safetensors weights')
    return dict(path=str(path), configuration={p.name: hash_file(p) for p in path.glob('*.json')}, weights={p.name: [p.stat().st_size, p.stat().st_mtime_ns] for p in path.glob('*.safetensors')})

def load_evidence_representations(args, rows, receipt, out):
    """Join input-bound method representations; never accept ID-only cached maps.

Inputs: args, rows, receipt, out
Outputs: Return the computed result; invalid inputs raise an exception."""
    if args.method not in ('fcp', 'kllm'):
        return (rows, None)
    folder = args.representations
    if folder is None:
        folder = out.parent / (out.name + '.representations')
        cmd = [sys.executable, str(EVALUATION_ROOT / 'factoid_qa_eval/prepare_dataset.py'), 'representations', '--dataset', args.dataset, '--method', args.method, '--out', str(folder)]
        for name in ('repo_id', 'repo_type', 'prefix'):
            cmd += ['--' + name.replace('_', '-'), getattr(args, name)]
        cmd += ['--revision', receipt['revision']]
        for name in ('extractor', 'chunk_tokenizer', 'ner_model', 'cache_dir'):
            value = getattr(args, name)
            if value is not None:
                cmd += ['--' + name.replace('_', '-'), str(value)]
        if args.local_files_only:
            cmd += ['--local-files-only']
        if not (folder / 'READY.json').exists():
            subprocess.run(cmd, check=True)
    proof = read_json(folder / 'READY.json')
    if proof.get('smoke') and (not args.smoke):
        raise ValueError('Smoke representations cannot serve a full run')
    if not proof['passed'] or proof['method'] != args.method or proof['dataset'] != args.dataset:
        raise ValueError('Wrong representations')
    if proof['data_sha256'] != receipt['data_sha256']:
        raise ValueError('Representations belong to other inputs')
    if args.method == 'fcp':
        expected = read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['extraction']['chunk_tokenizer_sha256']
        if proof.get('chunk_tokenizer_sha256') != expected:
            raise ValueError('FCP representations use an older chunk tokenizer; regenerate them with the current extraction policy')
        policy = read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['extraction']['merge_policy']
        if proof.get('merge_policy') != policy:
            raise ValueError('FCP representations use an older merge policy; regenerate using the current exact-duplicate merge policy')
    path = folder / 'rows.json'
    if hash_file(path) != proof['sha256']:
        raise ValueError('Representations changed')
    values = read_json(path)
    if len(values) != len({r['source_id'] for r in values}):
        raise ValueError('Duplicate representations')
    byid = {r['source_id']: r for r in values}
    selected = [byid[r['source_id']] for r in rows]
    if args.method == 'fcp':
        for row, rep in zip(rows, selected):
            for key in ('source_id', 'context', 'question', 'completion', 'target', 'answers', 'required_alias_groups'):
                if row[key] != rep[key]:
                    raise ValueError('FCP input mismatch: ' + key)
            if 'triples' not in rep:
                raise ValueError('Missing FCP triples')
        return ([dict(rep, completion_version=receipt['completion_version']) for rep in selected], None)
    return (rows, selected)

def build_generation_parser():
    """Build generation parser.

Inputs: No explicit arguments; use the configured runtime state.
Outputs: Return the computed result; invalid inputs raise an exception."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=TASKS, required=True)
    p.add_argument('--method', choices=['vanilla', 'fcp', 'kllm', 'colmlm'], required=True)
    p.add_argument('--architecture', choices=['smollm135m', 'smollm360m', 'smollm17b', 'gemma1b'], required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--vendor-src', type=Path)
    p.add_argument('--annotator-model', type=Path)
    p.add_argument('--representations', type=Path)
    p.add_argument('--extractor', type=Path)
    p.add_argument('--chunk-tokenizer', type=Path)
    p.add_argument('--ner-model')
    p.add_argument('--smoke', action='store_true', help='32 length-stratified real rows, same batch and runtime')
    add_hub_arguments(p)
    return p

def generate_benchmark_answers(argv=None):
    """Generate benchmark answers.

Inputs: argv
Outputs: No return value; apply the documented operation to the supplied state or output files."""
    args = build_generation_parser().parse_args(argv)
    if args.dataset in TASKS[6:] and args.architecture != 'smollm360m':
        raise ValueError('The registered Faithfulness protocol uses 360M only')
    if args.method == 'colmlm' and (not args.vendor_src or not args.annotator_model):
        raise ValueError('Co-LMLM requires --vendor-src and --annotator-model')
    public, receipt = load_benchmark_arguments(args, args.dataset)
    identity = dict(data=receipt, code=get_evaluation_code_identity(), checkpoint=get_model_identity(args.checkpoint), method=args.method, architecture=args.architecture, batch=32, max_answer_tokens=32, prompt_policy='context_completion_context_index_v1' if args.method == 'colmlm' else args.method)
    if args.method == 'colmlm':
        identity['annotator'] = get_model_identity(args.annotator_model)
        identity['vendor'] = {str(p.relative_to(args.vendor_src)): hash_file(p) for p in sorted(args.vendor_src.rglob('*.py'))}
    if args.representations:
        identity['representations'] = hash_file(args.representations / 'READY.json')
    for key in ('extractor', 'chunk_tokenizer', 'ner_model'):
        if getattr(args, key) is not None:
            identity[key] = str(getattr(args, key))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity_file = args.out / 'run_identity.json'
        if identity_file.exists() and read_json(identity_file) != identity:
            raise ValueError('Inputs, code or model changed: use a new output directory')
        write_json(identity_file, identity)
        if not args.smoke:
            smoke = args.out / 'smoke'
            cmd = [sys.executable, str(Path(__file__).resolve())]
            for key in ('dataset', 'method', 'architecture', 'checkpoint', 'vendor_src', 'annotator_model', 'representations', 'extractor', 'chunk_tokenizer', 'ner_model', 'repo_id', 'repo_type', 'prefix', 'cache_dir'):
                value = getattr(args, key)
                if value is not None:
                    cmd += ['--' + key.replace('_', '-'), str(value)]
            cmd += ['--revision', receipt['revision'], '--out', str(smoke), '--smoke']
            if args.local_files_only:
                cmd += ['--local-files-only']
            subprocess.run(cmd, check=True)
            before = hash_file(smoke / 'predictions.jsonl')
            subprocess.run(cmd, check=True)
            if hash_file(smoke / 'predictions.jsonl') != before:
                raise ValueError('Smoke resume changed predictions')
            gate = read_json(smoke / 'SMOKE_PASSED.json')
            if not gate['passed'] or gate['identity'] != identity:
                raise ValueError('Stale or failed GPU smoke')
        if args.smoke:
            ordered = sorted(range(len(public)), key=lambda i: len(public[i]['evidence']))
            count = min(32, len(public))
            indices = sorted({ordered[round(i * (len(ordered) - 1) / max(1, count - 1))] for i in range(count)})
            public = [public[i] for i in indices]
        data_receipt = dict(receipt, smoke=args.smoke, selected_ids=[r['id'] for r in public] if args.smoke else None)
        write_json(args.out / 'data_receipt.json', data_receipt)
        rows = build_runtime_records(public, receipt['completion_version'])
        rows, anonymous = load_evidence_representations(args, rows, receipt, args.out)
        datafile = args.out / 'runtime_input.json'
        write_json(datafile, rows)
        os.environ['EVAL_ANSWER_TOKENS'] = '32'
        forwarded = ['--checkpoint', str(args.checkpoint), '--out', str(args.out), '--data', str(datafile)]
        if args.method == 'colmlm':
            forwarded += ['--vendor-src', str(args.vendor_src), '--annotator-model', str(args.annotator_model)]
        else:
            forwarded += ['--method', args.method]
            if anonymous is not None:
                ap = args.out / 'anonymous.json'
                write_json(ap, anonymous)
                write_json(ap.with_suffix('.READY.json'), dict(passed=True, data_sha256=hash_file(datafile), sha256=hash_file(ap), labels_used=False))
                forwarded += ['--anonymous-data', str(ap)]
        sys.argv = [sys.argv[0]] + forwarded
        if args.method == 'colmlm':
            generate_colmlm_predictions(args.dataset)
        else:
            generate_baseline_predictions(args.dataset)
        command = [sys.executable, str(EVALUATION_ROOT / 'evaluation.py'), str(args.out / 'predictions.jsonl'), '--output', str(args.out / 'score.json')]
        if args.smoke:
            command += ['--allow-smoke']
        if args.cache_dir:
            command += ['--cache-dir', str(args.cache_dir)]
        if args.local_files_only:
            command += ['--local-files-only']
        subprocess.run(command, check=True)
        score = read_json(args.out / 'score.json')
        done = read_json(args.out / 'completed.json')
        if score['n'] != len(rows) or not done['passed'] or score['predictions_sha256'] != done['predictions_sha256']:
            raise ValueError('Generation/scoring integrity failure')
        predictions = [json.loads(line) for line in (args.out / 'predictions.jsonl').open() if line.strip()]
        if not read_json(args.out / 'preflight.json')['passed']:
            raise ValueError('Missing runtime preflight')
        for row, prediction in zip(rows, predictions):
            if args.method == 'colmlm':
                audit = prediction['index_audit']
                generated = prediction['contextual']
                expected = hashlib.sha256((row['context'] + '\n\n' + row['completion']).encode()).hexdigest()
                if audit['generation_prompt_sha256'] != expected or audit['context_usage'] != 'generation_and_index':
                    raise ValueError('Co-LMLM prompt policy changed')
                if len(generated['content_tokens']) > 32:
                    raise ValueError('Answer budget exceeded')
                if generated['num_retrievals'] != len(generated['retrieved']):
                    raise ValueError('Retrieval audit mismatch')
                if any((hit['metadata']['question_index_id'] != audit['index_id'] for hit in generated['retrieved'])):
                    raise ValueError('Cross-question retrieval')
            elif len(prediction['generated_token_ids']) > 32:
                raise ValueError('Answer budget exceeded')
        if args.smoke:
            texts = [p['contextual']['answer'] if 'contextual' in p else p['generated_text'] for p in predictions]
            if not any((t.strip() for t in texts)):
                raise ValueError('Smoke generated only empty answers')
            write_json(args.out / 'SMOKE_PASSED.json', dict(passed=True, identity=identity, n=len(rows), predictions_sha256=score['predictions_sha256'], scope='Actual GPU annotation/representation and batch32 decoding/scoring; small subset'))
        print('COMPLETE', args.dataset, args.method, score['alias_hit_percent'], flush=True)
if __name__ == '__main__':
    generate_benchmark_answers()
