"""FCP evidence extraction and fact-conditional answer generation."""
from __future__ import annotations
import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.device_placement import select_cuda_device
from eval.evaluation import rescore_predictions, score_dataset_prediction
from eval.factoid_qa_eval.prepare_dataset import build_runtime_records
from train.preprocessing import build_reconstruction_prompt
from eval.share import (
    DecodingOptions, configured_argv, parse_generation_args, get_model_identity,
    GenerationPipeline, common_parser, get_runtime_versions, hash_file, hash_json,
    EVALUATION_ROOT, read_json, representation_receipt, representation_index,
    load_generation_data, prepare_generation_inputs, run_generation,
    validate_prediction_resume, write_json,
)


# Edit these settings and run without arguments, or supply the complete CLI instead.
CONFIG = dict(
    checkpoint=None, dataset="nq", out="results/fcp/nq",
    extractor=None, triple_cache=None, representations=None,  # Supply an extractor for cache misses.
    window=4096,
    batch_size=128, max_new_tokens=32, temperature=0.0,
    top_p=1.0, top_k=-1, repetition_penalty=1.0, seed=42,
)


def completion_extraction_input(row):
    """Pass only evidence, the answer prefix and routing IDs to the existing extractor."""
    if not isinstance(row.get('completion'), str) or not row['completion'].strip():
        raise ValueError('FCP extraction requires a nonempty completion')
    return {key: row[key] for key in ('source_id', 'context', 'completion',
                                      '_pipeline_position', '_pipeline_triples_reused') if key in row}


def build_prompt(row, *, force_raw=False):
    """Use the reconstruction template with triples or fall back to the whole evidence."""
    triples = row.get('triples') or ''
    if force_raw or row.get('fallback_to_raw') or not triples.strip():
        return build_reconstruction_prompt('') + row['context'] + '\n\n' + row['completion']
    return build_reconstruction_prompt(triples) + row['completion']


def prepare_inputs(rows, tokenizer, budget, window):
    """Encode FCP prompts. Retry overflowing triples with raw evidence without truncation."""
    prepared = []
    for source in rows:
        row = dict(source, input_overflow_fallback=False)
        ids = tokenizer.encode(build_prompt(row), add_special_tokens=True)
        if len(ids) > window - budget:
            row.update(fallback_to_raw=True, input_overflow_fallback=True)
            ids = tokenizer.encode(build_prompt(row, force_raw=True), add_special_tokens=True)
        if not 0 < len(ids) <= window - budget:
            raise AssertionError((row['source_id'], 'input overflow: no truncation or item dropping'))
        prepared.append(dict(row, ids=ids))
    return prepared


def load_evidence_representations(args, rows, receipt, out=None):
    """Join only completed extractions whose source and completion policy match."""
    folder = args.representations if getattr(args, 'reuse_triples', True) else None
    if folder is None:
        return rows, None
    proof = representation_receipt(folder, args, receipt)
    policy = read_json(EVALUATION_ROOT / 'factoid_qa_eval/protocol.json')['extraction']
    if proof.get('chunk_tokenizer_sha256') != policy['chunk_tokenizer_sha256']:
        raise ValueError('FCP representations use an older chunk tokenizer')
    if proof.get('extraction_cue') != 'completion':
        raise ValueError('Use a completion-guided cache or run with --extractor')
    if proof.get('merge_policy') != policy['merge_policy']:
        raise ValueError('FCP representations use an older merge policy')
    index = representation_index(folder, proof)
    selected = []
    for row in rows:
        rep = index.get(row['source_id'], row)
        for key in ('context', 'completion', 'target', 'answers', 'required_alias_groups'):
            if rep[key] != row[key]:
                raise ValueError('FCP input mismatch: ' + key)
        selected.append(dict(rep, completion_version=receipt['completion_version']))
    return selected, None


def prepare_evidence(args, rows, receipt):
    """Exclude original questions before both triple-cache lookup and extraction."""
    selected, _ = load_evidence_representations(args, rows, receipt)
    return [{key: value for key, value in row.items() if key != 'question'} for row in selected]


def _validate_answer_batch_wait(value):
    """Validate the maximum coalescing delay before any model is loaded."""
    import math
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError('answer_batch_wait_ms must be a finite nonnegative number')
    return float(value)


async def _collect_answer_batch(queue, group, batch_size, wait_ms):
    """Collect ready records until full, end-of-input, or one fixed deadline.

    Inputs: bounded queue of record groups, its first group, size cap and delay.
    Outputs: a group and end-of-input flag. A new arrival never renews the deadline;
    zero delay drains only already-ready entries. The caller splits oversized
    groups returned by legacy batch extractors before answering.
    """
    deadline = time.perf_counter() + wait_ms / 1000
    group = list(group)
    while len(group) < batch_size:
        try:
            extra = queue.get_nowait()
        except asyncio.QueueEmpty:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                break
            try:
                extra = await asyncio.wait_for(queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                break
        if extra is None:
            return group, True
        group.extend(extra)
    return group, False


class FCPPipeline(GenerationPipeline):
    """Generate FCP answers through one interface, using vLLM by default."""

    def __init__(self, model, tokenizer, eos_ids, *, backend='vllm', async_mode=False,
                 batch_size=128, extractor=None, extraction_batch_size=2048, reuse_triples=True,
                 answer_batch_wait_ms=20, extraction_max_num_batched_tokens=8192,
                 window=4096, decoding=DecodingOptions()):
        """Bind a shared answer engine and optional extractor to the FCP evidence policy."""
        super().__init__(model, tokenizer, eos_ids, backend=backend, async_mode=async_mode,
                         batch_size=batch_size, window=window, decoding=decoding)
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        self.answer_batch_wait_ms = _validate_answer_batch_wait(answer_batch_wait_ms)
        self.reuse_triples = reuse_triples
        self.extractor = extractor
        self.extraction_batch_size = extraction_batch_size
        self.extraction_max_num_batched_tokens = extraction_max_num_batched_tokens
        self.last_run_trace = []

    @classmethod
    def from_pretrained(cls, checkpoint, *, engine='vllm', async_mode=False,
                        batch_size=128, extractor_model=None, extraction_batch_size=2048, reuse_triples=True,
                        extraction_memory_utilization=0.90, answer_device=None,
                        extraction_device=None, answer_batch_wait_ms=20,
                        extraction_max_num_batched_tokens=8192, records=None,
                        window=4096, decoding=DecodingOptions(), **engine_options):
        """Load a local checkpoint with vLLM, or the explicit HF reference backend.

        Inputs: checkpoint directory; optional async vLLM mode and engine options
        such as gpu_memory_utilization, max_num_seqs or enforce_eager. reuse_triples
        defaults to True; False requires extractor_model and re-extracts every input.
        answer_batch_wait_ms caps two-stage answer coalescing (20 ms by default,
        zero disables waiting). Full batches and end-of-input flush immediately.
        Pass records after cache loading to omit the extractor when every record
        has cached triples. plan_resources reports required GPUs before scheduling.
        Device indices
        select GPUs within the current CUDA_VISIBLE_DEVICES allocation. Resolve Hub
        IDs with eval.share.resolve_model_directory before calling this method.
        Outputs: a reusable pipeline. Defaults are greedy BF16 decoding, seed 42,
        the original tokenizer and a 4096-token window.
        """
        if records is not None:
            plan = cls.plan_resources(records, reuse_triples=reuse_triples)
            if not plan['needs_extractor']:
                extractor_model = None
                if answer_device is None:
                    answer_device = 0
            elif extractor_model is None:
                raise ValueError('Missing triples require extractor_model')
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        if not reuse_triples and extractor_model is None:
            raise ValueError('reuse_triples=False requires extractor_model')
        answer_batch_wait_ms = _validate_answer_batch_wait(answer_batch_wait_ms)
        backend = engine
        for value in (batch_size, extraction_batch_size, extraction_max_num_batched_tokens):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('Batch sizes must be positive integers')
        if extractor_model is not None and async_mode:
            raise ValueError('Two-stage concurrency uses resident workers, not async_mode')
        if extractor_model is not None:
            if answer_device is None and extraction_device is None:
                answer_device, extraction_device = 1, 0
            if answer_device is None or extraction_device is None:
                raise ValueError('Specify both stage devices, or leave both at the two-GPU defaults')
            if answer_device == extraction_device and (extraction_memory_utilization
                    + engine_options.get('gpu_memory_utilization', 0.90)) > 1:
                raise ValueError('Combined memory budgets exceed one shared GPU')
            # Validate allocation indices before loading either model.
            with select_cuda_device(answer_device):
                pass
            with select_cuda_device(extraction_device):
                pass
            # vLLM forward/graph state is process-global: isolate the two engines.
            # On exclusive-process GPUs, place the stages on distinct devices.
            import os
            os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'] = '1'
            os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
        model, tokenizer, eos_ids = cls._load_backend(
            checkpoint, backend, async_mode, batch_size, answer_device, engine_options, window, decoding)
        pipeline = cls(model, tokenizer, eos_ids, backend=backend, async_mode=async_mode,
                       window=window, decoding=decoding, batch_size=batch_size,
                       extraction_batch_size=extraction_batch_size, reuse_triples=reuse_triples,
                       answer_batch_wait_ms=answer_batch_wait_ms,
                       extraction_max_num_batched_tokens=extraction_max_num_batched_tokens)
        return pipeline._load_extractor(extractor_model, extraction_memory_utilization, extraction_device)

    @staticmethod
    def plan_resources(records, *, reuse_triples=True):
        """Inspect loaded records before scheduling; return cached/missing counts and GPUs.

        An explicit empty string is a completed extraction and uses raw fallback.
        Missing/None triples need extraction. This function does not allocate GPUs.
        """
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        cached = sum(isinstance(row.get('triples'), str) for row in records) if reuse_triples else 0
        missing = len(records) - cached
        return dict(records=len(records), cached=cached, missing=missing,
                    needs_extractor=bool(missing), required_gpus=2 if missing else 1)

    def _load_extractor(self, model, memory_fraction, device=None):
        """Attach the optional resident extractor; release the answer engine on failure."""
        if model is not None:
            from eval.query_guided_triple_extraction_pipeline import QueryGuidedTripleExtractor
            try:
                self.extractor = QueryGuidedTripleExtractor(model).load_resident(
                    batch_size=self.extraction_batch_size, gpu_memory_utilization=memory_fraction,
                    max_num_batched_tokens=self.extraction_max_num_batched_tokens,
                    device=device)
            except BaseException:
                self.close()
                raise
        return self

    def _prepare_rows(self, records, budget):
        """Encode records using the shared FCP prompt/fallback policy; reject overflow."""
        if self._closed:
            raise RuntimeError('Pipeline is closed')
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 < budget < self.window:
            raise ValueError('max_new_tokens must be a positive integer below the window size')
        if not self.reuse_triples and self.extractor is None:
            raise ValueError('reuse_triples=False requires an extractor')
        records = [dict(row) for row in records]
        for row in records:
            if row.get('triples') is None:
                row.pop('triples', None)
        rows = [dict(row, _pipeline_triples_reused=row.get('_pipeline_triples_reused',
                                                        self.reuse_triples and 'triples' in row))
                for row in records]
        return prepare_inputs(rows, self.tokenizer, budget, self.window)

    def _format_result(self, prediction, row, budget, details):
        """Return answer text or prediction details with fallback and backend provenance."""
        if not details:
            return prediction['generated_text']
        result = dict(**prediction, fallback_to_raw=row.get('fallback_to_raw', False)
                    or not row.get('triples', '').strip(),
                    input_overflow_fallback=row['input_overflow_fallback'],
                    max_answer_tokens=budget, backend=self.backend,
                      reuse_triples=self.reuse_triples,
                      reused_triples=row.get('_pipeline_triples_reused', False))
        result['triples'] = row.get('triples', '')
        if '_pipeline_extraction' in row:
            result.update(extraction=row['_pipeline_extraction'],
                          extraction_recovered=row.get('extraction_recovered', False))
        return result

    def __call__(self, record, *, max_new_tokens=32, return_details=False):
        """Generate one answer from an extraction record; return text or optional details."""
        return self.generate_batch([record], max_new_tokens=max_new_tokens,
                                   return_details=return_details)[0]

    def generate_batch(self, records, *, max_new_tokens=32, return_details=False):
        """Generate a synchronous batch and return answers in input order."""
        if self.extractor is not None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(self._run_evidence_pipeline(records, max_new_tokens, return_details))
            raise RuntimeError('Use await pipeline.agenerate_batch(...) inside an event loop')
        rows = self._prepare_rows(records, max_new_tokens)
        predictions = self.generate_rows(rows, max_new_tokens)
        return [self._format_result(p, r, max_new_tokens, return_details)
                for p, r in zip(predictions, rows, strict=True)]

    async def agenerate(self, record, *, max_new_tokens=32, return_details=False):
        """Submit one request to AsyncLLM; cancellation aborts this request only.

        Inputs: an extraction record and answer budget. Outputs: text or details.
        Call concurrently on one event loop to allow vLLM continuous batching.
        Requires from_pretrained(..., async_mode=True).
        """
        if not self.async_mode:
            return (await self.agenerate_batch([record], max_new_tokens=max_new_tokens,
                                               return_details=return_details))[0]
        row = self._prepare_rows([record], max_new_tokens)[0]
        request_id = uuid.uuid4().hex
        self._active.add(request_id)
        try:
            final = None
            async for output in self.model.generate(dict(prompt_token_ids=row['ids']),
                                                    self._sampling_params(max_new_tokens),
                                                    request_id=request_id):
                final = output
            if final is None:
                raise RuntimeError('vLLM returned no answer')
            prediction = self._decode_output(final, row, max_new_tokens)
            return self._format_result(prediction, row, max_new_tokens, return_details)
        except BaseException as error:
            try:
                await self.model.abort(request_id)
            except Exception as abort_error:
                error.add_note(f'Failed to abort request {request_id}: {abort_error}')
            raise
        finally:
            self._active.discard(request_id)

    async def agenerate_batch(self, records, *, max_new_tokens=32, return_details=False,
                              max_concurrency=32):
        """Decode records concurrently, preserving order; cancel peers on batch failure."""
        if self.extractor is not None:
            return await self._run_evidence_pipeline(records, max_new_tokens, return_details)
        if not self.async_mode:
            return await asyncio.to_thread(self.generate_batch, records,
                                           max_new_tokens=max_new_tokens, return_details=return_details)
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError('max_concurrency must be a positive integer')
        if not self.async_mode:
            raise RuntimeError('Create the pipeline with async_mode=True first')
        semaphore = asyncio.Semaphore(max_concurrency)

        async def decode_record(record):
            """Decode one record while holding a slot in the bounded request queue."""
            async with semaphore:
                return await self.agenerate(record, max_new_tokens=max_new_tokens,
                                            return_details=return_details)

        tasks = [asyncio.create_task(decode_record(record)) for record in records]
        try:
            return await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_evidence_pipeline(self, records, budget, details):
        """Overlap bounded extraction and answer workers; preserve input ordering.

        Inputs: raw evidence and completion records or already-extracted records.
        Outputs: ordered answers. Raw extraction attempts remain in detailed results.
        Each resident model has one worker; a bounded queue provides backpressure.
        """
        from concurrent.futures import ThreadPoolExecutor
        from functools import partial
        if self._closed or self._active:
            raise RuntimeError('Pipeline is closed or already processing a batch')
        self._prepare_rows([], budget)
        rows = [dict(row, _pipeline_position=i) for i, row in enumerate(records)]
        for row in rows:
            if row.get('triples') is None:
                row.pop('triples', None)
            if not self.reuse_triples:
                for key in ('triples', 'fallback_to_raw', 'extraction_failed',
                            'extraction_recovered', 'extraction_failure_reasons',
                            'output_exhausted', '_pipeline_extraction'):
                    row.pop(key, None)
            # An explicitly cached empty result is a hit: use raw fallback without retry.
            row['_pipeline_triples_reused'] = self.reuse_triples and 'triples' in row
        if len({row['source_id'] for row in rows}) != len(rows):
            raise ValueError('Each evidence record must have a unique source_id')
        if not rows:
            return []
        queue = asyncio.Queue(maxsize=2)
        import threading
        from concurrent.futures import TimeoutError as FutureTimeout
        stop_extraction = threading.Event()
        loop = asyncio.get_running_loop()
        extraction_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='fcp-extract')
        answer_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='fcp-answer')
        result = [None] * len(rows)
        self.last_run_trace = []
        active_id = uuid.uuid4().hex
        self._active.add(active_id)

        def extract_batch(group):
            """Extract only missing triples, retaining per-record attempts and provenance."""
            start = time.perf_counter()
            pending = [completion_extraction_input(row) for row in group if 'triples' not in row]
            if pending:
                extracted, attempts, mapping, seconds = self.extractor.extract_batch(pending)
                by_id = {}
                for row in extracted:
                    keys = mapping[row['source_id']]
                    row['_pipeline_extraction'] = dict(
                        chunk_ids=keys, attempts={key: attempts[key] for key in keys})
                    by_id[row['source_id']] = row
                group = [by_id.get(row['source_id'], row) for row in group]
            self.last_run_trace.append(dict(stage='extraction', start=start,
                                            end=time.perf_counter(), n=len(group)))
            return group

        def answer_batch(group):
            """Decode ready records through the same FCP preparation and backend helpers."""
            start = time.perf_counter()
            prepared = self._prepare_rows(group, budget)
            encoded = time.perf_counter()
            predictions = self._generate_rows(prepared, budget)
            decoded = time.perf_counter()
            values = [self._format_result(p, r, budget, details)
                      for p, r in zip(predictions, prepared)]
            self.last_run_trace.append(dict(stage='answer', start=start,
                                            end=time.perf_counter(), n=len(group),
                                            prepare_seconds=encoded-start,
                                            decode_seconds=decoded-encoded))
            return values

        def stream_extraction(pending):
            """Own the extraction engine on one thread and apply bounded backpressure."""
            grouped = hasattr(self.extractor, 'extract_ready_groups')
            method = self.extractor.extract_ready_groups if grouped else self.extractor.extract_stream
            stream = method(pending, stop_event=stop_extraction, trace=self.last_run_trace)
            try:
                for item in stream:
                    if stop_extraction.is_set():
                        break
                    group = item if grouped else [item]
                    for offset in range(0, len(group), self.batch_size):
                        if stop_extraction.is_set():
                            break
                        delivery = asyncio.run_coroutine_threadsafe(
                            queue.put(group[offset:offset + self.batch_size]), loop)
                        try:
                            while not stop_extraction.is_set():
                                try:
                                    delivery.result(timeout=0.05)
                                    break
                                except FutureTimeout:
                                    continue
                        finally:
                            if not delivery.done():
                                delivery.cancel()
            finally:
                stream.close()

        async def produce():
            """Stream ready records; retain batch support for external custom extractors."""
            if hasattr(self.extractor, 'extract_stream'):
                cached = [row for row in rows if 'triples' in row]
                for offset in range(0, len(cached), self.batch_size):
                    await queue.put(cached[offset:offset + self.batch_size])
                pending = [completion_extraction_input(row) for row in rows if 'triples' not in row]
                if pending:
                    await loop.run_in_executor(extraction_pool, partial(stream_extraction, pending))
            else:
                for offset in range(0, len(rows), self.extraction_batch_size):
                    group = rows[offset:offset + self.extraction_batch_size]
                    ready = await loop.run_in_executor(extraction_pool, partial(extract_batch, group))
                    for part in range(0, len(ready), self.batch_size):
                        await queue.put(ready[part:part + self.batch_size])
            await queue.put(None)

        async def consume():
            """Coalesce ready records briefly while extraction continues independently."""
            finished = False
            while not finished:
                group = await queue.get()
                if group is None:
                    break
                group, finished = await _collect_answer_batch(
                    queue, group, self.batch_size, self.answer_batch_wait_ms)
                for offset in range(0, len(group), self.batch_size):
                    chunk = group[offset:offset + self.batch_size]
                    answers = await loop.run_in_executor(answer_pool, partial(answer_batch, chunk))
                    for row, answer in zip(chunk, answers):
                        result[row['_pipeline_position']] = answer

        tasks = [asyncio.create_task(produce()), asyncio.create_task(consume())]
        try:
            await asyncio.gather(*tasks)
            if any(answer is None for answer in result):
                raise RuntimeError('The evidence pipeline dropped an answer')
            return result
        finally:
            stop_extraction.set()
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            # Cancelling an asyncio future does not stop an in-flight GPU call.
            # Wait for both workers before allowing engine reuse or shutdown.
            extraction_pool.shutdown(wait=True, cancel_futures=True)
            answer_pool.shutdown(wait=True, cancel_futures=True)
            self._active.discard(active_id)


    def close(self):
        """Release the extractor and answer engine once all requests have finished."""
        if self._active:
            raise RuntimeError('Await or cancel active requests before closing the pipeline')
        try:
            if not self._closed and self.extractor is not None:
                self.extractor.close()
        finally:
            super().close()


def add_fcp_arguments(parser):
    """Expose pipeline tuning and cache options for generation and matrix CLIs."""
    import inspect
    defaults = inspect.signature(FCPPipeline.from_pretrained).parameters
    for name, kind in (('batch_size', int), ('extraction_batch_size', int),
                       ('extraction_max_num_batched_tokens', int),
                       ('answer_batch_wait_ms', float), ('extraction_memory_utilization', float)):
        parser.add_argument('--' + name.replace('_', '-'), type=kind, default=defaults[name].default)
    parser.add_argument('--triple-cache', type=Path,
                        help='Input-bound extraction cache; missing entries are extracted automatically')
    parser.add_argument('--plan', action='store_true', help='Print required GPUs/cache counts without loading models')


def fcp_pipeline_options(args):
    """Return the same explicit options used by the CLI, resume identity and GPU runner."""
    return {name: getattr(args, name) for name in ('batch_size', 'extraction_batch_size',
            'extraction_max_num_batched_tokens', 'answer_batch_wait_ms', 'extraction_memory_utilization')}


def record_fcp_answer_repeats(pipeline, fixed_rows, task, output_directory, budget=32):
    """Record repeat differences without requiring identical generated tokens.

    Inputs: loaded pipeline, fixed-triple records, dataset, output path and budget.
    Outputs: repeat evidence and an equality flag. Input mutation, missing rows
    and engine failures still raise; output or score differences are diagnostic.
    """
    output_directory = Path(output_directory)
    prepared = pipeline._prepare_rows(fixed_rows, budget)
    before = hash_json(prepared)
    write_json(output_directory / 'repeat_inputs.json', dict(
        rows=fixed_rows, prepared=prepared, prepared_sha256=before,
        max_answer_tokens=budget, backend=pipeline.backend))
    first = pipeline._generate_rows(prepared, budget)
    write_json(output_directory / 'repeat_first.json', first)
    after_first = hash_json(prepared)
    second = pipeline._generate_rows(prepared, budget)
    write_json(output_directory / 'repeat_second.json', second)
    after_second = hash_json(prepared)
    counts_match = len(first) == len(second) == len(fixed_rows)
    differences = []
    for row, left, right in zip(fixed_rows, first, second):
        a, b = left['generated_token_ids'], right['generated_token_ids']
        if a != b:
            position = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            differences.append(dict(source_id=row['source_id'], first_difference=position,
                first_text=left['generated_text'], second_text=right['generated_text'],
                first_score=score_dataset_prediction(task, left['generated_text'], row),
                second_score=score_dataset_prediction(task, right['generated_text'], row)))
    input_unchanged = before == after_first == after_second
    passed = counts_match and input_unchanged
    write_json(output_directory / 'repeat_check.json', dict(passed=passed,
        input_unchanged=input_unchanged, expected_rows=len(fixed_rows),
        response_counts=[len(first), len(second)], differences=differences,
        input_hashes=[before, after_first, after_second], task=task,
        metric='number-aware normalized answer-alias containment; all required groups',
        token_repeat_passed=not differences, policy='diagnostic_only'))
    if not input_unchanged:
        raise ValueError('FCP prepared inputs changed during answer repeat')
    if not counts_match:
        raise ValueError('FCP answer repeat returned the wrong row count')
    if differences:
        print('FCP_REPEAT_DIAGNOSTIC', json.dumps(dict(changed_rows=len(differences),
              evidence=str(output_directory / 'repeat_check.json'))), flush=True)
    return not differences


def generate_fcp_predictions(args, task, source_rows):
    """Run the shared FCPPipeline, loading an extractor only for actual cache misses.

    Full online runs submit all outstanding records to the continuous pipeline.
    Cached runs retain the configured answer batching. The outer entrypoint gates
    this function on actual GPU smoke unless explicitly skipped by the caller.
    """
    from eval.triple_cache import load_cached_triples, save_cached_triples
    full_run = getattr(args, 'full_run', True)
    if full_run and validate_prediction_resume(args, task, 'fcp'):
        return
    rows = load_cached_triples(source_rows, args.triple_cache, extractor=args.extractor,
                               reuse_triples=args.reuse_triples)
    plan = FCPPipeline.plan_resources(rows, reuse_triples=args.reuse_triples)
    write_json(args.out / 'RESOURCE_PLAN.json', plan)
    if plan['needs_extractor'] and args.extractor is None:
        raise ValueError('Missing triples require --extractor and two allocated GPUs; use --plan before scheduling')
    with FCPPipeline.from_pretrained(args.checkpoint, engine=args.backend, records=rows,
            extractor_model=args.extractor, reuse_triples=args.reuse_triples,
            window=args.window, decoding=DecodingOptions.from_args(args),
            **fcp_pipeline_options(args)) as pipeline:
        # Warm both real models on representative evidence before measuring.
        if full_run and not getattr(args, 'skip_smoke', False):
            ordered = sorted(rows, key=lambda row: len(row['context']))
            count = min(32, len(rows))
            stress = [ordered[round(i * (len(ordered)-1) / max(1, count-1))] for i in range(count)]
            warm = pipeline.generate_batch(stress, max_new_tokens=args.max_new_tokens, return_details=True)
            if len(warm) != len(stress) or not any(p['generated_text'].strip() for p in warm):
                raise ValueError('FCP warmup produced no complete answers')
            # Record answer variability using fixed triples, independently of extraction.
            fixed = [dict(row, triples=answer['triples']) for row, answer in zip(stress, warm)]
            repeat_equal = record_fcp_answer_repeats(pipeline, fixed, task, args.out, args.max_new_tokens)
            write_json(args.out / 'preflight.json', dict(passed=True, backend=args.backend,
                       batch=args.batch_size, resource_plan=plan, greedy_batch_repeat=repeat_equal,
                       repeat_policy='diagnostic_only',
                       software=get_runtime_versions(query_device=False)))
        elif full_run:
            write_json(args.out / 'preflight.json', dict(skipped=True, reason='explicit --skip-smoke', backend=args.backend, resource_plan=plan))
        if args.backend == 'hf':
            import torch
            torch.cuda.synchronize()
        start = time.perf_counter()
        answers = pipeline.generate_batch(rows, max_new_tokens=args.max_new_tokens, return_details=True)
        if args.backend == 'hf':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        # Fresh timing never populates the shared cache implicitly.
        if args.reuse_triples:
            save_cached_triples(rows, answers, args.triple_cache, extractor=args.extractor)
        predictions = []
        for row, answer in zip(rows, answers):
            item = dict(answer, source_id=row['source_id'])
            if not full_run:
                predictions.append(item)
                continue
            item['match'] = score_dataset_prediction(task, item['generated_text'], row)
            item['first_10_text'] = pipeline.tokenizer.decode(item['generated_token_ids'][:10],
                    skip_special_tokens=True, clean_up_tokenization_spaces=False)
            item['first_10_match'] = score_dataset_prediction(task, item['first_10_text'], row)
            predictions.append(item)
        write_json(args.out / 'pipeline_trace.json', pipeline.last_run_trace)
    destination = args.out / 'predictions.jsonl'
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in predictions))
    temporary.replace(destination)
    if not full_run:
        return
    tokens = sum(len(row['generated_token_ids']) for row in predictions)
    write_json(args.out / 'completed.json', dict(passed=True, **rescore_predictions(task, predictions, source_rows),
        method='fcp', backend=args.backend, predictions_sha256=hash_file(destination),
        batch=args.batch_size, max_new_tokens=args.max_new_tokens, seconds=seconds, output_tokens=tokens,
        answer_tokens_per_second=tokens/seconds, resource_plan=plan,
        timing_scope='Online extraction plus overlapping answers' if plan['needs_extractor'] else 'Cached-triple answers only',
        reuse_triples=args.reuse_triples, pipeline_options=fcp_pipeline_options(args)))


def build_generation_parser():
    """Build the FCP-only benchmark parser, including extraction and cache options."""
    parser = common_parser('fcp', engines=('vllm', 'hf'), batch_size=None)
    parser.add_argument('--representations', type=Path)
    parser.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--extractor', type=Path)
    parser.add_argument('--chunk-tokenizer', type=Path)
    parser.add_argument('--skip-smoke', action='store_true', help='Skip the FCP GPU smoke and preflight')
    add_fcp_arguments(parser)
    return parser


def generate_benchmark_answers(argv=None):
    """Plan or run an FCP benchmark from the command line and write scored predictions."""
    from eval.triple_cache import load_cached_triples
    argv = configured_argv(CONFIG, argv)
    args = parse_generation_args(build_generation_parser(), argv)
    if args.skip_smoke and args.smoke:
        raise ValueError('Cannot skip the requested smoke run')
    public, receipt = load_generation_data(args)
    if args.triple_cache is None:
        args.triple_cache = args.out.parent / (args.out.name + '.triples')
    if args.plan:
        rows = build_runtime_records(public, receipt['completion_version'])
        rows = prepare_evidence(args, rows, receipt)
        rows = load_cached_triples(rows, args.triple_cache, extractor=args.extractor,
                                   reuse_triples=args.reuse_triples)
        print(json.dumps(FCPPipeline.plan_resources(rows, reuse_triples=args.reuse_triples)))
        return
    settings = dict(extraction_cue='completion', reuse_triples=args.reuse_triples,
                    pipeline_options=fcp_pipeline_options(args),
                    triple_cache=str(args.triple_cache))
    if args.extractor is not None:
        settings['extractor'] = str(args.extractor)
    run_generation(args, argv, public, receipt, generate_fcp_predictions, settings,
                   prepare=prepare_evidence)


if __name__ == '__main__':
    generate_benchmark_answers()
