from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.device_placement import select_cuda_device
from eval.share import EVALUATION_ROOT
from eval.share import MAX_ANSWER_TOKENS
from eval.share import activate_colmlm_dependency
from eval.share import generate_cached_answers
from eval.share import get_runtime_versions
from eval.share import hash_file
from eval.share import hash_json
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

import asyncio
import uuid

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


class FCPPipeline:
    """Generate FCP answers through one interface, using vLLM by default."""

    def __init__(self, model, tokenizer, eos_ids, *, backend='vllm', async_mode=False,
                 batch_size=128, extractor=None, extraction_batch_size=2048, reuse_triples=True,
                 answer_batch_wait_ms=20, extraction_max_num_batched_tokens=8192):
        """Retain a loaded engine, tokenizer and EOS IDs; no model is loaded here."""
        if backend not in {'vllm', 'hf'} or (async_mode and backend != 'vllm'):
            raise ValueError('Async decoding requires the vLLM backend')
        if not isinstance(reuse_triples, bool):
            raise ValueError('reuse_triples must be a boolean')
        self.answer_batch_wait_ms = _validate_answer_batch_wait(answer_batch_wait_ms)
        self.reuse_triples = reuse_triples
        self.model = model
        self.tokenizer = tokenizer
        self.eos_ids = set(eos_ids)
        self.backend = backend
        self.async_mode = async_mode
        self._closed = False
        self._active = set()
        self.batch_size = batch_size
        self.extractor = extractor
        self.extraction_batch_size = extraction_batch_size
        self.extraction_max_num_batched_tokens = extraction_max_num_batched_tokens
        self.last_run_trace = []

    @classmethod
    def from_pretrained(cls, checkpoint, *, engine='vllm', async_mode=False,
                        batch_size=128, extractor_model=None, extraction_batch_size=2048, reuse_triples=True,
                        extraction_memory_utilization=0.90, answer_device=None,
                        extraction_device=None, answer_batch_wait_ms=20,
                        extraction_max_num_batched_tokens=8192, records=None, **engine_options):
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
        Outputs: a reusable pipeline. Greedy BF16 decoding, seed 42, original
        tokenizer and the 4096-token evaluation window are fixed across engines.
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
        if backend not in {'vllm', 'hf'} or (async_mode and backend != 'vllm'):
            raise ValueError('Choose vllm or hf; async_mode requires vllm')
        checkpoint = Path(checkpoint).expanduser().resolve()
        if not checkpoint.is_dir():
            raise ValueError('Resolve the checkpoint to a local model directory first')
        if backend == 'hf':
            if engine_options:
                raise ValueError('Engine options apply only to vLLM')
            import torch
            torch.manual_seed(42)
            if answer_device is not None and torch.cuda.is_initialized():
                raise RuntimeError('Select the HF answer device before initializing CUDA')
            with select_cuda_device(answer_device):
                model, tokenizer, eos_ids, _ = load_generation_model(checkpoint)
            pipeline = cls(model, tokenizer, eos_ids, backend=backend, batch_size=batch_size,
                           extraction_batch_size=extraction_batch_size, reuse_triples=reuse_triples,
                           answer_batch_wait_ms=answer_batch_wait_ms,
                           extraction_max_num_batched_tokens=extraction_max_num_batched_tokens)
            return pipeline._load_extractor(extractor_model, extraction_memory_utilization, extraction_device)
        fixed = dict(model=str(checkpoint), tokenizer=str(checkpoint),
                     dtype='bfloat16', seed=42, max_model_len=4096,
                     generation_config='vllm', trust_remote_code=False)
        reserved = set(fixed) | {'tokenizer_revision', 'revision', 'skip_tokenizer_init',
                                 'hf_overrides', 'override_generation_config'}
        if reserved.intersection(engine_options):
            raise ValueError('Cannot override the checkpoint or evaluation decoding policy')
        from transformers import AutoConfig, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                                  padding_side='left')
        config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
        generation_config = checkpoint / 'generation_config.json'
        extra_eos = read_json(generation_config).get('eos_token_id') if generation_config.exists() else None
        eos_ids = set()
        for value in (tokenizer.eos_token_id, config.eos_token_id, extra_eos):
            if value is not None:
                eos_ids.update(value if isinstance(value, list) else [value])
        if not eos_ids:
            raise ValueError('Checkpoint has no EOS token')
        # Fixed-input GPU repeats diverged with async scheduling plus CUDA graphs.
        # Keep graph acceleration and use the validated synchronous scheduler.
        options = dict(gpu_memory_utilization=0.90, max_num_seqs=batch_size,
                       enable_prefix_caching=False, async_scheduling=False,
                       enforce_eager=False)
        options.update(engine_options)
        options.update(fixed)
        with select_cuda_device(answer_device):
            if async_mode:
                from vllm.engine.arg_utils import AsyncEngineArgs
                from vllm.v1.engine.async_llm import AsyncLLM
                model = AsyncLLM.from_engine_args(AsyncEngineArgs(**options))
            else:
                from vllm import LLM
                model = LLM(**options)
        pipeline = cls(model, tokenizer, eos_ids, backend=backend, async_mode=async_mode,
                       batch_size=batch_size, extraction_batch_size=extraction_batch_size, reuse_triples=reuse_triples,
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
        if isinstance(budget, bool) or not isinstance(budget, int) or not 0 < budget < 4096:
            raise ValueError('max_new_tokens must be a positive integer below 4096')
        if not self.reuse_triples and self.extractor is None:
            raise ValueError('reuse_triples=False requires an extractor')
        records = [dict(row) for row in records]
        for row in records:
            if row.get('triples') is None:
                row.pop('triples', None)
        rows = [dict(row, _pipeline_triples_reused=row.get('_pipeline_triples_reused',
                                                        self.reuse_triples and 'triples' in row))
                for row in records]
        return prepare_generation_inputs('fcp', rows, self.tokenizer, budget=budget)

    def _sampling_params(self, budget):
        """Return deterministic vLLM sampling settings with the evaluated EOS/budget."""
        from vllm.sampling_params import SamplingParams, RequestOutputKind
        return SamplingParams(temperature=0, top_p=1, max_tokens=budget,
                              stop_token_ids=sorted(self.eos_ids),
                              repetition_penalty=1.0, detokenize=False,
                              output_kind=RequestOutputKind.FINAL_ONLY)

    def _decode_output(self, output, row, budget):
        """Validate one finished vLLM response and return the shared prediction schema."""
        if not output.finished or len(output.outputs) != 1:
            raise RuntimeError('vLLM did not return one completed answer')
        if list(output.prompt_token_ids) != row['ids']:
            raise RuntimeError('vLLM changed the prepared input tokens')
        answer = output.outputs[0]
        tokens = list(answer.token_ids)
        if not 0 < len(tokens) <= budget or any(t in self.eos_ids for t in tokens[:-1]):
            raise RuntimeError('vLLM violated the answer budget or EOS boundary')
        if answer.finish_reason not in {'stop', 'length'}:
            raise RuntimeError(f'Unexpected vLLM finish reason: {answer.finish_reason}')
        return dict(generated_token_ids=tokens,
                    generated_text=self.tokenizer.decode(tokens, skip_special_tokens=True,
                                                         clean_up_tokenization_spaces=False),
                    stop='eos' if tokens[-1] in self.eos_ids else 'max_new_tokens')

    def _generate_rows(self, rows, budget):
        """Decode already-prepared rows for the pipeline and batch evaluator."""
        if self.async_mode:
            raise RuntimeError('Use await pipeline.agenerate(...) with async_mode=True')
        if not rows:
            return []
        if self.backend == 'hf':
            return generate_cached_answers(self.model, self.tokenizer, self.eos_ids,
                                           rows, budget=budget)
        outputs = self.model.generate([dict(prompt_token_ids=r['ids']) for r in rows],
                                      self._sampling_params(budget), use_tqdm=False)
        if len(outputs) != len(rows):
            raise RuntimeError('vLLM returned the wrong number of answers')
        return [self._decode_output(out, row, budget) for out, row in zip(outputs, rows)]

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
        predictions = []
        for offset in range(0, len(rows), self.batch_size):
            predictions.extend(self._generate_rows(rows[offset:offset + self.batch_size], max_new_tokens))
        return [self._format_result(p, r, max_new_tokens, return_details)
                for p, r in zip(predictions, rows)]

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

        Inputs: raw evidence/query/completion records or already-extracted records.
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
            pending = [row for row in group if 'triples' not in row]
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
                pending = [row for row in rows if 'triples' not in row]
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
        """Release the engine after all requests finish; repeated calls do nothing."""
        if self._active:
            raise RuntimeError('Await or cancel active requests before closing the pipeline')
        if not self._closed:
            if self.extractor is not None:
                self.extractor.close()
            if self.backend == 'vllm':
                engine = self.model if self.async_mode else self.model.llm_engine.engine_core
                engine.shutdown()
            self.model = None
            self._closed = True

    def __enter__(self):
        """Return this pipeline for use in a synchronous context manager."""
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        """Close the pipeline on context exit without suppressing exceptions."""
        self.close()

    async def __aenter__(self):
        """Return this pipeline for use in an asynchronous context manager."""
        return self

    async def __aexit__(self, exc_type, exc_value, traceback):
        """Close the asynchronous engine after the caller has awaited its requests."""
        self.close()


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
    p.add_argument('--engine', '--backend', dest='backend', choices=['vllm', 'hf'])
    a = p.parse_args()
    a.backend = a.backend or ('vllm' if a.method == 'fcp' else 'hf')
    if a.backend == 'vllm' and a.method != 'fcp':
        raise ValueError('This vLLM entrypoint currently supports FCP only')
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
    pipeline = None
    if a.method == 'fcp':
        pipeline = FCPPipeline.from_pretrained(a.checkpoint, engine=a.backend)
        model, tok, eos = pipeline.model, pipeline.tokenizer, pipeline.eos_ids
    else:
        model, tok, eos, _ = load_generation_model(a.checkpoint)
    if a.backend == 'hf':
        model.config.use_cache = True
    rows = prepare_generation_inputs(a.method, rows, tok, anon, budget=MAX_ANSWER_TOKENS)

    def decode(group):
        """Decode.

Inputs: group
Outputs: Return the computed result; invalid inputs raise an exception."""
        pp = (pipeline._generate_rows(group, MAX_ANSWER_TOKENS) if pipeline is not None
              else generate_cached_answers(model, tok, eos, group, budget=MAX_ANSWER_TOKENS))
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
    if a.backend == 'hf':
        reference = verify_cached_generation(model, tok, eos, stress)
        free, total = torch.cuda.mem_get_info()
        assert free / total >= 0.1
        preflight = dict(fp32_cache_reference=reference, free_fraction=free / total)
        gpu = torch.cuda.get_device_name()
    else:
        repeated = decode(stress)
        repeat_equal = [p['generated_token_ids'] for p in repeated] == [p['generated_token_ids'] for p in batch]
        write_json(a.out / 'batch_repeat.json', dict(policy='diagnostic_only',
                   token_repeat_passed=repeat_equal, inputs=stress, first=batch, second=repeated))
        preflight = dict(greedy_batch_repeat=repeat_equal, repeat_policy='diagnostic_only', input_token_identity=True,
                         eos_and_budget_checked=True)
        gpu = 'vLLM CUDA engine'
    write_json(a.out / 'preflight.json', dict(passed=True, batch=32, backend=a.backend,
               **diagnostic, **preflight, software=get_runtime_versions(query_device=a.backend == 'hf')))
    result = []
    seconds = 0.0
    for off in range(0, len(rows), 32):
        group = rows[off:off + 32]
        existing = load_prediction_batch(a.out, off, group)
        if existing:
            result += existing['predictions']
            seconds += existing['timing']['seconds']
            continue
        if a.backend == 'hf':
            torch.cuda.synchronize()
        start = time.perf_counter()
        pp = decode(group)
        if a.backend == 'hf':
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
    write_json(a.out / 'completed.json', dict(passed=True, **rescore_predictions(task, result, rows), method=a.method, backend=a.backend, protocol='evidence20b_32_v1', checkpoint=str(a.checkpoint), checkpoint_config_sha256=hash_file(a.checkpoint / 'config.json'), tokenizer_sha256=hash_file(a.checkpoint / 'tokenizer.json'), input_sha256=hash_file(a.data), predictions_sha256=hash_file(dest), batch=32, dtype='bfloat16', greedy=True, use_cache=True, max_new_tokens=MAX_ANSWER_TOKENS, seconds=seconds, gpu=gpu, warmup_calls=3 if a.backend == 'vllm' else 2, measured_repeats=1, output_tokens=sum((len(p['generated_token_ids']) for p in result)), timing_scope='Generate including prefill; KLLM restoration included; extraction and NER excluded. Not end-to-end latency.'))
    if pipeline is not None:
        pipeline.close()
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
    p.add_argument('--retrieval-only', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    a = p.parse_args()
    a.prompt_policy = 'retrieval_only_query_v1' if a.retrieval_only else 'context_completion_context_index_v1'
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
    from baseline.colmlm.retrieval import build_golden_prompts, build_retrieval_only_prompts
    system = OnlineSystem(a.checkpoint)
    install_retrieval_decoder(system)
    tok = system.loaded.tokenizer
    prompts = (build_retrieval_only_prompts([r['completion'] for r in rows]) if a.retrieval_only
               else build_golden_prompts((r['context'] for r in rows), (r['completion'] for r in rows)))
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
        pp, aa, tt = system.run([r['context'] for r in group], [r['completion'] for r in group], [task + ':' + r['source_id'] for r in group], retrieval_only=a.retrieval_only)
        batch_rows = [dict(source_id=r['source_id'], contextual=o, index_audit=x, match=score_dataset_prediction(task, o['answer'], r)) for r, o, x in zip(group, pp, aa)]
        tt = dict(n=len(group), **tt)
        save_prediction_batch(a.out, off, group, batch_rows, tt)
        result += batch_rows
        timings.append(tt)
        print('ONLINE', task, min(off + 32, len(rows)), len(rows), flush=True)
    path = a.out / 'predictions.jsonl'
    path.write_text(''.join((json.dumps(r, ensure_ascii=False) + '\n' for r in result)))
    write_json(a.out / 'timings.json', timings)
    write_json(a.out / 'completed.json', dict(passed=True, **rescore_predictions(task, result, rows), protocol='evidence20b_32_v1', method='colmlm_online', cache_rollback_policy='compact_sliding_attention_v1', checkpoint=str(a.checkpoint), checkpoint_config_sha256=hash_file(a.checkpoint / 'config.json'), tokenizer_sha256=hash_file(a.checkpoint / 'tokenizer.json'), input_sha256=hash_file(a.data), predictions_sha256=hash_file(path), batch=32, dtype='bfloat16', greedy=True, use_cache=True, max_content_tokens=MAX_ANSWER_TOKENS, index_scope='per_question_supplied_context', context_cache=False, prompt_policy=('retrieval_only_query_v1' if a.retrieval_only else GOLDEN_PROMPT_POLICY), context_usage=('index_only' if a.retrieval_only else 'generation_and_index'), retrieval_policy=dict(retrieval_top_k=1, similarity_threshold=0.7, max_retrievals=None, version='top1_cosine07_unlimited_v1', fallback='native rollback and ordinary greedy generation', raw_budget='remaining 4096-token window'), seconds_per_query=sum((t['seconds'] for t in timings)) / len(rows), timing_scope='Online context annotation, encoding, index build, retrieval, fact injection and generation; resident loading and preflight excluded.'))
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
    reuse = args.method != 'fcp' or getattr(args, 'reuse_triples', True)
    folder = args.representations if reuse else None
    if args.method == 'fcp' and folder is None:
        return (rows, None)
    if folder is None:
        # No-reuse ignores external caches. This run's fresh results remain resumable.
        folder = out.parent / (out.name + '.representations') if reuse else out / 'fresh_representations'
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
    selected = [byid.get(r['source_id'], r) if args.method == 'fcp' else byid[r['source_id']] for r in rows]
    if args.method == 'fcp':
        for row, rep in zip(rows, selected):
            for key in ('source_id', 'context', 'question', 'completion', 'target', 'answers', 'required_alias_groups'):
                if row[key] != rep[key]:
                    raise ValueError('FCP input mismatch: ' + key)
        return ([dict(rep, completion_version=receipt['completion_version']) for rep in selected], None)
    return (rows, selected)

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
    if validate_prediction_resume(args, task, 'fcp'):
        return
    rows = load_cached_triples(source_rows, args.triple_cache, extractor=args.extractor,
                               reuse_triples=args.reuse_triples)
    plan = FCPPipeline.plan_resources(rows, reuse_triples=args.reuse_triples)
    write_json(args.out / 'RESOURCE_PLAN.json', plan)
    if plan['needs_extractor'] and args.extractor is None:
        raise ValueError('Missing triples require --extractor and two allocated GPUs; use --plan before scheduling')
    with FCPPipeline.from_pretrained(args.checkpoint, engine=args.backend, records=rows,
            extractor_model=args.extractor, reuse_triples=args.reuse_triples,
            **fcp_pipeline_options(args)) as pipeline:
        # Warm both real models on representative evidence before measuring.
        if not getattr(args, 'skip_smoke', False):
            ordered = sorted(rows, key=lambda row: len(row['context']))
            count = min(32, len(rows))
            stress = [ordered[round(i * (len(ordered)-1) / max(1, count-1))] for i in range(count)]
            warm = pipeline.generate_batch(stress, max_new_tokens=32, return_details=True)
            if len(warm) != len(stress) or not any(p['generated_text'].strip() for p in warm):
                raise ValueError('FCP warmup produced no complete answers')
            # Record answer variability using fixed triples, independently of extraction.
            fixed = [dict(row, triples=answer['triples']) for row, answer in zip(stress, warm)]
            repeat_equal = record_fcp_answer_repeats(pipeline, fixed, task, args.out)
            write_json(args.out / 'preflight.json', dict(passed=True, backend=args.backend,
                       batch=args.batch_size, resource_plan=plan, greedy_batch_repeat=repeat_equal,
                       repeat_policy='diagnostic_only',
                       software=get_runtime_versions(query_device=False)))
        else:
            write_json(args.out / 'preflight.json', dict(skipped=True, reason='explicit --skip-smoke', backend=args.backend, resource_plan=plan))
        if args.backend == 'hf':
            import torch
            torch.cuda.synchronize()
        start = time.perf_counter()
        answers = pipeline.generate_batch(rows, max_new_tokens=32, return_details=True)
        if args.backend == 'hf':
            torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        # Fresh timing never populates the shared cache implicitly.
        if args.reuse_triples:
            save_cached_triples(rows, answers, args.triple_cache, extractor=args.extractor)
        predictions = []
        for row, answer in zip(rows, answers):
            item = dict(answer, source_id=row['source_id'])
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
    tokens = sum(len(row['generated_token_ids']) for row in predictions)
    write_json(args.out / 'completed.json', dict(passed=True, **rescore_predictions(task, predictions, source_rows),
        method='fcp', backend=args.backend, predictions_sha256=hash_file(destination),
        batch=args.batch_size, max_new_tokens=32, seconds=seconds, output_tokens=tokens,
        answer_tokens_per_second=tokens/seconds, resource_plan=plan,
        timing_scope='Online extraction plus overlapping answers' if plan['needs_extractor'] else 'Cached-triple answers only',
        reuse_triples=args.reuse_triples, pipeline_options=fcp_pipeline_options(args)))


def build_generation_parser(method=None):
    """Build the shared benchmark CLI with an optional fixed method.

    Inputs: method name, or None to require the caller's --method choice.
    Outputs: an argument parser that rejects conflicting method selections.
    """
    methods = ['vanilla', 'fcp', 'kllm', 'colmlm']
    if method is not None and method not in methods:
        raise ValueError(f'Unknown generation method: {method}')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=TASKS, required=True)
    p.add_argument('--method', choices=[method] if method else methods,
                   default=method, required=method is None)
    p.add_argument('--architecture', choices=['smollm135m', 'smollm360m', 'smollm17b', 'gemma1b'], required=True)
    p.add_argument('--engine', '--backend', dest='backend', choices=['vllm', 'hf'],
                   help='FCP defaults to vllm; other methods retain their HF decoders')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--vendor-src', type=Path)
    p.add_argument('--annotator-model', type=Path)
    p.add_argument('--retrieval-only', action='store_true',
                   help='Co-LMLM: build the evidence index but generate from query/completion only')
    p.add_argument('--representations', type=Path)
    p.add_argument('--reuse-triples', action=argparse.BooleanOptionalAction, default=True,
                   help='Reuse checked FCP representations by default; --no-reuse-triples builds fresh representations for this run')
    p.add_argument('--extractor', type=Path)
    p.add_argument('--chunk-tokenizer', type=Path)
    p.add_argument('--ner-model')
    p.add_argument('--skip-smoke', action='store_true', help='Explicitly skip repeated FCP GPU smoke/preflight; input validation and scoring remain enabled')
    p.add_argument('--smoke', action='store_true', help='32 length-stratified real rows, same batch and runtime')
    add_fcp_arguments(p)
    add_hub_arguments(p)
    return p

def generate_benchmark_answers(argv=None, *, method=None):
    """Generate and score benchmark answers through the shared smoke-gated workflow.

    Inputs: CLI arguments and an optional method fixed by a baseline entrypoint.
    Outputs: predictions, scores and validation receipts in the output directory.
    """
    args = build_generation_parser(method=method).parse_args(argv)
    if args.skip_smoke and (args.smoke or args.method != 'fcp'):
        raise ValueError('--skip-smoke applies to full FCP evaluation only')
    args.backend = args.backend or ('vllm' if args.method == 'fcp' else 'hf')
    if args.backend == 'vllm' and args.method != 'fcp':
        raise ValueError('--backend vllm currently applies to FCP only')
    if args.method == 'colmlm' and (not args.vendor_src or not args.annotator_model):
        raise ValueError('Co-LMLM requires --vendor-src and --annotator-model')
    public, receipt = load_benchmark_arguments(args, args.dataset)
    if args.method == 'fcp':
        from eval.triple_cache import load_cached_triples
        if args.triple_cache is None:
            args.triple_cache = args.out.parent / (args.out.name + '.triples')
        if args.plan:
            rows = build_runtime_records(public, receipt['completion_version'])
            rows, _ = load_evidence_representations(args, rows, receipt, args.out)
            rows = load_cached_triples(rows, args.triple_cache, extractor=args.extractor,
                                       reuse_triples=args.reuse_triples)
            print(json.dumps(FCPPipeline.plan_resources(rows, reuse_triples=args.reuse_triples)))
            return
    elif args.plan:
        print(json.dumps(dict(required_gpus=1, method=args.method)))
        return
    identity = dict(data=receipt, code=get_evaluation_code_identity(), checkpoint=get_model_identity(args.checkpoint), method=args.method, backend=args.backend, architecture=args.architecture, batch=32, max_answer_tokens=32, repeat_policy='diagnostic_only', prompt_policy=('retrieval_only_query_v1' if args.method == 'colmlm' and args.retrieval_only else ('context_completion_context_index_v1' if args.method == 'colmlm' else args.method)))
    if args.skip_smoke:
        identity['smoke_policy'] = 'skipped_by_request'
    if args.method == 'colmlm':
        identity['annotator'] = get_model_identity(args.annotator_model)
        identity['vendor'] = {str(p.relative_to(args.vendor_src)): hash_file(p) for p in sorted(args.vendor_src.rglob('*.py'))}
    if args.method == 'fcp':
        identity['reuse_triples'] = args.reuse_triples
        identity['batch'] = args.batch_size
        identity['pipeline_options'] = fcp_pipeline_options(args)
        identity['triple_cache'] = str(args.triple_cache.resolve())
        if args.extractor is not None:
            identity['extractor_model'] = get_model_identity(args.extractor)
    if args.representations and (args.method != 'fcp' or args.reuse_triples):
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
        if args.skip_smoke:
            write_json(args.out / 'SMOKE_SKIPPED.json', dict(skipped=True, reason='explicit --skip-smoke', identity=identity))
        if not args.smoke and not args.skip_smoke:
            smoke = args.out / 'smoke'
            cmd = [sys.executable, str(Path(__file__).resolve())]
            for key in ('dataset', 'method', 'backend', 'architecture', 'checkpoint', 'vendor_src', 'annotator_model', 'representations', 'extractor', 'chunk_tokenizer', 'ner_model', 'repo_id', 'repo_type', 'prefix', 'cache_dir'):
                value = getattr(args, key)
                if value is not None:
                    cmd += ['--' + key.replace('_', '-'), str(value)]
            if args.method == 'fcp':
                cmd += ['--triple-cache', str(args.triple_cache)]
                for name, value in fcp_pipeline_options(args).items():
                    cmd += ['--' + name.replace('_', '-'), str(value)]
                if not args.reuse_triples:
                    cmd += ['--no-reuse-triples']
            if args.method == 'colmlm' and args.retrieval_only:
                cmd += ['--retrieval-only']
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
            if args.retrieval_only:
                forwarded += ['--retrieval-only']
        else:
            forwarded += ['--method', args.method, '--backend', args.backend]
            if anonymous is not None:
                ap = args.out / 'anonymous.json'
                write_json(ap, anonymous)
                write_json(ap.with_suffix('.READY.json'), dict(passed=True, data_sha256=hash_file(datafile), sha256=hash_file(ap), labels_used=False))
                forwarded += ['--anonymous-data', str(ap)]
        sys.argv = [sys.argv[0]] + forwarded
        if args.method == 'colmlm':
            generate_colmlm_predictions(args.dataset)
        elif args.method == 'fcp':
            args.data = datafile
            generate_fcp_predictions(args, args.dataset, rows)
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
                expected_text = row['completion'] if args.retrieval_only else (row['context'] + '\n\n' + row['completion'])
                expected = hashlib.sha256(expected_text.encode()).hexdigest()
                expected_usage = 'index_only' if args.retrieval_only else 'generation_and_index'
                if audit['generation_prompt_sha256'] != expected or audit['context_usage'] != expected_usage:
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
            write_json(args.out / 'SMOKE_PASSED.json', dict(passed=True, identity=identity, n=len(rows), predictions_sha256=score['predictions_sha256'], scope='Actual GPU pipeline decoding/scoring and identical resume; small subset'))
        print('COMPLETE', args.dataset, args.method, score['alias_hit_percent'], flush=True)
if __name__ == '__main__':
    generate_benchmark_answers()
