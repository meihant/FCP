"""Run online FCP inference with an optional resident triple extractor."""
from __future__ import annotations

import asyncio
import sys
import time
import uuid

from eval.device_placement import select_cuda_device
from eval.fcp_evidence import completion_extraction_input, prepare_inputs
from eval.share import DecodingOptions, GenerationPipeline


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


def main(argv=None):
    """Dispatch benchmark --config arguments, otherwise use evidence inference."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    if any(arg == '--config' or arg.startswith('--config=') for arg in arguments):
        from eval.benchmark import main as run
    else:
        from eval.run_inference import main as run
    return run(arguments)


if __name__ == '__main__':
    main()
