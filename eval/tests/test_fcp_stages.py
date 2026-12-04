"""Verify extraction/answer overlap, bounded batches and failure cleanup on CPU."""
import asyncio
import os
import sys
import tempfile
import types
import time
import unittest
from unittest.mock import patch

from eval.generation import FCPPipeline
from test_fcp_vllm import Tokenizer, record


class Extractor:
    """Simulate a resident extractor with per-record attempt provenance."""

    def __init__(self):
        """Retain the observed batch sizes for the orchestration assertions."""
        self.sizes = []

    def extract_batch(self, rows):
        """Return distinct triples and audit records after a short simulated GPU call."""
        self.sizes.append(len(rows))
        time.sleep(0.02)
        rows = [dict(row, triples='fact ' + row['source_id']) for row in rows]
        return (rows, {r['source_id']: [{'blocks': [r['triples']]}] for r in rows},
                {r['source_id']: [r['source_id']] for r in rows}, 0.02)

    def close(self):
        """Release no resources in this CPU fixture."""


class EngineIsolation(unittest.TestCase):
    """Require process isolation before either real vLLM engine can initialize."""

    def test_stage_engines_use_spawned_workers(self):
        """Override inherited in-process mode before constructing the answer/extractor engines."""
        calls = []
        tokenizer = Tokenizer()
        tokenizer.eos_token_id = 0
        fake_transformers = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **k: tokenizer),
            AutoConfig=types.SimpleNamespace(from_pretrained=lambda *a, **k: types.SimpleNamespace(eos_token_id=0)))

        def build_engine(**options):
            """Observe isolation at engine construction, not only after the loader returns."""
            self.assertEqual(os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'], '1')
            self.assertEqual(os.environ['VLLM_WORKER_MULTIPROC_METHOD'], 'spawn')
            self.assertEqual(options['gpu_memory_utilization'], 0.90)
            self.assertEqual(options['max_num_seqs'], 128)
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], 'GPU-answer')
            calls.append('answer')
            return object()

        def attach_extractor(pipe, model, fraction, device=None):
            """Check extraction inherits the same process isolation and 90% memory budget."""
            self.assertEqual(os.environ['VLLM_ENABLE_V1_MULTIPROCESSING'], '1')
            self.assertEqual(fraction, 0.90)
            self.assertEqual(pipe.extraction_batch_size, 2048)
            self.assertEqual(device, 0)
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], 'GPU-extract,GPU-answer')
            calls.append('extractor')
            return pipe

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {
                'VLLM_ENABLE_V1_MULTIPROCESSING': '0', 'VLLM_WORKER_MULTIPROC_METHOD': 'fork',
                'CUDA_VISIBLE_DEVICES': 'GPU-extract,GPU-answer'}), \
                patch.dict(sys.modules, {'vllm': types.SimpleNamespace(LLM=build_engine),
                                         'transformers': fake_transformers}), \
                patch.object(FCPPipeline, '_load_extractor', attach_extractor):
            FCPPipeline.from_pretrained(directory, extractor_model=directory,
                                        answer_device=1, extraction_device=0)
        self.assertEqual(calls, ['answer', 'extractor'])


    def test_device_selection_restores_allocation_on_failure(self):
        """Preserve Slurm GPU assignments and restore them after failed initialization."""
        from eval.device_placement import select_cuda_device
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-a,GPU-b'}):
            with self.assertRaisesRegex(RuntimeError, 'engine failed'):
                with select_cuda_device(1) as selected:
                    self.assertEqual(selected, 'GPU-b')
                    self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], 'GPU-b')
                    raise RuntimeError('engine failed')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], 'GPU-a,GPU-b')
            for bad in (2, -1, True, '1'):
                with self.assertRaises(ValueError):
                    with select_cuda_device(bad):
                        self.fail('An invalid device must be rejected')
            self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], 'GPU-a,GPU-b')


    def test_two_gpu_defaults_reject_insufficient_allocation(self):
        """Reject a missing second GPU or overlapping 90% budgets before loading models."""
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': 'GPU-only'}):
            with self.assertRaisesRegex(ValueError, 'outside CUDA_VISIBLE_DEVICES'):
                FCPPipeline.from_pretrained('/unused', extractor_model='/unused')
            with self.assertRaisesRegex(ValueError, 'Combined memory budgets'):
                FCPPipeline.from_pretrained('/unused', extractor_model='/unused',
                                            answer_device=0, extraction_device=0)


class PlacementAudit(unittest.TestCase):
    """Check the actual smoke's process-to-GPU validation without CUDA or RPC."""

    def test_nvml_matches_expected_engine_process(self):
        """Accept the engine manager PID only when NVML observes it on the selected GPU."""
        from smoke_fcp_stages import verify_engine_placement
        fake_nvml = types.SimpleNamespace(
            nvmlDeviceGetComputeRunningProcesses=lambda h: [types.SimpleNamespace(pid=42, usedGpuMemory=1024)],
            nvmlDeviceGetUUID=lambda h: 'GPU-test')
        engine = types.SimpleNamespace(llm_engine=types.SimpleNamespace(
            engine_core=types.SimpleNamespace(resources=types.SimpleNamespace(
                engine_manager=types.SimpleNamespace(processes=[types.SimpleNamespace(pid=42)])))))
        with patch.dict(sys.modules, {'pynvml': fake_nvml}):
            result = verify_engine_placement(engine, '1', object())
            self.assertEqual(result[0]['pid'], 42)
            self.assertEqual(result[0]['uuid'], 'GPU-test')
            engine.llm_engine.engine_core.resources.engine_manager.processes[0].pid = 43
            with self.assertRaises(AssertionError):
                verify_engine_placement(engine, '1', object())


class StagePipeline(unittest.IsolatedAsyncioTestCase):
    """Check the producer/consumer workflow independently of vLLM scheduling."""

    async def test_overlap_order_and_batch_bounds(self):
        """Answer one extracted batch while extracting the next, without mixing IDs."""
        extractor = Extractor()
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=extractor, extraction_batch_size=64)
        rows = [record(str(i)) for i in range(192)]
        for row in rows:
            del row['triples']
        answer_sizes = []

        def decode(group, budget):
            """Identify answers by source ID and expose real worker overlap through delay."""
            answer_sizes.append(len(group))
            time.sleep(0.04)
            return [dict(generated_text=r['source_id'], generated_token_ids=[65],
                         stop='max_new_tokens') for r in group]

        with patch.object(pipe, '_generate_rows', side_effect=decode):
            answers = await pipe.agenerate_batch(rows, return_details=True)
        self.assertEqual([r['generated_text'] for r in answers], [str(i) for i in range(192)])
        self.assertEqual(extractor.sizes, [64, 64, 64])
        self.assertTrue(all(0 < size <= 128 for size in answer_sizes))
        self.assertTrue(all(r['extraction']['chunk_ids'] == [str(i)] for i, r in enumerate(answers)))
        extraction = [event for event in pipe.last_run_trace if event['stage'] == 'extraction']
        generation = [event for event in pipe.last_run_trace if event['stage'] == 'answer']
        self.assertTrue(any(max(a['start'], e['start']) < min(a['end'], e['end'])
                            for a in generation for e in extraction))
        self.assertFalse(pipe._active)
        self.assertTrue(all('triples' not in row for row in rows))

    async def test_preextracted_records_skip_extraction_and_batch_one(self):
        """Reuse supplied triples and cap each answer call at one record when requested."""
        extractor = Extractor()
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=extractor, batch_size=1)
        rows = [record('A'), record('B')]

        def decode(group, budget):
            """Require singleton answer batches and return their source IDs."""
            self.assertEqual(len(group), 1)
            return [dict(generated_text=group[0]['source_id'], generated_token_ids=[65], stop='eos')]

        with patch.object(pipe, '_generate_rows', side_effect=decode):
            self.assertEqual(await pipe.agenerate_batch(rows), ['A', 'B'])
        self.assertEqual(extractor.sizes, [])

    async def test_stage_failure_releases_active_state(self):
        """Propagate extraction errors and terminate the waiting answer consumer."""
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=Extractor())
        row = record()
        del row['triples']
        with patch.object(pipe.extractor, 'extract_batch', side_effect=ValueError('failed extraction')):
            with self.assertRaisesRegex(ValueError, 'failed extraction'):
                await asyncio.wait_for(pipe.agenerate_batch([row]), timeout=2)
        self.assertFalse(pipe._active)


class SingleAttemptFallback(unittest.TestCase):
    """Exercise attempt diagnostics, partial recovery and empty fallback without retries."""

    def test_failures_and_ordinary_duplicate_blocks(self):
        """Audit exhausted/empty/looping output while preserving ordinary exact dedup."""
        from eval.query_guided_triple_extraction_pipeline import extraction_failure_reason
        self.assertEqual(extraction_failure_reason(['A'], 'length'), 'length')
        self.assertEqual(extraction_failure_reason([], 'stop'), 'no_complete_triples')
        self.assertEqual(extraction_failure_reason(['A'] * 3, 'stop'), 'repeated_triple_loop')
        self.assertIsNone(extraction_failure_reason(['A', 'A', 'B'], 'stop'))
        self.assertIsNone(extraction_failure_reason(['A', 'B', 'A'], 'stop'))
        self.assertEqual(extraction_failure_reason(['A'], 'abort'), 'unexpected_finish_reason')

    def test_problematic_chunk_preserves_parseable_triples_without_retry(self):
        """One problematic chunk preserves available facts with one model call."""
        from unittest.mock import Mock
        from eval.query_guided_triple_extraction_pipeline import extract_query_guided_records
        from eval.share import prepare_generation_inputs, build_reconstruction_prompt
        block = '[Start]Marie[Mid-SR]born_in[Mid-RO]Warsaw[End]'
        for bad_text, finish in ((block, 'length'), ('', 'stop'), (block * 3, 'stop')):
            with self.subTest(finish=finish, repeated=bad_text == block * 3):
                tokenizer = Mock()
                tokenizer.apply_chat_template.return_value = 'prompt'
                tokenizer.encode.return_value = [1, 2, 3]
                engine = Mock()
                engine.generate.return_value = [types.SimpleNamespace(outputs=[
                    types.SimpleNamespace(text=text, finish_reason=reason)])
                    for text, reason in ((block, 'stop'), (bad_text, finish))]
                modules = dict(tokenizers=types.SimpleNamespace(Tokenizer=Mock()),
                    transformers=types.SimpleNamespace(AutoTokenizer=Mock()),
                    vllm=types.SimpleNamespace(LLM=Mock(), SamplingParams=lambda **kw: kw))
                source = dict(source_id='one', context='FIRST CHUNK. SECOND CHUNK.',
                              completion='Marie was born in')
                with patch.dict(sys.modules, modules), patch(
                        'eval.query_guided_triple_extraction_pipeline.build_query_extraction_requests',
                        return_value=({'a': 'first', 'b': 'second'}, {'one': ['a', 'b']})):
                    rows, attempts, mapping, _ = extract_query_guided_records(
                        [source], '/unused', '/unused', engine=engine,
                        tokenizer=tokenizer, chunker=Mock())
                self.assertEqual(engine.generate.call_count, 1)
                self.assertEqual(engine.generate.call_args.args[1]['max_tokens'], 2048)
                self.assertEqual(engine.generate.call_args.args[1]['temperature'], 0.7)
                self.assertEqual(engine.generate.call_args.args[1]['top_p'], 0.8)
                self.assertEqual(engine.generate.call_args.args[1]['top_k'], 20)
                self.assertEqual(engine.generate.call_args.args[1]['seed'], 42)
                self.assertTrue(all(len(items) == 1 for items in attempts.values()))
                self.assertEqual(rows[0]['triples'], block)
                self.assertFalse(rows[0]['fallback_to_raw'])
                self.assertTrue(rows[0]['extraction_recovered'])
                prompt_tokenizer = Mock()
                prompt_tokenizer.encode.side_effect = lambda text, **kw: list(text.encode())
                prepared = prepare_generation_inputs('fcp', rows, prompt_tokenizer)[0]
                expected = build_reconstruction_prompt(block) + source['completion']
                self.assertEqual(bytes(prepared['ids']).decode(), expected)
                self.assertEqual(prompt_tokenizer.encode.call_count, 1)
                self.assertNotIn('triples', source)


    def test_empty_or_aborted_output_keeps_raw_fallback(self):
        """No facts means raw fallback; an engine abort is not a format repair."""
        from eval.query_guided_triple_extraction_pipeline import finalize_extraction_record
        for blocks, reason, finish in [([], 'no_complete_triples', 'stop'),
                                      ([], 'length', 'length'),
                                      (['fact'], 'unexpected_finish_reason', 'abort')]:
            with self.subTest(reason=reason):
                attempts = {'a': [dict(blocks=blocks, failure_reason=reason, finish_reason=finish)]}
                row = finalize_extraction_record({'context': 'original'}, ['a'], attempts)
                self.assertEqual(row['triples'], '')
                self.assertTrue(row['fallback_to_raw'])
                self.assertFalse(row['extraction_recovered'])
                self.assertEqual(row['context'], 'original')

    def test_empty_middle_chunk_does_not_discard_neighbors_or_normalize(self):
        """Preserve evidence order and exact bytes around empty chunks."""
        from eval.query_guided_triple_extraction_pipeline import finalize_extraction_record
        attempts = {
            'a': [dict(blocks=['First', 'first'], failure_reason='length', finish_reason='length')],
            'b': [dict(blocks=[], failure_reason='no_complete_triples', finish_reason='stop')],
            'c': [dict(blocks=['First', 'Last'], failure_reason=None, finish_reason='stop')]}
        row = finalize_extraction_record({}, ['a', 'b', 'c'], attempts)
        self.assertEqual(row['triples'], 'First\nfirst\nLast')
        self.assertTrue(row['extraction_recovered'])
        self.assertTrue(row['output_exhausted'])
        self.assertFalse(row['fallback_to_raw'])


class StressSelection(unittest.TestCase):
    """Protect full-data coverage and the runtime gate used by the larger stress run."""

    def test_full_input_preserves_order_and_excludes_labels(self):
        """Select every source ID once and pass only evidence/query/completion to models."""
        from smoke_fcp_stages import select_stress_rows
        source = [dict(source_id=str(i), context='x' * (20-i), question='Q',
                       completion='A', answer='SECRET') for i in range(20)]
        full = select_stress_rows(source, 0)
        self.assertEqual([row['source_id'] for row in full], [str(i) for i in range(20)])
        self.assertTrue(all('answer' not in row for row in full))
        self.assertEqual(len(select_stress_rows(source, 5)), 5)
        with self.assertRaises(ValueError):
            select_stress_rows(source, 21)

    def test_runtime_gate_rejects_missing_answers(self):
        """A failed warmup must stop the full stress before any full-dataset generation."""
        from smoke_fcp_stages import validate_stage_outputs
        with self.assertRaises(AssertionError):
            validate_stage_outputs([dict(source_id='one')], [], [])


if __name__ == '__main__':
    unittest.main()
