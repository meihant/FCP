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
            self.assertEqual(pipe.extraction_batch_size, 64)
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
        pipe = FCPPipeline(None, Tokenizer(), {0}, backend='hf', extractor=extractor)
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


if __name__ == '__main__':
    unittest.main()
