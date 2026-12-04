"""Verify extraction/answer overlap, bounded batches and failure cleanup on CPU."""
import asyncio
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
