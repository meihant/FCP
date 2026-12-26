"""Check input prefetch preserves tensors, rank partitioning, resume and model RNG."""
import pickle
from pathlib import Path
import tempfile
import unittest


def validate_nonnegative_inputs(sample):
    """Reject corrupt fixture IDs. Inputs: sample. Outputs: exception for negative IDs."""
    if min(sample['input_ids']) < 0:
        raise ValueError('corrupt fixture')


class TrainingPrefetchTests(unittest.TestCase):
    def make_segment(self, directory, count=131):
        """Write varied sample fixtures. Inputs: directory/count. Outputs: manifest and rows."""
        rows = []
        for i in range(count):
            ids = [i + 1] * (3 + i % 5)
            rows.append(dict(input_ids=ids, labels=ids.copy(), seq_lengths=[len(ids)],
                fact_start_label_mask=[False]*len(ids), answer_content_mask=[False]*len(ids),
                rest_mask=[True]*len(ids), fact_positions=[], fact_to_question_idx=[],
                question_input_ids=[], question_seq_lengths=[], question_fact_q_positions=[],
                _source_rows=1, _source_tokens=i+1, _training_tokens=len(ids)))
        for i, sample in enumerate(rows):
            if i % 3 == 0:
                sample.update(fact_positions=[1], fact_to_question_idx=[0],
                              question_input_ids=[17,18], question_seq_lengths=[2],
                              question_fact_q_positions=[0])
        chunks = []
        path = Path(directory)/'samples.pkl'
        with path.open('wb') as stream:
            for group in (rows[:65], rows[65:]):
                chunks.append(dict(path=str(path), offset=stream.tell(), packs=len(group)))
                pickle.dump(group, stream)
        return dict(start_step=7, end_step=9, packs=count, chunks=chunks), rows

    def assert_nested_equal(self, left, right):
        """Compare prepared batches exactly. Inputs: nested results. Outputs: assertions."""
        import torch
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, list):
            self.assertEqual(len(left), len(right))
            for a,b in zip(left,right):
                self.assert_nested_equal(a,b)
        else:
            self.assertEqual(left,right)

    def test_prefetch_matches_synchronous_resume_and_keeps_rng(self):
        """Check process handoff and cursor. Inputs: uneven four-rank fixture. Outputs: exact parity."""
        import torch
        from train.train import PackedTrainingBatches, create_training_batch_loader
        with tempfile.TemporaryDirectory() as directory:
            segment, rows = self.make_segment(directory)
            consumed = []
            for rank in range(4):
                arguments = (segment, 7, rank, 4, 128, 32, 0, 8192)
                dataset = PackedTrainingBatches(*arguments, validator=validate_nonnegative_inputs)
                state = torch.get_rng_state().clone()
                sync = list(create_training_batch_loader(dataset,0,42+rank,False))
                worker = list(create_training_batch_loader(
                    PackedTrainingBatches(*arguments,validator=validate_nonnegative_inputs),1,42+rank,False))
                self.assertTrue(torch.equal(state,torch.get_rng_state()))
                self.assert_nested_equal(sync,worker)
                resumed = list(create_training_batch_loader(PackedTrainingBatches(
                    segment,8,rank,4,128,32,0,8192,validator=validate_nonnegative_inputs),1,42+rank,False))
                self.assert_nested_equal(sync[1:],resumed)
                consumed.extend(sync)
            self.assertEqual(sum(item['counts'][0] for item in consumed),len(rows))
            self.assertEqual(sum(item['counts'][1] for item in consumed),sum(r['_source_tokens'] for r in rows))

    def test_real_backend_configuration_accepts_objective_specific_ddp(self):
        """Decode official configs. Inputs: public objectives. Outputs: compatible DDP/question flags."""
        import importlib
        import os
        from unittest.mock import patch
        try:
            import lmlm.colmlm.config as upstream
        except ModuleNotFoundError as exc:
            if exc.name != 'lmlm':
                raise
            self.skipTest('Optional baseline trainer is not installed')
        from baseline.common.distributed_training import build_training_configuration, decode_configuration
        with patch.dict(os.environ, {'FCP_COLMLM_SRC':str(Path(upstream.__file__).parents[2])}):
            for name,expected in [('baseline.vanilla.train_model',False),
                                  ('baseline.kllm.train_model',False),('baseline.colmlm.train_model',True)]:
                config = decode_configuration(build_training_configuration(
                    'test', 3, Path('/tmp/config-only'), adapter=importlib.import_module(name)))
                self.assertEqual(config.training.ddp_find_unused_parameters,expected)
                self.assertEqual(config.training.use_q_grad_on_embeddings_only,expected)

    def test_worker_validation_errors_are_not_suppressed(self):
        """Propagate malformed input. Inputs: corrupt pickle fixture. Outputs: visible error."""
        from train.train import PackedTrainingBatches,create_training_batch_loader
        with tempfile.TemporaryDirectory() as directory:
            segment,rows=self.make_segment(directory)
            rows[0]['input_ids'][0]=-1
            path=Path(directory)/'bad.pkl'
            with path.open('wb') as stream:pickle.dump(rows,stream)
            segment['chunks']=[dict(path=str(path),offset=0,packs=len(rows))]
            dataset=PackedTrainingBatches(segment,7,0,4,128,32,0,8192,validator=validate_nonnegative_inputs)
            batches = iter(create_training_batch_loader(dataset, 1, 42, False))
            with self.assertRaisesRegex(ValueError, 'corrupt fixture'):
                next(batches)
            # Consume the prefetched tail so the worker can finish sending its tensors.
            self.assertEqual([batch['step'] for batch in batches], [8])

    def test_objective_controls_ddp_graph_checks(self):
        """Keep contrastive unused-parameter handling. Inputs: public adapters. Outputs: correct flags."""
        import importlib
        from train.train import training_requires_unused_parameter_detection
        for name,expected in [('train.train',False),('baseline.vanilla.train_model',False),
                              ('baseline.kllm.train_model',False),('baseline.colmlm.train_model',True)]:
            self.assertEqual(training_requires_unused_parameter_detection(importlib.import_module(name)),expected)


if __name__=='__main__':unittest.main()
