"""FCP-only packing, loss weighting, AdamW and recovery checks on CPU."""
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class FCPBackendTests(unittest.TestCase):
    def test_no_external_trainer(self):
        """Resolve FCP paths and create a config with all baseline imports blocked."""
        script = """
import sys
class BlockExternalTrainer:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'lmlm', 'baseline', 'pyrallis', 'wandb', 'trl', 'dulwich'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, BlockExternalTrainer())
from train import preprocessing, train, fcp_backend
preprocessing.configure_training_paths()
cfg = fcp_backend.build_training_configuration('fcp', 3, 'test', None, train)
assert cfg['objective'] == 'causal_reconstruction'
assert 'not-a-checkout' not in str(sys.path)
"""
        with tempfile.TemporaryDirectory() as root:
            env = dict(os.environ, FCP_WORK_DIR=root, DOC8K_ROOT=root,
                       FCP_COLMLM_SRC='/not-a-checkout', FCP_RUNTIME_CONFIG='')
            subprocess.run([sys.executable, '-B', '-c', script], env=env, check=True,
                           cwd=Path(__file__).resolve().parents[2])

    def test_fragment_positions_and_masks(self):
        """Start every fragment at zero without adding padding or prefix targets."""
        from train.fcp_backend import ReconstructionCollator
        from train.train import validate_training_sample
        first = dict(input_ids=[1, 2, 3, 1, 4], labels=[-100, -100, 3, -100, 4],
                     seq_lengths=[3, 2], fact_start_label_mask=[0]*5, answer_content_mask=[0]*5)
        validate_training_sample(first)
        collate = ReconstructionCollator(5)
        result = collate([first, dict(input_ids=[1, 5], labels=[-100, 5], seq_lengths=[2])])
        self.assertEqual(result['position_ids'].tolist(), [[0, 1, 2, 0, 1, 0, 1]])
        self.assertEqual(result['labels'].tolist(), [[-100, -100, 3, -100, 4, -100, 5]])
        with self.assertRaises(ValueError):
            collate([dict(first, seq_lengths=[3])])
        with self.assertRaises(ValueError):
            validate_training_sample(dict(first, labels=[-100, -100, 3, 1, 4]))

    def test_local_architecture_needs_no_pretrained_weights(self):
        """Build a tiny BF16 model from a config file alone on the CPU."""
        import torch
        from transformers import LlamaConfig
        from train import fcp_backend
        with tempfile.TemporaryDirectory() as root:
            LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1
                        ).save_pretrained(root)
            config = fcp_backend.build_training_configuration('fcp', 3, root, root, None)
            self.assertEqual(config['attention_backend'], 'flash_attention_2')
            config['attention_backend'] = 'eager'
            model = fcp_backend.build_model(config)
            self.assertEqual(model.get_input_embeddings().weight.dtype, torch.bfloat16)
            self.assertEqual(model.config.vocab_size, 32)

    def test_token_weighted_update_and_resume(self):
        """Compare unequal microbatches against one explicit shifted CE reference."""
        import torch
        from accelerate import Accelerator
        from transformers import LlamaConfig, LlamaForCausalLM
        from train import fcp_backend as backend
        from train.train import hash_training_state

        torch.manual_seed(42)
        acc = Accelerator(cpu=True)
        cfg = backend.build_training_configuration('fcp', 4, 'test', None, None)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=1, num_attention_heads=2,
                             num_key_value_heads=1, use_cache=False)
        config._attn_implementation = 'eager'
        initial = LlamaForCausalLM(config)
        model = copy.deepcopy(initial)
        trainer = backend.ReconstructionTrainer(cfg, model, 0, acc)
        batches = [backend.ReconstructionCollator(8)([dict(input_ids=tokens,
                   labels=[-100, -100]+tokens[2:], seq_lengths=[len(tokens)])])
                   for tokens in ([1, 2, 4], [1, 7, 3, 5, 8])]
        losses = []
        for batch in batches:
            logits = initial(input_ids=batch['input_ids'], position_ids=batch['position_ids']).logits
            losses.append(torch.nn.functional.cross_entropy(
                logits[0, :-1], batch['labels'][0, 1:], reduction='sum'))
        reference = sum(losses) / 4
        reference.backward()
        norm = torch.nn.utils.clip_grad_norm_(initial.parameters(), cfg['max_grad_norm'])
        stats = trainer.train_step(batches)
        self.assertAlmostEqual(stats['ntp_loss'], reference.item(), places=5)
        self.assertAlmostEqual(stats['grad_norm'], norm.item(), places=5)
        self.assertEqual(stats['num_trainable_tokens'], 4)
        self.assertEqual(trainer.lr_scheduler.get_last_lr()[0], cfg['learning_rate']/cfg['warmup_steps'])
        for expected, actual in zip(initial.parameters(), model.parameters(), strict=True):
            moment = trainer.optimizer.state[actual]['exp_avg']
            torch.testing.assert_close(moment, expected.grad * (1 - cfg['adam_betas'][0]))

        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            restored = LlamaForCausalLM.from_pretrained(folder, attn_implementation='eager')
            restored.train()
            resumed = backend.ReconstructionTrainer(cfg, restored, 0, acc)
            resumed.optimizer.load_state_dict(copy.deepcopy(trainer.optimizer.state_dict()))
            resumed.lr_scheduler.load_state_dict(trainer.lr_scheduler.state_dict())
            for worker in (trainer, resumed):
                worker.train_step(batches)
            def digest(worker):
                return hash_training_state(worker.model, worker.optimizer, worker.lr_scheduler)
            self.assertEqual(digest(trainer), digest(resumed))
