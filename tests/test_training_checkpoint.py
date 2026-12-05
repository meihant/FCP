"""Regress generation-cache validation and training checkpoint round trips."""
import tempfile
import unittest


class TrainingCheckpointTests(unittest.TestCase):
    def test_gemma_hybrid_cache_save_resume_preserves_training(self):
        """Reproduce invalid Gemma saving and verify the fix preserves updates.

        Inputs: a tiny random Gemma with the production training cache policy.
        Outputs: assertions on the original failure, logits, gradients, weights,
        generation settings, and a save/load/continued-update round trip.
        """
        import torch
        from transformers import Gemma3TextConfig, Gemma3ForCausalLM
        from train.train import configure_training_and_generation_cache

        torch.manual_seed(42)
        config = Gemma3TextConfig(vocab_size=64, hidden_size=32,
            intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, max_position_embeddings=8192,
            sliding_window=32, use_cache=False, cache_implementation='hybrid',
            bos_token_id=1, eos_token_id=2, pad_token_id=0)
        config._attn_implementation = 'eager'
        model = Gemma3ForCausalLM(config)
        ids = torch.tensor([[1, 4, 7, 9, 2]])
        before = model(ids, labels=ids)
        before.loss.backward()
        gradients = {name: p.grad.clone() for name, p in model.named_parameters()}
        model.zero_grad()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                model.save_pretrained(directory)
            settings = model.generation_config.to_dict()
            configure_training_and_generation_cache(model)
            self.assertFalse(model.config.use_cache)
            self.assertTrue(model.generation_config.use_cache)
            self.assertEqual(model.generation_config.cache_implementation, 'hybrid')
            settings['use_cache'] = True
            self.assertEqual(settings, model.generation_config.to_dict())
            after = model(ids, labels=ids)
            self.assertIsNone(after.past_key_values)
            torch.testing.assert_close(before.logits, after.logits, rtol=0, atol=0)
            after.loss.backward()
            for name, parameter in model.named_parameters():
                torch.testing.assert_close(gradients[name], parameter.grad, rtol=0, atol=0)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
            optimizer.step()
            optimizer.zero_grad()
            model.save_pretrained(directory)
            resumed = Gemma3ForCausalLM.from_pretrained(directory, attn_implementation='eager')
            configure_training_and_generation_cache(resumed)
            resumed.train()
            resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.0005)
            import copy
            resumed_optimizer.load_state_dict(copy.deepcopy(optimizer.state_dict()))
            for candidate, opt in ((model, optimizer), (resumed, resumed_optimizer)):
                output = candidate(ids, labels=ids)
                self.assertIsNone(output.past_key_values)
                output.loss.backward()
                opt.step()
            for left, right in zip(model.parameters(), resumed.parameters()):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            resumed.save_pretrained(directory)

    def test_llama_cache_policy_keeps_training_cache_disabled(self):
        """Check the shared policy remains valid for SmolLM2's model family.

        Inputs: tiny Llama architecture with training caching disabled.
        Outputs: assertions on saved and restored independent cache settings.
        """
        from transformers import LlamaConfig, LlamaForCausalLM
        from train.train import configure_training_and_generation_cache
        model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=16,
            intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
            num_key_value_heads=1, use_cache=False))
        configure_training_and_generation_cache(model)
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = LlamaForCausalLM.from_pretrained(directory)
            self.assertFalse(restored.config.use_cache)
            self.assertTrue(restored.generation_config.use_cache)


if __name__ == '__main__':
    unittest.main()
