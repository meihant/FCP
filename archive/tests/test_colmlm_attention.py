"""Regress the dense-question FA2 scratch bound without allocating large tensors."""
import types
import unittest
from unittest.mock import patch

import torch

from baseline.colmlm.attention import (
    create_bounded_mha_attention, install_bounded_mha_attention,
)


def reference_varlen_attention(q, k, v, cu_seqlens_q, cu_seqlens_k,
                              max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                              causal=True, window_size=(-1, -1), softcap=0.0,
                              alibi_slopes=None, return_attn_probs=False,
                              block_table=None):
    """Compute a CPU attention reference independently of head partitioning.

    Inputs: packed Q/K/V tensors and varlen sequence boundaries.
    Outputs: concatenated per-sequence causal attention with input gradients.
    """
    outputs = []
    for i in range(cu_seqlens_q.numel() - 1):
        query = q[cu_seqlens_q[i]:cu_seqlens_q[i + 1]].transpose(0, 1)
        key = k[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].transpose(0, 1)
        value = v[cu_seqlens_k[i]:cu_seqlens_k[i + 1]].transpose(0, 1)
        outputs.append(torch.nn.functional.scaled_dot_product_attention(
            query, key, value, is_causal=causal).transpose(0, 1))
    return torch.cat(outputs)


class BoundedAttentionTests(unittest.TestCase):
    def test_partition_preserves_forward_and_all_input_gradients(self):
        """Compare attention and backward for uneven head groups.

        Inputs: two variable-length sequences, five heads, float64 Q/K/V.
        Outputs: tight parity against unpartitioned CPU attention, including Q/K/V gradients.
        """
        generator = torch.Generator().manual_seed(42)
        inputs = [torch.randn(15, 5, 32, dtype=torch.float64, generator=generator,
                              requires_grad=True) for _ in range(3)]
        copies = [value.detach().clone().requires_grad_() for value in inputs]
        boundaries = torch.tensor([0, 7, 15], dtype=torch.int32)
        options = dict(cu_seqlens_q=boundaries, cu_seqlens_k=boundaries,
                       max_seqlen_q=8, max_seqlen_k=8)
        expected = reference_varlen_attention(*inputs, **options)
        wrapped = create_bounded_mha_attention(reference_varlen_attention,
                                               index_limit=(15 + 256) * 32 * 2)
        actual = wrapped(*copies, **options)
        gradient = torch.randn(expected.shape, generator=generator, dtype=torch.float64)
        expected.backward(gradient)
        actual.backward(gradient)
        torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
        for left, right in zip(inputs, copies):
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-12, atol=1e-12)

    def test_real_overflow_shape_partitions_27_and_5_heads(self):
        """Regress the actual failed shape using metadata-only tensors.

        Inputs: 136804 question tokens, 8488 sequences, 32 heads of dimension64.
        Outputs: two complete upstream calls, unchanged sequence/window/softcap arguments.
        """
        calls = []

        def capture_attention(q, k, v, cu_seqlens_q, cu_seqlens_k,
                              max_seqlen_q, max_seqlen_k, dropout_p=0.0,
                              window_size=(-1, -1), softcap=0.0):
            """Capture one kernel call. Inputs: attention tensors/options. Outputs: query-shaped tensor."""
            calls.append((q.shape[1], k.shape[1], v.shape[1], cu_seqlens_q,
                          window_size, softcap))
            return q

        q = torch.empty((136804, 32, 64), device='meta')
        boundaries = torch.empty(8489, dtype=torch.int32, device='meta')
        result = create_bounded_mha_attention(capture_attention)(
            q, q, q, boundaries, boundaries, 128, 128,
            window_size=(4096, 4096), softcap=50.0)
        self.assertEqual(result.shape, q.shape)
        self.assertEqual([c[:3] for c in calls], [(27, 27, 27), (5, 5, 5)])
        self.assertTrue(all(c[3] is boundaries and c[4:] == ((4096, 4096), 50.0)
                            for c in calls))

    def test_safe_mha_and_gemma_gqa_remain_upstream_calls(self):
        """Keep unaffected attention implementations and tensor identities intact.

        Inputs: safe MHA and Gemma-style four-query/one-KV head metadata tensors.
        Outputs: one unmodified upstream invocation for each; GQA is outside this repair.
        """
        calls = []

        def capture_attention(q, k, v, cu_seqlens_q):
            """Observe passthrough. Inputs: tensors/boundaries. Outputs: original query object."""
            calls.append((q, k, v, cu_seqlens_q))
            return q

        q = torch.empty((15, 4, 256), device='meta')
        kv = torch.empty((15, 1, 256), device='meta')
        boundaries = torch.empty(3, dtype=torch.int32, device='meta')
        exact_limit = (15 + 256) * 4 * 256
        self.assertIs(create_bounded_mha_attention(capture_attention, exact_limit)(
            q, q, q, boundaries), q)
        self.assertIs(create_bounded_mha_attention(capture_attention, 1)(
            q, kv, kv, boundaries), q)
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1][1], kv)

    def test_unsupported_oversized_calls_fail_before_dispatch(self):
        """Reject partitions that would change stochastic or auxiliary-output semantics.

        Inputs: oversized MHA with dropout, ALiBi, auxiliary outputs or paged cache.
        Outputs: explicit errors, including when even one head cannot fit the bound.
        """
        q = torch.empty((15, 4, 32), device='meta')
        boundaries = torch.empty(3, dtype=torch.int32, device='meta')
        options = dict(cu_seqlens_q=boundaries, cu_seqlens_k=boundaries,
                       max_seqlen_q=8, max_seqlen_k=8)
        wrapped = create_bounded_mha_attention(reference_varlen_attention,
                                               (15 + 256) * 32 * 2)
        for extra in ({'dropout_p': 0.1}, {'alibi_slopes': object()},
                      {'return_attn_probs': True}, {'block_table': object()}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                wrapped(q, q, q, **options, **extra)
        with self.assertRaisesRegex(ValueError, 'One attention head'):
            create_bounded_mha_attention(reference_varlen_attention, 1)(q, q, q, **options)

    def test_installation_is_idempotent_and_leaves_other_functions_intact(self):
        """Check process-local installation. Inputs: fake dependency. Outputs: one wrapper only."""
        other = object()
        dependency = types.SimpleNamespace(flash_attn_varlen_func=reference_varlen_attention,
                                           flash_attn_func=other)
        with patch.dict('sys.modules', flash_attn=dependency):
            install_bounded_mha_attention()
            first = dependency.flash_attn_varlen_func
            install_bounded_mha_attention()
            self.assertIs(dependency.flash_attn_varlen_func, first)
            self.assertIs(first.__wrapped__, reference_varlen_attention)
            self.assertIs(dependency.flash_attn_func, other)

    def test_entrypoint_installs_for_training_without_requiring_cuda_for_cpu_checks(self):
        """Keep CPU configuration checks usable with a CPU-only torch installation.

        Inputs: actual entrypoint with intercepted launch and attention installer.
        Outputs: installation before training, but no CUDA extension import for CPU/help modes.
        """
        from baseline.colmlm.train_model import train_colmlm_model
        for option in ('--check-imports', '--help', '-h', '--smoke', '--capacity-batch-size'):
            with self.subTest(option=option), patch('sys.argv', ['train_model.py', option]), \
                    patch('baseline.colmlm.attention.install_bounded_mha_attention') as install, \
                    patch('baseline.colmlm.train_model.train_baseline_model') as train:
                train_colmlm_model()
                self.assertEqual(install.call_count, int(option in ('--smoke', '--capacity-batch-size')))
                train.assert_called_once_with('colmlm')


if __name__ == '__main__':
    unittest.main()
