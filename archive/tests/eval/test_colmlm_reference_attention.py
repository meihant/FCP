"""Check numerical reference attention without changing production SDPA."""
import ast
from contextlib import contextmanager
from pathlib import Path
import unittest
import torch
from torch.nn import functional as F

source = Path(__file__).resolve().parents[3] / 'baseline/colmlm/retrieval_validation.py'
module = ast.parse(source.read_text())
node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'precise_attention_accumulation')
namespace = dict(torch=torch, contextmanager=contextmanager)
exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
precise_attention_accumulation = namespace['precise_attention_accumulation']

class ReferenceAttention(unittest.TestCase):
    """Exercise real attention, masks, cached prefixes and context restoration."""

    def test_masked_cached_prefix_matches_full_prefix(self):
        """Inputs: padded causal prefixes. Outputs: identical final-token attention."""
        torch.manual_seed(42)
        q = torch.randn(2, 4, 11, 8)
        k, v = torch.randn_like(q), torch.randn_like(q)
        mask = torch.ones(11, 11, dtype=torch.bool).tril()[None, None].expand(2, 1, -1, -1).clone()
        mask[0, :, :, :3] = False
        with precise_attention_accumulation():
            full = F.scaled_dot_product_attention(q, k, v, mask)
            cached = F.scaled_dot_product_attention(q[:, :, -1:], k, v, mask[:, :, -1:])
        torch.testing.assert_close(full[:, :, -1:], cached, atol=1e-6, rtol=1e-6)
        self.assertEqual(full.dtype, torch.float32)

    def test_float_mask_and_gqa_preserve_reference(self):
        """Inputs: grouped queries and additive mask. Outputs: FP64 reference rounded to FP32."""
        q = torch.randn(2, 4, 3, 8)
        k, v = torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8)
        mask = torch.zeros(2, 1, 3, 5); mask[..., 0] = float('-inf')
        expected = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), mask.double(), scale=.2, enable_gqa=True).float()
        with precise_attention_accumulation():
            result = F.scaled_dot_product_attention(q, k, v, mask, scale=.2, enable_gqa=True)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_production_dtype_and_exception_restore(self):
        """Inputs: non-FP32 call and exception. Outputs: unmodified dispatch and restoration."""
        original = F.scaled_dot_product_attention
        q = torch.randn(1, 2, 3, 8, dtype=torch.float64)
        expected = original(q, q, q, is_causal=True)
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with precise_attention_accumulation():
                torch.testing.assert_close(F.scaled_dot_product_attention(q, q, q, is_causal=True), expected, atol=0, rtol=0)
                raise RuntimeError('intentional')
        self.assertIs(F.scaled_dot_product_attention, original)

if __name__ == '__main__':
    unittest.main()
