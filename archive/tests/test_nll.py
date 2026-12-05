"""Numerical likelihood tests using a tiny deterministic CPU model, without downloaded weights."""
import importlib.util
import math
from types import SimpleNamespace
import unittest

HAS_TORCH=importlib.util.find_spec('torch') is not None


@unittest.skipUnless(HAS_TORCH,'Install torch for numerical NLL tests')
class NLLTests(unittest.TestCase):
    """Check causal alignment, prefix masking, length normalization, and batching."""

    def setUp(self):
        """Create a tokenizer and analytically tractable next-token distribution."""
        import torch
        self.torch=torch
        class Tokenizer:
            """Map whitespace-separated integers to token IDs."""
            pad_token_id=0
            eos_token_id=0
            model_max_length=8
            def __call__(self,text,**kwargs):
                """Encode a whitespace-separated sequence of integer token IDs."""
                return {'input_ids':[int(value) for value in text.split()]}
        class Model:
            """Predict fixed probabilities [0.1, 0.2, 0.3, 0.4] at every position."""
            device='cpu'
            config=SimpleNamespace(max_position_embeddings=8)
            def __call__(self,input_ids,attention_mask):
                """Broadcast known log probabilities to the requested batch shape."""
                logits=torch.log(torch.tensor([.1,.2,.3,.4])).expand(*input_ids.shape,4)
                return SimpleNamespace(logits=logits)
        self.tokenizer=Tokenizer()
        self.model=Model()

    def test_prefix_masking_and_mean_answer_nll(self):
        """Only answer tokens contribute, independent of the prefix length and padding."""
        from archive.evaluation.nll import compute_conditional_token_nlls
        avg,total,count,_,tokens=compute_conditional_token_nlls(self.model,self.tokenizer,['1','0 0 0'],['2 3','1'])
        self.assertAlmostEqual(avg[0],(-math.log(.3)-math.log(.4))/2,places=6)
        self.assertAlmostEqual(total[1],-math.log(.2),places=6)
        self.assertEqual(count,[2,1])
        self.assertEqual([len(row) for row in tokens],[2,1])

    def test_candidate_batching_preserves_order(self):
        """Flattening and regrouping must not mix candidates from different prompts."""
        from archive.evaluation.nll import score_candidates_under_prefixes
        _,scores=score_candidates_under_prefixes(self.model,self.tokenizer,['1','2 2'],[[{'text':'1'},{'text':'3 3'}],[{'text':'2'}]],score_batch_size=1)
        self.assertAlmostEqual(scores[0][0]['avg_nll'],-math.log(.2),places=6)
        self.assertAlmostEqual(scores[0][1]['avg_nll'],-math.log(.4),places=6)
        self.assertAlmostEqual(scores[1][0]['avg_nll'],-math.log(.3),places=6)

    def test_json_candidate_list_is_parsed(self):
        """Serialized candidate lists must not silently become a single literal answer."""
        from archive.evaluation.nll import normalize_ppl_candidates
        rows = normalize_ppl_candidates('[{"text":"Paris"},{"text":"London"}]')
        self.assertEqual([row['text'] for row in rows], ['Paris', 'London'])

    def test_bfloat16_logits_use_float32_log_probabilities(self):
        """Low-precision model weights must not round away small answer-score differences."""
        from archive.evaluation.nll import compute_conditional_token_nlls
        torch = self.torch
        logits = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.bfloat16)
        class LowPrecisionModel:
            """Return fixed BF16 logits to isolate the score computation precision."""
            device = 'cpu'
            config = SimpleNamespace(max_position_embeddings=8)
            def __call__(self, input_ids, attention_mask):
                """Broadcast quantized model logits to each sequence position."""
                return SimpleNamespace(logits=logits.expand(*input_ids.shape, 4))
        scores, _, _, _, _ = compute_conditional_token_nlls(
            LowPrecisionModel(), self.tokenizer, ['1'], ['2'])
        expected = -torch.log_softmax(logits.float(), dim=-1)[2].item()
        self.assertAlmostEqual(scores[0], expected, places=6)

    def test_empty_and_overlong_answers_raise(self):
        """Unscorable answers cannot acquire an artificial zero NLL."""
        from archive.evaluation.nll import compute_conditional_token_nlls
        for prefix,answer in [('1',''),('','1'),('1','1 '*8)]:
            with self.assertRaises(ValueError):
                compute_conditional_token_nlls(self.model,self.tokenizer,[prefix],[answer])

    def test_left_truncation_retains_all_answer_tokens(self):
        """Long inputs retain the end of the prefix and all answer tokens."""
        from archive.evaluation.nll import compute_conditional_token_nlls
        _,_,counts,_,_=compute_conditional_token_nlls(self.model,self.tokenizer,['1 '*12],['2 3'])
        self.assertEqual(counts,[2])


if __name__=='__main__':
    unittest.main()
