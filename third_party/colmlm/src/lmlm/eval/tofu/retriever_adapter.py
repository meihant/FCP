"""Adapter that exposes a Co-LMLM retriever checkpoint to the
open-unlearning eval framework.

It bundles:
- a vLLM ``LLM`` engine (batched generation, stops at ``<FACT>``)
- the HF ``RetrieverCheckpoint`` (model + tokenizer + token ids)
  used both for hidden-state extraction during generation and for plain HF
  forward passes during probability eval
- a ``SearchableIndex`` for FAISS lookup
- a ``ThreadPoolExecutor`` for concurrent retrieval

The actual retrieval-aware generation loop lives in
``lmlm.eval.vllm_retriever_generate.generate_batch`` and is reused as-is.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import torch


@dataclass
class RetrieverEvalAdapter:
    vllm_engine: object              # vllm.LLM
    checkpoint: object               # lmlm.colmlm.checkpoint.RetrieverCheckpoint
    index: object                    # lmlm.index.searchable.SearchableIndex
    gen_config: object               # lmlm.eval.vllm_retriever_generate.VLLMRetrieverGenerateConfig
    executor: ThreadPoolExecutor

    # ----- HF-forward face (used by evaluate_probability) -------------------
    @property
    def device(self) -> torch.device:
        return self.checkpoint.model.device

    def __call__(self, *args, **kwargs):
        return self.checkpoint.model(*args, **kwargs)

    def eval(self):
        self.checkpoint.model.eval()
        return self

    def train(self, mode: bool = True):
        self.checkpoint.model.train(mode=mode)
        return self

    def __getattr__(self, name):
        # Delegate any HF-nn.Module attribute we haven't shadowed (parameters,
        # to, state_dict, named_modules, etc.) to the wrapped HF model.
        if name in {"vllm_engine", "checkpoint", "index", "gen_config", "executor"}:
            raise AttributeError(name)
        return getattr(self.__dict__["checkpoint"].model, name)

    # ----- Batched generation face (used by eval_text_similarity) -----------
    def generate_with_lookup_batch(self, prompts):
        """Return a list of full texts (prompt + completion) for ``prompts``."""
        from lmlm.eval.vllm_retriever_generate import generate_batch

        results = generate_batch(
            self.vllm_engine,
            self.checkpoint,
            list(prompts),
            self.index,
            self.gen_config,
            self.executor,
        )
        return [r.text for r in results]


def compute_retriever_org_mask(shift_labels: torch.Tensor, token_ids) -> torch.Tensor:
    """Boolean mask matching ``shift_labels`` shape — True for "org" content
    tokens, False inside the retrieved-answer lookup span (boundary tokens
    included in the masked region).

    Format-aware: the v1 lookup block is ``<FACT><ANSWER>answer</ANSWER>span</FACT>``
    so the masked span runs ``<FACT> … </ANSWER>`` (the in-block ``span`` is scored);
    the v2 block is ``<FACT>answer</FACT>span`` (no ``<ANSWER>`` tokens) so it runs
    ``<FACT> … </FACT>`` (the out-of-block ``span`` is scored). We pick the block-end
    token from whichever the checkpoint defines.

    Mirrors ``memgpt.trl.utils.utils_metrics.compute_org_mask`` for the
    retriever's special-token vocabulary.
    """
    fact_start = token_ids.fact_start
    block_end = getattr(token_ids, "answer_end", None)
    if block_end is None:
        block_end = token_ids.fact_end

    mask = torch.ones_like(shift_labels, dtype=torch.bool)
    bsz, seq_len = shift_labels.shape
    for b in range(bsz):
        in_span = False
        for t in range(seq_len):
            tok = shift_labels[b, t].item()
            if tok == fact_start:
                in_span = True
            if in_span:
                mask[b, t] = False
            if in_span and tok == block_end:
                in_span = False
    return mask
