"""HuggingFace-based generation with retrieval for lm-asker and lmlm-retriever.

Mirrors vllm_asker_generate.py / vllm_retriever_generate.py but drives
generation through transformers' model.generate() via lmlm.generate.
{AskerGenerator, RetrieverGenerator}. Both methods then share the same
HF decode path and cross-segment DynamicCache reuse, so per-token
latency differences come only from:
  - asker:   sentence-transformer encode + FAISS search per retrieval
  - retriever: 1-token forward (re-using KV cache) + FAISS search per retrieval

Per-record JSONL fields match the vllm versions:
    prompt, text, num_retrievals, failed_retrievals,
    total_tokens, valid_tokens, gen_time_s

Usage:
    PYTHONPATH=src uv run src/lmlm/eval/hf_generate.py \\
        --config_path src/lmlm/eval/configs/generate/asker_factscore.yaml \\
        --model_type asker --batch_size 1 ...
"""

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyrallis
import torch
from loguru import logger
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    LogitsProcessor,
    LogitsProcessorList,
    StoppingCriteriaList,
)
from transformers.generation.stopping_criteria import EosTokenCriteria

from annotation.training.dataset_utils import (
    FACT_START_TOKEN,
    QUESTION_START_TOKEN,
    QUESTION_END_TOKEN,
)
from common import register_pyrallis_encoders
from lmlm.eval._utils import count_content_tokens, load_prompts
from lmlm.generate import (
    AskerGenerator,
    ForbidTokensLogitsProcessor,
    GenerationResult,
    RetrievalConfig,
    RetrieverGenerator,
)
from lmlm.index.asker_index import AskerIndex
from lmlm.index.core import SearchResult
from lmlm.index.index_loading_config import DbResolutionConfig, IndexLoadConfig
from lmlm.index.loader import load_index
from lmlm.index.retriever_index import RetrieverIndex
from lmlm.colmlm.checkpoint import load_retriever_checkpoint

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# Adapters: wrap a LargeScaleIndex so it satisfies the AskerIndex /
# RetrieverIndex interfaces expected by lmlm.generate.{Asker,Retriever}Generator.
# ---------------------------------------------------------------------------

class _LargeScaleAskerAdapter:
    """Encodes a question with a sentence-transformer and forwards to the
    LargeScale index. Exposes search_by_question(question, top_k, similarity_threshold).
    """

    def __init__(self, index, encoder) -> None:
        self._index = index
        self._encoder = encoder
        # Per-phase latency, set on each search_by_question call (read by the
        # AskerGenerator for the efficiency decomposition).
        self.last_encode_s = 0.0
        self.last_search_s = 0.0

    def search_by_question(
            self,
            question: str,
            top_k: int = 1,
            similarity_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        t0 = time.perf_counter()
        vec = self._encoder.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=1,
            show_progress_bar=False,
        ).astype(np.float32)
        t1 = time.perf_counter()
        results = self._index.search(vec, top_k=top_k, similarity_threshold=similarity_threshold)
        self.last_encode_s = t1 - t0
        self.last_search_s = time.perf_counter() - t1
        return results[0] if results else []


class _KVCacheRetrieverGenerator(RetrieverGenerator):
    """RetrieverGenerator with proper KV-cache reuse across segments.

    The base class' invariant is `cache_len == len(all_token_ids) - 1` after
    each segment, so that the next `model.generate()` sees one un-prefilled
    token and HF's prepare_inputs_for_generation slices cleanly. The base
    AskerGenerator keeps that invariant; the base RetrieverGenerator breaks
    it because `_perform_retrieval` forwards the trigger `<FACT>` token into
    the cache (cache_len → len), then `_forward_tokens` extends by all A
    injection tokens (cache_len → new_len), which makes the *next*
    `model.generate()` call hit cache_len == input_len and crash with
    `IndexError: index -1 is out of bounds for dimension 0 with size 0`
    in transformers' `_cache_dependant_input_preparation`.

    Fix: forward only the first A-1 of the A injection tokens, leaving the
    last one un-cached. The next generate() picks it up as a single new
    prefill token. This preserves single-token forward per `<FACT>` (the
    whole point of the HF retriever path) instead of falling back to a
    full re-prefill.
    """

    def _forward_tokens(self, token_ids, past_key_values, device):
        if len(token_ids) <= 1:
            return
        super()._forward_tokens(token_ids[:-1], past_key_values, device)


class _ContentTokenForceEosProcessor(LogitsProcessor):
    """Forces EOS once `target` content tokens have been generated since
    `prompt_len`.

    Content tokens skip from <FACT> (inclusive) to the retrieval-scaffolding
    close token (inclusive). In the v2 modeling format that close token is
    </FACT> (there is no </ANSWER>); the caller passes the appropriate id.
    Used to cap content output for fair latency comparison: asker and retriever
    differ in how much non-content scaffolding they emit per retrieval, so a raw
    `max_new_tokens` cap leaves their content yields uneven.
    """

    def __init__(self, prompt_len: int, target: int,
                 fact_start_id: int, fact_end_id: int, eos_id: int):
        self.prompt_len = prompt_len
        self.target = target
        self.fact_start_id = fact_start_id
        self.fact_end_id = fact_end_id
        self.eos_id = eos_id

    def _count(self, ids: list[int]) -> int:
        return count_content_tokens(
            ids,
            fact_start_id=self.fact_start_id,
            fact_end_id=self.fact_end_id,
        )

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_ids = input_ids[0, self.prompt_len:].tolist()
        if self._count(gen_ids) >= self.target:
            mask = torch.full_like(scores, float("-inf"))
            mask[:, self.eos_id] = 0.0
            return mask
        return scores


class _ContentCapMixin:
    """Adds a content-token cap to LMLMGenerator subclasses.

    Tracks `_prompt_len` per call and injects `_ContentTokenForceEosProcessor`
    into the logits-processor list of `_call_generate`. When the cap is hit,
    EOS is forced; the outer generate() loop then exits via its existing
    `if last_token == eos_id: break` branch.

    Note: cap is on *content* tokens; ensure `max_new_tokens` is large enough
    that the slower-content-yielding method (asker) can reach the cap.
    """

    def __init__(self, *args, max_content_tokens: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_content_tokens = max_content_tokens

    def _call_generate(self, input_ids, max_new_tokens, forbidden_ids, trigger_ids, past_key_values):
        stopping_criteria = StoppingCriteriaList()
        active_triggers = list(t for t in trigger_ids if t not in forbidden_ids)
        # When the cap is active, also stop on real EOS. Passing a custom
        # EosTokenCriteria suppresses transformers' default EOS criterion,
        # so without this our forced EOS would not actually halt generate().
        eos_id = self.tokenizer.eos_token_id
        stop_ids = list(active_triggers)
        if self.max_content_tokens is not None and eos_id is not None and eos_id not in stop_ids:
            stop_ids.append(eos_id)
        if stop_ids:
            stopping_criteria.append(EosTokenCriteria(eos_token_id=stop_ids))

        logits_processor = LogitsProcessorList()
        if forbidden_ids:
            logits_processor.append(ForbidTokensLogitsProcessor(forbidden_ids))
        if self.max_content_tokens is not None:
            logits_processor.append(_ContentTokenForceEosProcessor(
                prompt_len=self._prompt_len,
                target=self.max_content_tokens,
                fact_start_id=self.ann_ids.fact_start,
                # v2 format closes retrieval scaffolding with </FACT> (no
                # </ANSWER>); the in-text fact span after </FACT> is content.
                fact_end_id=self.ann_ids.fact_end,
                eos_id=eos_id,
            ))

        with torch.no_grad():
            output = self.model.generate(
                input_ids=input_ids,
                generation_config=self.generation_config,
                max_new_tokens=max_new_tokens,
                stopping_criteria=stopping_criteria,
                logits_processor=logits_processor,
                past_key_values=past_key_values,
            )
        return output

    def generate(self, prompt: str) -> GenerationResult:
        self._prompt_len = self._tokenize_prompt(prompt).shape[1]
        return super().generate(prompt)


class _CappedAskerGenerator(_ContentCapMixin, AskerGenerator):
    pass


class _CappedRetrieverGenerator(_ContentCapMixin, _KVCacheRetrieverGenerator):
    pass


class _LargeScaleRetrieverAdapter:
    """Adapts a 1-D query vector → list[SearchResult] (single-query),
    matching what RetrieverGenerator._perform_retrieval expects after
    self.index.search(query_vector, ...)."""

    def __init__(self, index) -> None:
        self._index = index

    def search(
            self,
            query_vector: np.ndarray,
            top_k: int = 1,
            similarity_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        if query_vector.ndim == 1:
            query_vector = query_vector[None, :]
        results = self._index.search(
            query_vector, top_k=top_k, similarity_threshold=similarity_threshold,
        )
        return results[0] if results else []


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class HFGenerateConfig:
    model_type: str  # "asker" or "retriever"

    model_path: str
    index_path: Path
    prompts_path: Path
    output_path: Path

    # Model
    device: str = "cuda:0"
    torch_dtype: str = "bfloat16"
    attn_implementation: Optional[str] = "flash_attention_2"
    trust_remote_code: bool = False

    # Generation
    max_new_tokens: int = 256
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0
    # Optional content-token cap. When set, generation is forced to EOS
    # once the count of non-scaffolding tokens (skipping <FACT>...</ANSWER>
    # ranges) reaches this value. Use to align content output between asker
    # and retriever for fair latency comparison. Make sure `max_new_tokens`
    # is large enough that the slower method can reach the cap.
    max_content_tokens: Optional[int] = None

    # Retrieval
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None
    max_retrievals: Optional[int] = None

    # Index loading
    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)

    # Encoder for asker when index is LargeScale (ignored for AskerIndex / retriever)
    encoder_model: str = "jinaai/jina-embeddings-v5-text-nano"
    encoder_dim: int = 512
    encoder_dtype: str = "float32"

    batch_size: int = 1  # kept for API symmetry; HF loop is per-prompt anyway

    # vLLM-only fields kept here so configs written for vllm_*_generate.py
    # parse without error. They are ignored by this script.
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.8
    max_model_len: Optional[int] = None
    seed: int = 42
    max_turns: int = 100
    hf_device: Optional[str] = None  # alias for `device` from retriever YAML
    retrieval_workers: int = 4
    no_retrieval: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _torch_dtype(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[name]


def _build_generation_config(cfg: HFGenerateConfig, tokenizer) -> GenerationConfig:
    do_sample = cfg.temperature > 0.0
    return GenerationConfig(
        do_sample=do_sample,
        max_new_tokens=cfg.max_new_tokens,
        temperature=cfg.temperature if do_sample else 1.0,
        top_p=cfg.top_p,
        repetition_penalty=cfg.repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )


def _load_asker_generator(cfg: HFGenerateConfig) -> AskerGenerator:
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_path, trust_remote_code=cfg.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_path,
        dtype=_torch_dtype(cfg.torch_dtype),
        trust_remote_code=cfg.trust_remote_code,
        attn_implementation=cfg.attn_implementation,
    ).to(cfg.device)
    model.eval()
    logger.info(f"Asker model loaded on {cfg.device}")

    raw_index = load_index(cfg.index_path, cfg.index)
    if isinstance(raw_index, AskerIndex):
        index = raw_index
        logger.info(f"AskerIndex loaded: {raw_index.size} entries")
    else:
        from lmlm.sentence_transformer_utils import load_sentence_transformer
        logger.info(f"Loaded {type(raw_index).__name__} — wrapping with encoder {cfg.encoder_model}")
        encoder = load_sentence_transformer(
            cfg.encoder_model,
            device=cfg.index.encoder_device,
            model_kwargs={"dtype": cfg.encoder_dtype},
            truncate_dim=cfg.encoder_dim,
        )
        index = _LargeScaleAskerAdapter(raw_index, encoder)
        logger.info("LargeScaleAskerAdapter ready")

    gen_cfg = _build_generation_config(cfg, tokenizer)
    ret_cfg = RetrievalConfig(
        retrieval_top_k=cfg.retrieval_top_k,
        similarity_threshold=cfg.similarity_threshold,
        max_retrievals=cfg.max_retrievals,
    )
    return _CappedAskerGenerator(
        model=model, tokenizer=tokenizer, index=index,
        generation_config=gen_cfg, retrieval_config=ret_cfg,
        max_content_tokens=cfg.max_content_tokens,
    )


def load_retriever_generator(
        model_path: str,
        index_path: str | Path,
        *,
        db_path: Optional[str | Path] = None,
        use_sqlite_id_mapping: bool = False,
        nprobe: Optional[int] = None,
        device: str = "cuda:0",
        torch_dtype: str = "bfloat16",
        attn_implementation: Optional[str] = "flash_attention_2",
        trust_remote_code: bool = False,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        retrieval_top_k: int = 1,
        similarity_threshold: Optional[float] = None,
        max_retrievals: Optional[int] = None,
        max_content_tokens: Optional[int] = None,
) -> RetrieverGenerator:
    """Load a ready-to-use Co-LMLM retriever generator from a model + index on disk.

    Convenience factory behind the README Quick Start. Loads the checkpoint and the
    FAISS index (transparently wrapping a large-scale index for the generator) and
    returns a generator whose ``.generate(prompt)`` performs retrieval-augmented
    decoding: whenever the model emits ``<FACT>`` it queries the index and splices the
    retrieved value in as ``<FACT>value</FACT>``.

    Entry resolution runs single-process, so this is safe to call from a notebook or
    REPL. For the FineWeb-Edu + Wikipedia index, pass ``use_sqlite_id_mapping=True``
    (its faiss-id mapping ships as a ``.db``) and export ``LMLM_FAISS_MMAP=1`` to
    memory-map the FAISS file instead of loading it fully into RAM.
    """
    ckpt = load_retriever_checkpoint(
        checkpoint_path=str(model_path),
        torch_dtype=_torch_dtype(torch_dtype),
        trust_remote_code=trust_remote_code,
        attn_implementation=attn_implementation,
        device=device,
    )
    index_cfg = IndexLoadConfig(
        db_path=Path(db_path) if db_path is not None else None,
        use_sqlite_id_mapping=use_sqlite_id_mapping,
        nprobe=nprobe,
        db_resolution_config=DbResolutionConfig(num_json_workers=0),
    )
    raw_index = load_index(Path(index_path), index_cfg)
    index = raw_index if isinstance(raw_index, RetrieverIndex) else _LargeScaleRetrieverAdapter(raw_index)

    do_sample = temperature > 0.0
    gen_cfg = GenerationConfig(
        do_sample=do_sample,
        max_new_tokens=max_new_tokens,
        temperature=temperature if do_sample else 1.0,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        pad_token_id=ckpt.tokenizer.pad_token_id,
        eos_token_id=ckpt.tokenizer.eos_token_id,
    )
    ret_cfg = RetrievalConfig(
        retrieval_top_k=retrieval_top_k,
        similarity_threshold=similarity_threshold,
        max_retrievals=max_retrievals,
    )
    return _CappedRetrieverGenerator(
        model=ckpt.model, tokenizer=ckpt.tokenizer, index=index,
        generation_config=gen_cfg, retrieval_config=ret_cfg,
        max_content_tokens=max_content_tokens,
    )


def _load_retriever_generator(cfg: HFGenerateConfig) -> RetrieverGenerator:
    ckpt = load_retriever_checkpoint(
        checkpoint_path=cfg.model_path,
        torch_dtype=_torch_dtype(cfg.torch_dtype),
        trust_remote_code=cfg.trust_remote_code,
        attn_implementation=cfg.attn_implementation,
        device=cfg.device,
    )
    logger.info(f"Retriever model loaded on {cfg.device}")

    raw_index = load_index(cfg.index_path, cfg.index)
    if isinstance(raw_index, RetrieverIndex):
        index = raw_index
        logger.info(f"RetrieverIndex loaded: {raw_index.size} entries")
    else:
        index = _LargeScaleRetrieverAdapter(raw_index)
        logger.info(f"LargeScaleRetrieverAdapter ready ({type(raw_index).__name__})")

    gen_cfg = _build_generation_config(cfg, ckpt.tokenizer)
    ret_cfg = RetrievalConfig(
        retrieval_top_k=cfg.retrieval_top_k,
        similarity_threshold=cfg.similarity_threshold,
        max_retrievals=cfg.max_retrievals,
    )
    return _CappedRetrieverGenerator(
        model=ckpt.model, tokenizer=ckpt.tokenizer, index=index,
        generation_config=gen_cfg, retrieval_config=ret_cfg,
        max_content_tokens=cfg.max_content_tokens,
    )


def _count_valid_tokens(generator, result: GenerationResult, prompt_len: int) -> int:
    """Content-only token count: skips the model-emitted retrieval scaffolding
    plus the injected retrieved answer.

    Implementation (v2 format): skip from <FACT> (inclusive) to </FACT>
    (inclusive), which covers both:
      - asker:    <FACT>...question...</QUESTION>answer</FACT>
      - retriever: <FACT>answer</FACT>
    The in-text fact span after </FACT> is counted as content.
    """
    new_ids = result.token_ids[prompt_len:]
    return count_content_tokens(
        new_ids,
        fact_start_id=generator.ann_ids.fact_start,
        fact_end_id=generator.ann_ids.fact_end,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(cfg: HFGenerateConfig) -> None:
    if cfg.model_type not in ("asker", "retriever"):
        raise ValueError(f"model_type must be 'asker' or 'retriever', got {cfg.model_type!r}")

    # Accept hf_device (from colmlm_factscore.yaml) as an alias for device
    if cfg.hf_device:
        cfg.device = cfg.hf_device

    logger.info(f"Model type: {cfg.model_type}")
    logger.info(f"Model path: {cfg.model_path}")
    logger.info(f"Prompts:    {cfg.prompts_path}")
    logger.info(f"Index:      {cfg.index_path}")

    prompts = load_prompts(cfg.prompts_path)
    logger.info(f"Loaded {len(prompts)} prompts")

    if cfg.model_type == "asker":
        generator = _load_asker_generator(cfg)
    else:
        generator = _load_retriever_generator(cfg)

    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)

    with cfg.output_path.open("w") as f:
        for prompt in tqdm(prompts, desc="Generating"):
            prompt_len = generator._tokenize_prompt(prompt).shape[1]

            t0 = time.perf_counter()
            result: GenerationResult = generator.generate(prompt)
            elapsed = time.perf_counter() - t0

            total_tokens = len(result.token_ids) - prompt_len
            valid_tokens = _count_valid_tokens(generator, result, prompt_len)

            record = {
                "prompt": prompt,
                "text": result.text,
                "num_retrievals": result.num_retrievals,
                "failed_retrievals": result.failed_retrievals,
                "retrieval_scores": [r.score for r in result.retrieved_entries],
                "total_tokens": total_tokens,
                "valid_tokens": valid_tokens,
                "gen_time_s": elapsed,
                "t_generate_s": result.t_generate_s,
                "t_encode_s": result.t_encode_s,
                "t_search_s": result.t_search_s,
                "gen_decoded_tokens": result.gen_decoded_tokens,
            }
            f.write(json.dumps(record) + "\n")
            f.flush()

    logger.info(f"Output saved to {cfg.output_path}")


if __name__ == "__main__":
    main()
