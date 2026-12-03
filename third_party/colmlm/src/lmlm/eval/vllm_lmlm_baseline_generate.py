"""vLLM-based batched text generation for original LMLM (structured) baseline.

Replicates generate_with_lookup() from the original LMLM codebase but uses vLLM
for batched inference instead of sequential HuggingFace generation.  No imports
from the LMLM package are needed — the database retriever is implemented inline.

Two retriever modes (select via config):
  database_path set → LMLMDatabaseRetriever  (small JSON knowledge base)
  index_path set    → LargeIndexRetriever    (FAISS + jina-embeddings-v5-text-nano)

Generation loop:
1. (Optional) Prepend <|db_entity|> to each prompt to force a retrieval.
2. Generate with vLLM until <|db_return|> or EOS.
3. When <|db_return|> fires, extract entity+relationship from accumulated text,
   look up the value in the database, and inject value + <|db_end|>.
4. Continue until EOS or max_new_tokens.
5. Post-process: strip all <|db_entity|>...<|db_end|> blocks before saving.

The saved "text" field has DB blocks removed (clean continuation), while "raw_text"
keeps the original markup for debugging.  score_trex.py works unchanged on the
clean text.

Special tokens: <|db_entity|>  <|db_relationship|>  <|db_return|>  <|db_end|>

Usage:
    uv run python -m lmlm.eval.vllm_lmlm_baseline_generate \\
        --config_path src/lmlm/eval/configs/generate/lmlm_baseline_trex.yaml \\
        --model_path kilian-group/LMLM-llama2-382M \\
        --database_path /path/to/annotator_database.json \\
        --prompts_path output/eval/trex/trex_prompts_nXXXX.jsonl \\
        --output_path output/eval/trex/trex-generation-lmlm_structured-...jsonl

    uv run python -m lmlm.eval.vllm_lmlm_baseline_generate \\
        --config_path src/lmlm/eval/configs/generate/lmlm_baseline_retrieval_trex.yaml \\
        --model_path kilian-group/LMLM-llama2-382M \\
        --index_path /path/to/OPQ64__IVF65536__PQ64 \\
        --index.db_path /path/to/entries.db \\
        --prompts_path output/eval/trex/trex_prompts_nXXXX.jsonl \\
        --output_path output/eval/trex/trex-generation-lmlm_structured-...-LargeIndex.jsonl
"""

import json
import pickle
import re
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from lmlm import _faiss_preload  # noqa: F401  -- must precede `import faiss` when run as a script
import faiss
import numpy as np
import pyrallis
from loguru import logger
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

from common import register_pyrallis_encoders
from lmlm.eval._utils import decode_continuation, load_prompts
from lmlm.eval.fact_aware_logits import (
    FactAwareRepetitionLogitsProcessor,
    fact_penalty_sampling_kwargs,
)
from lmlm.index.index_loading_config import IndexLoadConfig

register_pyrallis_encoders()


# ---------------------------------------------------------------------------
# LMLM special token strings
# ---------------------------------------------------------------------------

_DB_START_TOKEN = "<|db_entity|>"
_DB_SEP_TOKEN = "<|db_relationship|>"
_DB_RETRIEVE_TOKEN = "<|db_return|>"
_DB_END_TOKEN = "<|db_end|>"

_EXTRACT_RE = re.compile(
    r"<\|db_entity\|>(.+?)<\|db_relationship\|>(.+?)<\|db_return\|>",
    re.DOTALL,
)
_DB_BLOCK_RE = re.compile(r"<\|db_entity\|>.*?<\|db_end\|>", re.DOTALL)


# Per-mode whitespace settings for the DB special tokens, keyed by the
# `db_token_leading_space` config value.  See VLLMLMLMBaselineGenerateConfig
# for what training distribution each mode corresponds to.
#   entity_prefix_space — leading space before an enforce_lookup <|db_entity|>
#   intra_token_space   — when True, a single leading space is prepended to the
#                         injected retrieved value (after <|db_return|>), matching
#                         training data that has a space there; when False the value
#                         is injected flush against <|db_return|> (SmolLM2/annotator-v2
#                         convention, whose BPE tokenizer round-trips cleanly).
_DB_SPACE_MODES: dict[str, tuple[bool, bool]] = {
    #                 entity_prefix, intra_token
    "true":          (True,  True),
    "false":         (False, False),
    "clean_space":   (False, True),
    "legacy_space":  (True,  True),
}


def _resolve_db_space_mode(mode) -> tuple[bool, bool]:
    """Resolve `db_token_leading_space` (str, or legacy bool) to its settings."""
    key = str(mode).strip().lower()  # bool True/False -> "true"/"false"
    if key not in _DB_SPACE_MODES:
        raise ValueError(
            f"Unknown db_token_leading_space={mode!r}; "
            f"expected one of {sorted(_DB_SPACE_MODES)}"
        )
    return _DB_SPACE_MODES[key]


# ---------------------------------------------------------------------------
# Retrievers
# ---------------------------------------------------------------------------

class LMLMDatabaseRetriever:
    """Sentence-transformer + FAISS retriever over LMLM structured KB triplets.

    Mirrors the TopkRetriever in the original LMLM codebase but is self-contained.
    Reuses the same cache format so pre-built indices are loaded transparently.
    """

    def __init__(
        self,
        database_path: Path,
        threshold: float = 0.0,
        cache_dir: Optional[Path] = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        from sentence_transformers import SentenceTransformer

        with database_path.open() as f:
            data = json.load(f)
        self.triplets: list[tuple[str, str, str]] = [tuple(t) for t in data["triplets"]]
        self.threshold = threshold

        self.encoder = SentenceTransformer(model_name)
        self.encoder = self.encoder.bfloat16().eval()

        # Cache path: same naming as the original LMLM codebase
        db_name = database_path.stem  # e.g. "trex11k-annotator_database"
        if cache_dir is None:
            cache_dir = database_path.parent.parent / "database_cache"
        cache_prefix = cache_dir / f"{db_name}_{len(self.triplets)}"
        index_file = cache_prefix.with_suffix(".index")
        mapping_file = Path(str(cache_prefix) + ".mapping")

        if index_file.exists() and mapping_file.exists():
            self._index = faiss.read_index(str(index_file))
            with mapping_file.open("rb") as f:
                self._id_to_triplet: dict[int, tuple] = pickle.load(f)
            logger.info(f"Loaded FAISS index from {index_file} ({len(self._id_to_triplet)} triplets)")
        else:
            logger.info(f"Building FAISS index for {len(self.triplets)} triplets...")
            self._build_index()
            cache_dir.mkdir(parents=True, exist_ok=True)
            faiss.write_index(self._index, str(index_file))
            with mapping_file.open("wb") as f:
                pickle.dump(self._id_to_triplet, f)
            logger.info(f"Saved FAISS index to {index_file}")

    def _normalize(self, text: str) -> str:
        return text.lower().replace("_", " ").strip()

    def _build_index(self) -> None:
        texts = [
            f"{self._normalize(e)} {self._normalize(r)}"
            for e, r, _ in self.triplets
        ]
        embeddings = self.encoder.encode(
            texts,
            batch_size=2048,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        dim = embeddings.shape[1]
        self._index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
        ids = np.arange(len(self.triplets))
        self._index.add_with_ids(embeddings.astype(np.float32), ids)
        self._id_to_triplet = {i: t for i, t in enumerate(self.triplets)}

    def retrieve(self, entity: str, relationship: str) -> Optional[str]:
        """Return the top-1 value for (entity, relationship), or None if below threshold."""
        query = f"{self._normalize(entity)} {self._normalize(relationship)}"
        q_emb = self.encoder.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        ).astype(np.float32)
        distances, indices = self._index.search(q_emb, 1)
        dist, idx = distances[0][0], indices[0][0]
        if idx >= 0 and dist >= self.threshold:
            return self._id_to_triplet[idx][2]
        return None


class LargeIndexRetriever:
    """FAISS large-index retriever using jina-embeddings-v5-text-nano.

    Used when index_path is set in the config instead of database_path.
    """

    def __init__(
        self,
        index_path: Path,
        index_config: IndexLoadConfig,
        encoder_model: str,
        encoder_dim: int,
        encoder_device: str,
        encoder_dtype: str,
        similarity_threshold: Optional[float],
    ) -> None:
        from lmlm.index.loader import load_index
        from lmlm.sentence_transformer_utils import load_sentence_transformer

        self._encoder = load_sentence_transformer(
            model_name=encoder_model,
            device=encoder_device,
            model_kwargs={"dtype": encoder_dtype},
            # Request flash-attention-2 for the jina query encoder (matches how
            # the index was built; ~faster on GPU). Needs encoder_dtype bf16/fp16
            # and the EuroBERT FA2 patch; load_sentence_transformer falls back to
            # sdpa if FA2 is unavailable (e.g. CPU encoding or fp32).
            config_kwargs={"_attn_implementation": "flash_attention_2"},
            truncate_dim=encoder_dim,
        )
        self._index = load_index(index_path, index_config)
        self._similarity_threshold = similarity_threshold
        logger.info(f"LargeIndex loaded: {self._index.total_vectors:,} vectors")

    def retrieve(self, entity: str, relationship: str) -> Optional[str]:
        query = (
            f"{entity.lower().replace('_', ' ').strip()} "
            f"{relationship.lower().replace('_', ' ').strip()}"
        )
        vec = self._encoder.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=1,
            show_progress_bar=False,
        ).astype(np.float32)
        results = self._index.search(
            vec, top_k=1, similarity_threshold=self._similarity_threshold
        )
        if results and results[0]:
            return results[0][0].text_value
        return None


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _extract_query(text: str) -> Optional[tuple[str, str]]:
    """Extract the last (entity, relationship) query from accumulated text."""
    matches = list(_EXTRACT_RE.finditer(text))
    if not matches:
        return None
    entity, relationship = matches[-1].groups()
    return entity.strip(), relationship.strip()


def _strip_db_blocks(text: str) -> str:
    """Remove complete and incomplete <|db_entity|>...<|db_end|> blocks."""
    text = _DB_BLOCK_RE.sub(" ", text)
    # Strip any incomplete block that never got a <|db_end|>
    text = re.sub(r"<\|db_entity\|>.*", " ", text, flags=re.DOTALL)
    # Remove any stray standalone tokens
    for tok in (_DB_START_TOKEN, _DB_SEP_TOKEN, _DB_RETRIEVE_TOKEN, _DB_END_TOKEN):
        text = text.replace(tok, "")
    return " ".join(text.split())


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class VLLMLMLMBaselineGenerateConfig:
    model_path: str
    prompts_path: Path
    output_path: Optional[Path]

    # --- Retriever (exactly one must be set) ---
    # JSON database mode
    database_path: Optional[Path] = None
    threshold: float = 0.0

    # LargeIndex mode
    index_path: Optional[Path] = None
    index: IndexLoadConfig = field(default_factory=IndexLoadConfig)
    encoder_model: str = "jinaai/jina-embeddings-v5-text-nano"
    encoder_dim: int = 512
    encoder_device: str = "cpu"
    encoder_dtype: str = "float32"
    similarity_threshold: Optional[float] = None

    # vLLM engine
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.9
    max_model_len: Optional[int] = None
    seed: int = 42
    trust_remote_code: bool = False
    dtype: str = "bfloat16"

    # Generation
    # max_new_tokens counts only content tokens; dblookup overhead is excluded.
    max_new_tokens: int = 32
    temperature: float = 0.0
    top_p: float = 1.0
    repetition_penalty: float = 1.0

    # Fact-aware repetition penalty: exempt the whole DB block
    # ``<|db_entity|>…<|db_end|>`` (the generated lookup query AND the injected
    # retrieved value) + the structural DB tokens from the repetition penalty,
    # so retrieved values can be copied into prose verbatim despite the penalty.
    # Mirrors colmlm / lm_asker. No-op when repetition_penalty == 1.0.
    fact_aware_repetition_penalty: bool = True

    # DB retrieval
    max_lookups: int = 1

    # Logit bias boosting DB special tokens (mirrors original set_logits_bias)
    use_logit_bias: bool = True
    logit_bias_strength: float = 2.0

    # Prepend <|db_entity|> to force a retrieval at the start of every prompt.
    # Default False (opt-in), matching the asker/retriever generators.
    enforce_lookup: bool = False

    # Training-time whitespace convention around DB special tokens.  String
    # mode (legacy bool true/false still accepted via _resolve_db_space_mode).
    # Each mode sets (a) whether an enforce_lookup <|db_entity|> is preceded by
    # a space and (b) whether one space is kept after each DB token:
    #   "true"         space before <|db_entity|>; one space after each token.
    #                  kilian-group/LMLM-llama2-* (SentencePiece).
    #   "false"        no space before <|db_entity|>; no space after
    #                  <|db_entity|>/<|db_relationship|>/<|db_return|>.
    #                  annotator-v2 LMLM_dwiki7.9M_clean (intra-span spaces
    #                  stripped), SmolLM2 BPE.
    #   "clean_space"  no space before <|db_entity|>; one space after each
    #                  token.  LMLM_dwiki7.9M_clean_space, SmolLM2 BPE.
    #   "legacy_space" space before <|db_entity|>; one space after each token
    #                  (same as "true").
    # See _DB_SPACE_MODES for the (prefix, intra) settings per mode.
    db_token_leading_space: str = "true"

    # Loop safety
    max_turns: int = 16
    batch_size: int = 64

    # Thread pool for concurrent DB lookups
    retrieval_workers: int = 4

    # Emit per-sample [DBG] trace logs for the first prompt in each batch
    debug_log: bool = False


# ---------------------------------------------------------------------------
# Batch generation with DB lookup
# ---------------------------------------------------------------------------

def generate_batch(
        llm: LLM,
        retriever: LMLMDatabaseRetriever | LargeIndexRetriever,
        prompts: list[str],
        config: VLLMLMLMBaselineGenerateConfig,
        executor: ThreadPoolExecutor,
) -> list[dict]:
    """Batched vLLM generation with inline LMLM database lookup.

    Returns a list of dicts with keys:
        prompt    — original prompt (no enforce_lookup prefix)
        text      — full text with DB blocks stripped (suitable for scoring)
        raw_text  — full text with DB markup intact (for debugging)
        num_lookups — number of successful DB lookups
    """
    tokenizer = llm.get_tokenizer()

    # Whitespace convention around DB special tokens (see _DB_SPACE_MODES).
    entity_prefix_space, intra_token_space = _resolve_db_space_mode(
        config.db_token_leading_space
    )

    db_start_id = tokenizer.convert_tokens_to_ids(_DB_START_TOKEN)
    db_sep_id = tokenizer.convert_tokens_to_ids(_DB_SEP_TOKEN)
    db_retrieve_id = tokenizer.convert_tokens_to_ids(_DB_RETRIEVE_TOKEN)
    db_end_id = tokenizer.convert_tokens_to_ids(_DB_END_TOKEN)
    eos_id = tokenizer.eos_token_id
    bos_id = tokenizer.bos_token_id

    stop_token_ids = [db_retrieve_id, eos_id]
    if bos_id is not None and bos_id != eos_id:
        stop_token_ids.append(bos_id)

    # Fact-aware repetition penalty: route through extra_args (built-in disabled)
    # when enabled; otherwise use vLLM's built-in penalty unchanged. The exempt
    # span is the whole DB block <|db_entity|>…<|db_end|>, which covers both the
    # generated lookup query (entity+relationship) and the injected value.
    # Exempt only the RETRIEVED VALUE span (<|db_return|>...<|db_end|>) from the
    # penalty, so the model can copy retrieved values verbatim. The query
    # (entity+relationship between <|db_entity|> and <|db_return|>) is NOT
    # exempted: the structured model emits the DB markup itself and, if the
    # query span were exempt, it would get stuck in degenerate
    # <|db_entity|>entity<|db_relationship|>... loops with nothing to penalize
    # the repetition. Structural DB tokens stay exempt (never penalized).
    rep_penalty, fact_extra = fact_penalty_sampling_kwargs(
        config.repetition_penalty,
        config.fact_aware_repetition_penalty,
        db_retrieve_id,
        db_end_id,
        [db_retrieve_id, db_end_id],
    )

    # Positive logit biases encourage generation of DB markup tokens
    base_logit_bias: dict[int, float] = {}
    if config.use_logit_bias:
        base_logit_bias = {
            db_start_id: config.logit_bias_strength * 2,
            db_sep_id: config.logit_bias_strength,
            db_retrieve_id: config.logit_bias_strength,
            db_end_id: config.logit_bias_strength,
        }

    n = len(prompts)
    active = [True] * n
    current_texts = list(prompts)
    # Token-space state (authoritative for generation): the model's ACTUAL generated ids
    # + injected ids, fed back each turn via TokensPrompt and never round-tripped through
    # text, so we reproduce EXACTLY what the model generated without re-tokenizing.
    token_ids: list[list[int]] = [tokenizer.encode(p, add_special_tokens=True) for p in prompts]

    def _rollback_tokens(idx: int) -> None:
        """Crop token_ids[idx] to just before its last <|db_entity|>."""
        seq = token_ids[idx]
        for j in range(len(seq) - 1, -1, -1):
            if seq[j] == db_start_id:
                del seq[j:]
                return

    def _gen_prompt(idx: int):
        return TokensPrompt(prompt_token_ids=token_ids[idx])

    total_new_tokens = [0] * n   # all tokens including dblookup overhead (safety ceiling)
    content_tokens = [0] * n     # tokens outside dblookup blocks (checked vs max_new_tokens)
    num_lookups = [0] * n
    temp_forbidden: list[set[int]] = [set() for _ in range(n)]

    _DBG = 0 if config.debug_log else -1  # index of the prompt to trace

    if config.debug_log:
        _test_str = f" {_DB_START_TOKEN} Victoria Police{_DB_SEP_TOKEN} Location{_DB_RETRIEVE_TOKEN} Victoria, Australia{_DB_END_TOKEN}"
        _test_ids = tokenizer.encode(_test_str, add_special_tokens=False)
        logger.info(f"[DBG] special-token round-trip check: {_test_str!r} → ids={_test_ids}")

    if config.enforce_lookup:
        for i in range(n):
            prefix = (" " if entity_prefix_space else "") + _DB_START_TOKEN
            current_texts[i] = prompts[i] + prefix
            token_ids[i].extend(tokenizer.encode(prefix, add_special_tokens=False))
            total_new_tokens[i] += len(
                tokenizer.encode(prefix, add_special_tokens=False)
            )
            # enforce_lookup prefix is overhead — content_tokens[i] unchanged
        if config.debug_log:
            logger.info(f"[DBG] enforce_lookup prefix appended | input tail: ...{current_texts[_DBG][-120:]!r}")

    # idx -> Future[str | None]  (value from DB, or None on failure)
    pending: dict[int, Future] = {}

    def _lookup(text: str) -> Optional[str]:
        """Synchronous retrieval; returns value string, or None if below threshold."""
        qr = _extract_query(text)
        if qr is None:
            return None
        entity, relationship = qr
        return retriever.retrieve(entity, relationship)

    for _turn in range(config.max_turns):
        # Phase 0: collect completed lookups
        completed = [idx for idx, f in pending.items() if f.done()]
        for idx in completed:
            future = pending.pop(idx)
            try:
                value: Optional[str] = future.result()
            except Exception as e:
                logger.warning(f"Prompt {idx}: DB lookup raised {e}")
                value = None

            if value is None:
                # Below similarity threshold — roll back the lookup span and continue
                # generating without an injection (mirrors colmlm behaviour).
                pos = current_texts[idx].rfind(_DB_START_TOKEN)
                if pos >= 0:
                    removed = current_texts[idx][pos:]
                    removed_tokens = len(tokenizer.encode(removed, add_special_tokens=False))
                    current_texts[idx] = current_texts[idx][:pos]
                    _rollback_tokens(idx)
                    total_new_tokens[idx] = max(0, total_new_tokens[idx] - removed_tokens)
                temp_forbidden[idx].add(db_start_id)
                if idx == _DBG:
                    logger.info(f"[DBG] phase0 lookup below threshold — rolled back | tail: ...{current_texts[idx][-120:]!r}")
            else:
                # Inject the retrieved value + <|db_end|>.  The authoritative
                # token stream (token_ids, below) applies the value's leading-space
                # convention via intra_token_space; the output text mirrors the value
                # without a duplicate leading space.  No trailing space after
                # <|db_end|> either: the model generates the post-<|db_end|>
                # continuation itself.
                injection = value + _DB_END_TOKEN
                current_texts[idx] += injection
                # token-space: the model emitted <|db_return|> as its stop token (no
                # trailing space in the ids); the injected value's leading-space
                # convention is controlled here (intra_token_space), then <|db_end|>.
                token_ids[idx].extend(tokenizer.encode(
                    (" " if intra_token_space else "") + value, add_special_tokens=False) + [db_end_id])
                total_new_tokens[idx] += len(
                    tokenizer.encode(injection, add_special_tokens=False)
                )
                num_lookups[idx] += 1
                # injection is overhead — content_tokens[idx] unchanged
                if idx == _DBG:
                    logger.info(f"[DBG] phase0 lookup injected | value={value!r} | tail: ...{current_texts[idx][-120:]!r}")

        # Phase 1: identify prompts ready for generation
        gen_indices: list[int] = []
        gen_prompts: list[str] = []
        gen_params: list[SamplingParams] = []

        for i in range(n):
            if not active[i] or i in pending:
                continue

            remaining_content = config.max_new_tokens - content_tokens[i]
            if remaining_content <= 0:
                active[i] = False
                continue

            lb = dict(base_logit_bias)
            for tid in temp_forbidden[i]:
                lb[tid] = -100.0
            lookups_exhausted = num_lookups[i] >= config.max_lookups
            if lookups_exhausted:
                # Forbid starting another lookup; remove positive biases that
                # would corrupt fact-span generation with markup tokens.
                lb[db_start_id] = -100.0
                lb[db_retrieve_id] = -100.0
                lb[db_sep_id] = 0.0
                lb[db_end_id] = 0.0

            # After a failed retrieval, generate only 1 token with db_start suppressed,
            # then re-enable (mirrors colmlm behaviour).
            if temp_forbidden[i]:
                effective_max_tokens = 1
            elif lookups_exhausted:
                effective_max_tokens = remaining_content
            else:
                effective_max_tokens = remaining_content + 128
            params = SamplingParams(
                n=1,
                temperature=config.temperature if config.temperature > 0 else 0.0,
                top_p=config.top_p,
                repetition_penalty=rep_penalty,
                max_tokens=effective_max_tokens,
                stop_token_ids=stop_token_ids,
                logit_bias=lb,
                extra_args=fact_extra,
            )
            gen_indices.append(i)
            gen_prompts.append(_gen_prompt(i))
            gen_params.append(params)

        if not gen_prompts and not pending:
            break

        # Phase 2: vLLM generation
        if gen_prompts:
            if _DBG in gen_indices:
                logger.info(f"[DBG] phase2 generate | turn={_turn} | lookups={num_lookups[_DBG]} | input tail: ...{current_texts[_DBG][-120:]!r}")
            outputs = llm.generate(gen_prompts, sampling_params=gen_params, use_tqdm=False)

            for idx, output in zip(gen_indices, outputs):
                gen_out = output.outputs[0]
                if not gen_out.token_ids:
                    active[idx] = False
                    continue

                # Keep the model's exact output — no normalization (token-space loop).
                generated_text = decode_continuation(tokenizer, list(gen_out.token_ids))
                total_new_tokens[idx] += len(gen_out.token_ids)
                current_texts[idx] += generated_text
                token_ids[idx].extend(list(gen_out.token_ids))
                temp_forbidden[idx].clear()
                if idx == _DBG:
                    logger.info(f"[DBG] phase2 output   | generated={generated_text!r} | finish={gen_out.finish_reason} stop={gen_out.stop_reason}")

                finish_reason = gen_out.finish_reason
                stop_reason = gen_out.stop_reason

                if finish_reason == "stop" and stop_reason == db_retrieve_id:
                    # Count only content tokens produced before the dblookup query.
                    # When enforce_lookup prepended <|db_entity|>, the very first
                    # generation chunk is entirely query overhead (entity + relationship)
                    # and <|db_entity|> won't appear in generated_text — don't count it.
                    is_enforce_lookup_first = config.enforce_lookup and num_lookups[idx] == 0
                    db_start_pos = generated_text.rfind(_DB_START_TOKEN)
                    if is_enforce_lookup_first:
                        pass  # all generated tokens are query overhead
                    elif db_start_pos >= 0:
                        content_part = generated_text[:db_start_pos]
                        content_tokens[idx] += len(
                            tokenizer.encode(content_part, add_special_tokens=False)
                        ) if content_part.strip() else 0
                    else:
                        content_tokens[idx] += len(gen_out.token_ids)

                    # Ensure <|db_return|> is appended (overhead token)
                    if not current_texts[idx].rstrip().endswith(_DB_RETRIEVE_TOKEN):
                        current_texts[idx] += _DB_RETRIEVE_TOKEN
                        total_new_tokens[idx] += 1
                    if not token_ids[idx] or token_ids[idx][-1] != db_retrieve_id:
                        token_ids[idx].append(db_retrieve_id)

                    if num_lookups[idx] < config.max_lookups:
                        pending[idx] = executor.submit(_lookup, current_texts[idx])
                    else:
                        # Max lookups reached — strip the partial query
                        pos = current_texts[idx].rfind(_DB_START_TOKEN)
                        if pos >= 0:
                            current_texts[idx] = current_texts[idx][:pos]
                            _rollback_tokens(idx)
                        active[idx] = False
                else:
                    # EOS, BOS, or length stop — all generated tokens are content
                    content_tokens[idx] += len(gen_out.token_ids)
                    if finish_reason == "stop":
                        active[idx] = False

                if content_tokens[idx] >= config.max_new_tokens:
                    active[idx] = False

        # If only pending retrievals remain, block on the first one
        if not gen_prompts and pending:
            first_idx = next(iter(pending))
            pending[first_idx].result()

    # Drain any remaining pending lookups.  These are samples whose jina
    # encoding finished after the main loop's max_turns ceiling.  Inject
    # values then generate one final continuation batch so they aren't left
    # with raw_text ending at <|db_end|>.
    drain_indices: list[int] = []
    for idx, future in pending.items():
        try:
            value = future.result()
        except Exception as e:
            logger.warning(f"Prompt {idx}: drain lookup raised {e}")
            value = None
        if value is None:
            pos = current_texts[idx].rfind(_DB_START_TOKEN)
            if pos >= 0:
                removed = current_texts[idx][pos:]
                removed_tokens = len(tokenizer.encode(removed, add_special_tokens=False))
                current_texts[idx] = current_texts[idx][:pos]
                _rollback_tokens(idx)
                total_new_tokens[idx] = max(0, total_new_tokens[idx] - removed_tokens)
        else:
            injection = value + _DB_END_TOKEN
            current_texts[idx] += injection
            token_ids[idx].extend(tokenizer.encode(
                (" " if intra_token_space else "") + value, add_special_tokens=False) + [db_end_id])
            total_new_tokens[idx] += len(
                tokenizer.encode(injection, add_special_tokens=False)
            )
            num_lookups[idx] += 1
        if active[idx]:
            drain_indices.append(idx)

    if drain_indices:
        logger.info(f"[drain] generating continuations for {len(drain_indices)} slow-lookup samples")
        drain_prompts: list[str] = []
        drain_params: list[SamplingParams] = []
        drain_valid: list[int] = []
        for idx in drain_indices:
            remaining_content = config.max_new_tokens - content_tokens[idx]
            if remaining_content <= 0:
                continue
            lb = dict(base_logit_bias)
            lb[db_start_id] = -100.0
            lb[db_retrieve_id] = -100.0
            lb[db_sep_id] = 0.0
            lb[db_end_id] = 0.0
            drain_params.append(SamplingParams(
                n=1,
                temperature=config.temperature if config.temperature > 0 else 0.0,
                top_p=config.top_p,
                repetition_penalty=rep_penalty,
                max_tokens=remaining_content,
                stop_token_ids=stop_token_ids,
                logit_bias=lb,
                extra_args=fact_extra,
            ))
            drain_prompts.append(_gen_prompt(idx))
            drain_valid.append(idx)

        if drain_prompts:
            outputs = llm.generate(drain_prompts, sampling_params=drain_params, use_tqdm=False)
            for idx, output in zip(drain_valid, outputs):
                gen_out = output.outputs[0]
                if gen_out.token_ids:
                    gen_text = decode_continuation(tokenizer, list(gen_out.token_ids))
                    current_texts[idx] += gen_text
                    token_ids[idx].extend(list(gen_out.token_ids))
                    content_tokens[idx] += len(gen_out.token_ids)

    return [
        {
            "prompt": prompts[i],
            "raw_text": current_texts[i],
            "text": _strip_db_blocks(current_texts[i]),
            "num_lookups": num_lookups[i],
        }
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: VLLMLMLMBaselineGenerateConfig) -> None:
    if config.index_path is not None and config.database_path is not None:
        raise ValueError("Set either index_path (LargeIndex) or database_path (JSON DB), not both.")
    if config.index_path is None and config.database_path is None:
        raise ValueError("Either index_path or database_path must be provided.")

    logger.info(f"Model path: {config.model_path}")

    if config.index_path is not None:
        logger.info(f"Retriever:  LargeIndex ({config.index_path})")
        retriever: LMLMDatabaseRetriever | LargeIndexRetriever = LargeIndexRetriever(
            index_path=config.index_path,
            index_config=config.index,
            encoder_model=config.encoder_model,
            encoder_dim=config.encoder_dim,
            encoder_device=config.encoder_device,
            encoder_dtype=config.encoder_dtype,
            similarity_threshold=config.similarity_threshold,
        )
    else:
        logger.info(f"Retriever:  JSON database ({config.database_path})")
        retriever = LMLMDatabaseRetriever(
            database_path=config.database_path,
            threshold=config.threshold,
        )
        logger.info(f"Database loaded: {len(retriever.triplets)} triplets")

    logger.info(f"Prompts:    {config.prompts_path}")

    prompts = load_prompts(config.prompts_path)
    logger.info(f"Loaded {len(prompts)} prompts")

    llm_kwargs = {}
    if config.fact_aware_repetition_penalty:
        llm_kwargs["logits_processors"] = [FactAwareRepetitionLogitsProcessor]
    llm = LLM(
        model=config.model_path,
        tokenizer=config.model_path,
        tensor_parallel_size=config.tensor_parallel_size,
        gpu_memory_utilization=config.gpu_memory_utilization,
        max_model_len=config.max_model_len,
        seed=config.seed,
        trust_remote_code=config.trust_remote_code,
        dtype=config.dtype,
        **llm_kwargs,
    )
    logger.info("vLLM engine initialized")

    if config.output_path:
        config.output_path.parent.mkdir(parents=True, exist_ok=True)
    all_results: list[dict] = []

    with ThreadPoolExecutor(max_workers=config.retrieval_workers) as executor:
        for batch_start in tqdm(
            range(0, len(prompts), config.batch_size), desc="Generating"
        ):
            batch = prompts[batch_start : batch_start + config.batch_size]
            all_results.extend(
                generate_batch(llm, retriever, batch, config, executor)
            )

    if config.output_path:
        with config.output_path.open("w") as f:
            for r in all_results:
                f.write(json.dumps(r) + "\n")
        logger.info(f"Output saved to {config.output_path}")
    else:
        for r in all_results[:3]:
            logger.info(f"  prompt: {r['prompt']!r}")
            logger.info(f"  text:   {r['text']!r}")

    total_lookups = sum(r["num_lookups"] for r in all_results)
    logger.info(f"Done: {len(all_results)} prompts, {total_lookups} total lookups")


if __name__ == "__main__":
    main()
