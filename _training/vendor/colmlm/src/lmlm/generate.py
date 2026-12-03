"""Text generation with retrieval for LMLM-asker and LMLM-retriever models.

Uses HuggingFace's model.generate() with EosTokenCriteria stopping criteria
to detect retrieval trigger tokens. When a trigger is detected, generation
pauses, queries a dense index, injects the retrieved answer followed by
</FACT>, and resumes generation (the in-text fact span is freely decoded
after </FACT>).

Implements an LMLMGenerator base class with AskerGenerator and
RetrieverGenerator subclasses that define model-specific trigger tokens,
forbidden tokens, retrieval logic, and rollback behavior.

Supports:
- LMLM-asker: triggers on </QUESTION>, encodes the generated question with
  a sentence-transformer, retrieves the most similar fact.
- LMLM-retriever: triggers on <FACT>, uses the model's hidden state at the
  <FACT> position as the retrieval vector.
- No-retrieval mode: forbids all annotation tokens so the model generates
  plain text.
- Similarity threshold with rollback on failed retrieval.
- Maximum number of retrieval operations per prompt.
- Full HuggingFace GenerationConfig support (temperature, top-k, top-p,
  beam search, etc.).
"""

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional

import torch
from loguru import logger
from transformers import (
    DynamicCache,
    GenerationConfig,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
    LogitsProcessorList,
    LogitsProcessor,
    StoppingCriteriaList, GenerationMixin,
)
from transformers.generation.stopping_criteria import EosTokenCriteria

from lmlm.modeling_format import (
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    QUESTION_END_TOKEN,
)
from lmlm.index.asker_index import AskerIndex
from lmlm.index.core import SearchResult
from lmlm.index.retriever_index import RetrieverIndex


# ---------------------------------------------------------------------------
# Logits processor to forbid specific tokens
# ---------------------------------------------------------------------------

class ForbidTokensLogitsProcessor(LogitsProcessor):
    """Sets logits to -inf for a set of forbidden token IDs."""

    def __init__(self, forbidden_ids: set[int]):
        self.forbidden_ids = forbidden_ids

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.forbidden_ids:
            forbidden = torch.tensor(list(self.forbidden_ids), device=scores.device)
            scores[:, forbidden] = float("-inf")
        return scores


# ---------------------------------------------------------------------------
# Token ID helpers
# ---------------------------------------------------------------------------

@dataclass
class AnnotationTokenIds:
    """Resolved token IDs for all annotation special tokens (v2).

    ``question_end`` is ``None`` when ``</QUESTION>`` is not a registered
    special token (e.g. the retriever tokenizer only registers ``<FACT>`` /
    ``</FACT>`` and optionally ``<FACT-q>``). Asker tokenizers register
    ``</QUESTION>`` and populate this field.
    """
    fact_start: int
    fact_end: int
    question_end: Optional[int]

    @classmethod
    def from_tokenizer(cls, tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast) -> "AnnotationTokenIds":
        # convert_tokens_to_ids returns unk_token_id for unknown tokens, which
        # would silently forbid <unk>; resolve only when the token is actually
        # registered as a special token.
        added_vocab = tokenizer.get_added_vocab()
        question_end = added_vocab.get(QUESTION_END_TOKEN)
        return cls(
            fact_start=tokenizer.convert_tokens_to_ids(FACT_START_TOKEN),
            fact_end=tokenizer.convert_tokens_to_ids(FACT_END_TOKEN),
            question_end=question_end,
        )

    def all_ids(self) -> set[int]:
        ids = {self.fact_start, self.fact_end}
        if self.question_end is not None:
            ids.add(self.question_end)
        return ids


# ---------------------------------------------------------------------------
# Configuration & result
# ---------------------------------------------------------------------------

@dataclass
class RetrievalConfig:
    """Configuration for retrieval during generation."""
    retrieval_top_k: int = 1
    similarity_threshold: Optional[float] = None
    max_retrievals: Optional[int] = None


@dataclass
class GenerationResult:
    """Output of a generation call."""
    text: str
    token_ids: list[int]
    num_retrievals: int = 0
    retrieved_entries: list[SearchResult] = field(default_factory=list)
    failed_retrievals: int = 0
    # Per-phase latency decomposition (per generate() call). t_encode_s for the
    # retriever is the single-token hidden-state forward (immediate, reuses the
    # KV cache); for the asker it is the external question encoder. t_search_s
    # is the faiss search. gen_decoded_tokens = tokens the model actually
    # decoded (incl rolled-back) — denominator for a per-token rate.
    t_generate_s: float = 0.0
    t_encode_s: float = 0.0
    t_search_s: float = 0.0
    gen_decoded_tokens: int = 0


# ---------------------------------------------------------------------------
# Helper: extract question text from token sequence (used by AskerGenerator)
# ---------------------------------------------------------------------------

def _extract_question_text(
        token_ids: list[int],
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        ann_ids: AnnotationTokenIds,
) -> Optional[str]:
    """Extract the last generated question from the token sequence (v2).

    Walks back from the most recent ``</QUESTION>`` to the most recent
    ``<FACT>`` and decodes the tokens between them.

    Returns:
        The question text, or None if no complete question is found.
    """
    q_end_pos = None
    for i in range(len(token_ids) - 1, -1, -1):
        if token_ids[i] == ann_ids.question_end:
            q_end_pos = i
            break
    if q_end_pos is None:
        return None

    fact_start_pos = None
    crossed_fact_end = False
    for i in range(q_end_pos - 1, -1, -1):
        if token_ids[i] == ann_ids.fact_end:
            # A stray </QUESTION> appeared outside a fact block; walking back
            # to the matching <FACT> would span a completed prior block.
            crossed_fact_end = True
        if token_ids[i] == ann_ids.fact_start:
            fact_start_pos = i
            break
    if fact_start_pos is None:
        return None
    if crossed_fact_end:
        logger.warning(
            "Stray </QUESTION> encountered: walk-back to <FACT> crossed a prior </FACT>; "
            "decoded question text may include earlier fact-block tokens."
        )

    question_token_ids = token_ids[fact_start_pos + 1: q_end_pos]
    if not question_token_ids:
        return None

    return tokenizer.decode(question_token_ids, skip_special_tokens=False).strip()


# ---------------------------------------------------------------------------
# LMLMGenerator base class
# ---------------------------------------------------------------------------

class LMLMGenerator(ABC):
    """Abstract base class for LMLM generation with retrieval.

    Implements the core generation loop using HuggingFace's model.generate()
    with EosTokenCriteria stopping criteria for retrieval triggers. Subclasses
    define model-specific behavior via abstract methods.

    The generation loop:
    1. Call model.generate() until a trigger token or EOS is produced.
    2. If a trigger fires, call _perform_retrieval().
    3. On success: inject ``{retrieved_answer}</FACT>`` and resume (the
       model freely decodes the in-text fact span after ``</FACT>``).
    4. On failure: rollback to _get_rollback_position() and resume
       with trigger tokens temporarily forbidden.
    5. Repeat until max_new_tokens is reached or EOS is generated.
    """

    def __init__(
            self,
            model: GenerationMixin,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            generation_config: GenerationConfig,
            retrieval_config: RetrievalConfig,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.generation_config = generation_config
        self.retrieval_config = retrieval_config
        self.ann_ids = AnnotationTokenIds.from_tokenizer(tokenizer)

    @abstractmethod
    def _get_trigger_token_ids(self) -> list[int]:
        """Return token IDs that should stop generation for retrieval."""

    @abstractmethod
    def _get_always_forbidden_ids(self) -> set[int]:
        """Return token IDs that should never be generated."""

    @abstractmethod
    def _perform_retrieval(self, all_token_ids: list[int]) -> list[SearchResult]:
        """Perform retrieval given a sequence ending with a trigger token.

        Args:
            all_token_ids: The full token sequence including the trigger.

        Returns:
            List of SearchResult (empty means retrieval failed).
        """

    @abstractmethod
    def _get_rollback_position(self, all_token_ids: list[int]) -> int:
        """Return the position to truncate to on failed retrieval.

        Args:
            all_token_ids: The full token sequence including the trigger.

        Returns:
            Index to truncate all_token_ids to (exclusive).
        """

    def _build_injection_tokens(self, result: SearchResult) -> list[int]:
        """Build ``content_tokens + </FACT>`` injection sequence (v2).

        The retrieved content is placed between ``<FACT>`` and ``</FACT>`` and
        the model then freely decodes the in-text fact span after ``</FACT>``.
        For the retriever: content is the retrieved answer.
        For the asker: content is the retrieved answer (the model has already
        emitted ``<FACT>q?</QUESTION>`` before this injection).
        """
        content_ids = self.tokenizer.encode(result.text_value, add_special_tokens=False)
        return content_ids + [self.ann_ids.fact_end]

    def _tokenize_prompt(self, prompt: str) -> torch.Tensor:
        """Tokenize prompt to input_ids tensor."""
        if prompt:
            return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"]
        bos_id = self.tokenizer.bos_token_id
        if bos_id is not None:
            return torch.tensor([[bos_id]], dtype=torch.long)
        return self.tokenizer("", return_tensors="pt", add_special_tokens=True)["input_ids"]

    def _call_generate(
            self,
            input_ids: torch.Tensor,
            max_new_tokens: int,
            forbidden_ids: set[int],
            trigger_ids: list[int],
            past_key_values: DynamicCache,
    ) -> torch.Tensor:
        """Call model.generate() with trigger-based stopping criteria.

        The DynamicCache is updated **in-place** by model.generate(), so the
        caller's cache object will contain KV entries for all generated tokens
        when this method returns.

        Args:
            input_ids: Full input sequence, shape [1, seq_len].
            max_new_tokens: Maximum new tokens to generate in this segment.
            forbidden_ids: Token IDs to forbid via logits processing.
            trigger_ids: Token IDs that should stop generation (via EosTokenCriteria).
            past_key_values: DynamicCache to reuse across calls.

        Returns:
            Full output tensor including input_ids, shape [1, seq_len + new_tokens].
        """
        # Build stopping criteria for trigger tokens
        stopping_criteria = StoppingCriteriaList()
        active_triggers = [t for t in trigger_ids if t not in forbidden_ids]
        if active_triggers:
            stopping_criteria.append(EosTokenCriteria(eos_token_id=active_triggers))

        # Build logits processor for forbidden tokens
        logits_processor = LogitsProcessorList()
        if forbidden_ids:
            logits_processor.append(ForbidTokensLogitsProcessor(forbidden_ids))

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

    def _forward_tokens(
            self,
            token_ids: list[int],
            past_key_values: DynamicCache,
            device: torch.device,
    ) -> None:
        """Forward tokens through the model to populate the KV cache.

        Used after injecting answer tokens so the cache stays up-to-date
        without re-processing the entire sequence.

        Args:
            token_ids: Token IDs to feed (e.g. answer + </FACT> after a retrieval).
            past_key_values: DynamicCache (updated in-place).
            device: Torch device.
        """
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)

        # When doing a forward pass with a prefilled Cache (e.g. DynamicCache),
        # pass explicit `position_ids` that mark the absolute positions of the
        # *new* tokens being appended (transformers v5 removed `cache_position`
        # from forward signatures; positions are derived from position_ids + the
        # cache's current seq length).
        #
        # `attention_mask` is only strictly required when padding is present;
        # here we append contiguous tokens so an all-ones mask is correct.
        past_len = past_key_values.get_seq_length()
        new_len = input_ids.shape[1]
        position_ids = torch.arange(past_len, past_len + new_len, device=device).unsqueeze(0)

        # Full-length mask: cached tokens + newly appended tokens
        attention_mask = torch.ones((1, past_len + new_len), dtype=torch.long, device=device)

        with torch.no_grad():
            # noinspection PyCallingNonCallable
            self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
                use_cache=True,
            )

    def generate(self, prompt: str) -> GenerationResult:
        """Generate text with retrieval-augmented generation.

        Maintains a DynamicCache across successive model.generate() calls so
        that previously-processed tokens are never re-computed. When answer
        tokens are injected after a successful retrieval, they are forwarded
        through the model to populate the cache before the next generate()
        segment begins. On rollback, the cache is cropped via .crop().

        Args:
            prompt: Text prompt to condition on (can be empty string).

        Returns:
            GenerationResult with generated text and retrieval metadata.
        """
        device = next(self.model.parameters()).device
        input_ids = self._tokenize_prompt(prompt).to(device)

        all_token_ids: list[int] = input_ids[0].tolist()
        num_retrievals = 0
        failed_retrievals = 0
        retrieved_entries: list[SearchResult] = []
        tokens_remaining = self.generation_config.max_new_tokens
        temp_forbidden: set[int] = set()

        trigger_ids = self._get_trigger_token_ids()
        eos_id = self.tokenizer.eos_token_id

        # Per-phase latency accumulators. Subclass _perform_retrieval adds to
        # self._t_encode / self._t_search; the generation loop times
        # _call_generate into self._t_generate.
        self._t_generate = 0.0
        self._t_encode = 0.0
        self._t_search = 0.0
        gen_decoded = 0

        # Persistent KV cache shared across generate() segments, injection
        # forwards, and subclass retrieval logic.
        self._cache = DynamicCache()

        try:
            while tokens_remaining > 0:
                # Build forbidden set
                forbidden = set(self._get_always_forbidden_ids())
                forbidden.update(temp_forbidden)

                if (self.retrieval_config.max_retrievals is not None
                        and num_retrievals >= self.retrieval_config.max_retrievals):
                    forbidden.update(trigger_ids)

                # Call model.generate() — the cache already covers previously
                # processed tokens, so only new/uncached tokens are computed.
                cur_input = torch.tensor([all_token_ids], dtype=torch.long, device=device)
                _g0 = time.perf_counter()
                output = self._call_generate(
                    cur_input, tokens_remaining, forbidden, trigger_ids, self._cache,
                )
                self._t_generate += time.perf_counter() - _g0

                new_ids = output[0][len(all_token_ids):].tolist()
                gen_decoded += len(new_ids)
                all_token_ids.extend(new_ids)
                tokens_remaining -= len(new_ids)
                temp_forbidden.clear()

                if not new_ids:
                    break

                last_token = all_token_ids[-1]

                # Check for real EOS
                if last_token == eos_id:
                    break

                # Check for trigger token
                if last_token in trigger_ids:
                    results = self._perform_retrieval(all_token_ids)

                    if results:
                        # Retrieval succeeded — inject answer
                        top_result = results[0]
                        num_retrievals += 1
                        retrieved_entries.append(top_result)

                        inject_tokens = self._build_injection_tokens(top_result)
                        all_token_ids.extend(inject_tokens)
                        tokens_remaining -= len(inject_tokens)

                        # Forward injected tokens to populate the KV cache
                        self._forward_tokens(inject_tokens, self._cache, device)
                    else:
                        # Retrieval failed — rollback tokens and cache
                        failed_retrievals += 1
                        rollback_pos = self._get_rollback_position(all_token_ids)
                        tokens_removed = len(all_token_ids) - rollback_pos
                        all_token_ids = all_token_ids[:rollback_pos]
                        tokens_remaining += tokens_removed
                        temp_forbidden.update(trigger_ids)

                        self._cache.crop(rollback_pos)
        finally:
            # Clean up per-call state
            self._cache = None

        text = self.tokenizer.decode(all_token_ids, skip_special_tokens=False)

        return GenerationResult(
            text=text,
            token_ids=all_token_ids,
            num_retrievals=num_retrievals,
            retrieved_entries=retrieved_entries,
            failed_retrievals=failed_retrievals,
            t_generate_s=self._t_generate,
            t_encode_s=self._t_encode,
            t_search_s=self._t_search,
            gen_decoded_tokens=gen_decoded,
        )

    def generate_no_retrieval(self, prompt: str) -> GenerationResult:
        """Generate text without any retrieval by forbidding all annotation tokens.

        Uses model.generate() with all annotation tokens forbidden.

        Args:
            prompt: Text prompt (can be empty string).

        Returns:
            GenerationResult (no retrieval metadata).
        """
        device = next(self.model.parameters()).device
        input_ids = self._tokenize_prompt(prompt).to(device)

        forbidden = self.ann_ids.all_ids()
        logits_processor = LogitsProcessorList([ForbidTokensLogitsProcessor(forbidden)])

        with torch.no_grad():
            output = self.model.generate(
                input_ids=input_ids,
                generation_config=self.generation_config,
                logits_processor=logits_processor,
            )

        generated_ids = output[0].tolist()
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)

        return GenerationResult(text=text, token_ids=generated_ids)


# ---------------------------------------------------------------------------
# AskerGenerator
# ---------------------------------------------------------------------------

class AskerGenerator(LMLMGenerator):
    """LMLM-asker generator (v2).

    Trigger: </QUESTION> — the model generates ``<FACT>...question...</QUESTION>``,
    then retrieval is performed using the question text encoded by the AskerIndex's
    sentence-transformer. On success, ``{retrieved_answer}</FACT>`` is injected and
    the model resumes free decoding of the in-text fact span. On failure, the
    entire ``<FACT>...</QUESTION>`` block is rolled back.
    """

    def __init__(
            self,
            model: GenerationMixin,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            index: AskerIndex,
            generation_config: GenerationConfig,
            retrieval_config: RetrievalConfig,
    ):
        super().__init__(model, tokenizer, generation_config, retrieval_config)
        self.index = index

    def _get_trigger_token_ids(self) -> list[int]:
        return [self.ann_ids.question_end]

    def _get_always_forbidden_ids(self) -> set[int]:
        # No v1 answer/question-open tokens left to forbid in v2.
        return set()

    def _perform_retrieval(self, all_token_ids: list[int]) -> list[SearchResult]:
        question_text = _extract_question_text(all_token_ids, self.tokenizer, self.ann_ids)
        if question_text is None:
            logger.warning("Could not extract question from generated sequence")
            return []

        results = self.index.search_by_question(
            question_text,
            top_k=self.retrieval_config.retrieval_top_k,
            similarity_threshold=self.retrieval_config.similarity_threshold,
        )
        # Efficiency split: search_by_question bundles encode + faiss search;
        # an instrumented index exposes the split via last_encode_s/last_search_s.
        self._t_encode += getattr(self.index, "last_encode_s", 0.0)
        self._t_search += getattr(self.index, "last_search_s", 0.0)
        return results

    def _get_rollback_position(self, all_token_ids: list[int]) -> int:
        # Roll back to just before the <FACT> that started this annotation block
        for i in range(len(all_token_ids) - 1, -1, -1):
            if all_token_ids[i] == self.ann_ids.fact_start:
                return i
        # Fallback: just remove the last token
        logger.warning("Could not find <FACT> for rollback; removing last token only")
        return len(all_token_ids) - 1


# ---------------------------------------------------------------------------
# RetrieverGenerator
# ---------------------------------------------------------------------------

class RetrieverGenerator(LMLMGenerator):
    """LMLM-retriever generator (v2).

    Trigger: <FACT> — when the model generates ``<FACT>``, a forward pass extracts
    the hidden state at that position as the retrieval query vector. On success,
    ``{retrieved_answer}</FACT>`` is injected and the model resumes free decoding
    of the in-text fact span. On failure, the ``<FACT>`` trigger is rolled back.
    """

    def __init__(
            self,
            model: GenerationMixin,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            index: RetrieverIndex,
            generation_config: GenerationConfig,
            retrieval_config: RetrievalConfig,
    ):
        super().__init__(model, tokenizer, generation_config, retrieval_config)
        self.index = index

    def _get_trigger_token_ids(self) -> list[int]:
        return [self.ann_ids.fact_start]

    def _get_always_forbidden_ids(self) -> set[int]:
        # The retriever should never enter the asker structure. Skip when
        # </QUESTION> is not registered in the tokenizer (retriever-only setup);
        # otherwise convert_tokens_to_ids would have aliased it to unk_token_id.
        if self.ann_ids.question_end is None:
            return set()
        return {self.ann_ids.question_end}

    def _perform_retrieval(self, all_token_ids: list[int]) -> list[SearchResult]:
        # Extract hidden state at the <FACT> position efficiently using the
        # persistent KV cache. When .generate() stops at <FACT>, the cache
        # covers positions 0..N-1 (the context that predicted <FACT>), but
        # <FACT> itself hasn't been forwarded yet. We forward just <FACT> to
        # get its hidden state and populate the cache entry.
        device = next(self.model.parameters()).device

        fact_input = torch.tensor([[all_token_ids[-1]]], dtype=torch.long, device=device)

        # Compute position_ids and attention_mask for the forward pass
        # (transformers v5 removed `cache_position`; pass position_ids instead).
        past_len = self._cache.get_seq_length()
        position_ids = torch.arange(past_len, past_len + 1, device=device).unsqueeze(0)
        attention_mask = torch.ones((1, past_len + 1), dtype=torch.long, device=device)

        _e0 = time.perf_counter()
        with torch.no_grad():
            # noinspection PyCallingNonCallable
            outputs = self.model(
                input_ids=fact_input,
                attention_mask=attention_mask,
                past_key_values=self._cache,
                position_ids=position_ids,
                use_cache=True,
                output_hidden_states=True,
            )

        # Hidden state at the last position (the <FACT> token)
        hidden_state = outputs.hidden_states[-1][0, -1, :]  # [hidden_dim]

        query_vector = hidden_state.float().cpu().numpy()
        self._t_encode += time.perf_counter() - _e0

        _s0 = time.perf_counter()
        results = self.index.search(
            query_vector,
            top_k=self.retrieval_config.retrieval_top_k,
            similarity_threshold=self.retrieval_config.similarity_threshold,
        )
        self._t_search += time.perf_counter() - _s0
        return results

    def _get_rollback_position(self, all_token_ids: list[int]) -> int:
        # Just remove the <FACT> token (last token)
        return len(all_token_ids) - 1
