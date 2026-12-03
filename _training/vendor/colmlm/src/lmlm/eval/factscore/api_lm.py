"""Chat-completion LM backed by the OpenAI Python client (and the native Gemini SDK).

Replaces upstream FActScore's ``openai_lm.py`` (which used the pre-1.0 ``openai``
API). A single ``APICompletionModel`` is used for both atomic-fact generation and
fact verification.

Supports two providers:
  - ``openai``  → the regular OpenAI endpoint via the OpenAI Python client.
  - ``gemini``  → Google Gemini via the **native** ``google-genai`` SDK.

    The Gemini path uses the native SDK rather than the OpenAI-compatible endpoint
    because that endpoint rejects the ``seed`` parameter (``Unknown name "seed"``)
    and we require a fixed seed for reproducibility. The native SDK
    exposes ``seed`` alongside ``service_tier`` (flex), ``temperature`` and
    ``thinking_config`` on ``GenerateContentConfig``. ``reasoning_effort`` (the
    OpenAI-style knob) is mapped to a native ``thinking_budget`` for gemini-2.5
    models; ``thinking_level`` is forwarded directly for gemini-3 models.

For cost/latency control the model exposes (matching ``gemini_annotator.py``):
  - ``seed``             (reproducibility; gemini native + OpenAI)
  - ``thinking_level``   (gemini-3 native thinking)
  - ``reasoning_effort`` (OpenAI param; mapped to a thinking budget for gemini-2.5)
  - ``use_flex``         (``service_tier="flex"``; cheaper, higher latency)

Batch generation (``generate_many``) is asyncio-based with concurrency + per-minute
rate-limit gating, reusing the repo's ``RequestMonitor`` and ``model_to_per_minute_rate``
from ``annotation.gemini_utils`` (the same machinery the Gemini annotator uses).

Adapted from FActScore (https://github.com/shmsw25/FActScore), MIT License. See NOTICE.
"""

import asyncio
import os
from typing import Optional

import backoff
from loguru import logger
from openai import AsyncOpenAI, OpenAI

from lmlm.eval.factscore.lm import LM

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
_FLEX_SERVICE_TIER = "flex"
# OpenAI-style reasoning_effort → native Gemini thinking_budget (tokens) for gemini-2.5
# models, matching Google's documented OpenAI-compat mapping. The budget is a cap, not a
# target, so easy prompts use fewer tokens. gemini-3 uses thinking_level instead.
_REASONING_EFFORT_TO_BUDGET = {"minimal": 0, "low": 1024, "medium": 8192, "high": 24576}


def _resolve_api_key(provider: str, api_key: Optional[str], key_path: Optional[str]) -> str:
    """Resolve the API key from (in priority order): explicit value, key file, env var."""
    if api_key:
        return api_key.strip()
    if key_path:
        if not os.path.exists(key_path):
            raise FileNotFoundError(f"API key file not found: {key_path}")
        with open(key_path) as f:
            return f.readline().strip()
    env_var = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
    env_val = os.environ.get(env_var)
    if env_val:
        return env_val.strip()
    raise ValueError(
        f"No API key for provider={provider!r}: pass api_key/key_path or set ${env_var}."
    )


class APICompletionModel(LM):
    def __init__(
            self,
            model_name: str,
            cache_file: Optional[str] = None,
            *,
            provider: str = "openai",
            api_key: Optional[str] = None,
            key_path: Optional[str] = None,
            base_url: Optional[str] = None,
            temperature: Optional[float] = 0.7,
            seed: Optional[int] = None,
            thinking_level: Optional[str] = None,
            reasoning_effort: Optional[str] = None,
            use_flex: bool = False,
            max_completion_tokens: int = 8192,
            max_concurrency: int = 128,
            max_rpm: Optional[int] = None,
            max_tries: int = 6,
    ):
        if provider not in ("openai", "gemini"):
            raise ValueError(f"provider must be 'openai' or 'gemini', got {provider!r}")
        # thinking_level and reasoning_effort both control thinking; require exactly one.
        if thinking_level is not None and reasoning_effort is not None:
            raise ValueError(
                "Set only one of thinking_level / reasoning_effort (they both control "
                "thinking and the Gemini endpoint rejects requests that set both)."
            )
        self.model_name = model_name
        self.provider = provider
        self.api_key = api_key
        self.key_path = key_path
        self.base_url = base_url
        self.temperature = temperature
        # Fixed sampling seed for reproducibility. Sent natively to Gemini and as the
        # top-level `seed` param to OpenAI; ignored if None.
        self.seed = seed
        self.thinking_level = thinking_level
        self.reasoning_effort = reasoning_effort
        self.use_flex = use_flex
        # Completion-token cap. Generous by default so reasoning/thinking tokens (which
        # count against this cap) don't truncate the answer; it is a cap, not a target,
        # so short non-thinking answers are unaffected.
        self.max_completion_tokens = max_completion_tokens
        # Max concurrent in-flight requests (asyncio.Semaphore bound) for generate_many.
        self.max_concurrency = max_concurrency
        # Requests/minute cap. If None, looked up from model_to_per_minute_rate by model
        # (None → no rpm gate, concurrency-only).
        self._max_rpm = max_rpm
        self.max_tries = max_tries
        self.save_interval = 100
        super().__init__(cache_file)

    # --- client / config helpers ---
    def _client_params(self) -> tuple[str, Optional[str]]:
        api_key = _resolve_api_key(self.provider, self.api_key, self.key_path)
        base_url = self.base_url
        if base_url is None and self.provider == "gemini":
            base_url = GEMINI_OPENAI_BASE_URL
        return api_key, base_url

    def resolved_max_rpm(self) -> Optional[int]:
        if self._max_rpm is not None:
            return self._max_rpm
        # Lazy import: keeps importing this module from hard-requiring google.genai.
        from annotation.gemini_utils import model_to_per_minute_rate
        return model_to_per_minute_rate.get(self.model_name)

    def load_model(self):
        api_key, _ = self._client_params()
        if self.provider == "gemini":
            from google import genai
            self.client = genai.Client(api_key=api_key)
        else:
            _, base_url = self._client_params()
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = self.model_name

    def _ensure_loaded(self):
        if self.model is None:
            self.load_model()

    # --- OpenAI request construction ---
    def _build_kwargs(self, messages: list[dict], max_tokens: int) -> dict:
        kwargs: dict = {
            "model": self.model_name,
            "messages": messages,
            "max_completion_tokens": max_tokens,
        }
        # OpenAI reasoning/flex models only accept the default temperature (1) and 400
        # on any other value, so omit temperature on that path.
        omit_temperature = self.provider == "openai" and (self.reasoning_effort is not None or self.use_flex)
        if self.temperature is not None and not omit_temperature:
            kwargs["temperature"] = self.temperature
        if self.seed is not None:
            kwargs["seed"] = self.seed
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if self.use_flex:
            kwargs["service_tier"] = _FLEX_SERVICE_TIER
        return kwargs

    # --- native Gemini request construction ---
    def _gemini_config(self, max_tokens: int):
        """Build a native ``GenerateContentConfig`` mirroring the OpenAI knobs."""
        from google.genai import types
        kw: dict = {"max_output_tokens": max_tokens}
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        if self.seed is not None:
            kw["seed"] = self.seed
        if self.use_flex:
            kw["service_tier"] = _FLEX_SERVICE_TIER
        if self.thinking_level is not None:
            kw["thinking_config"] = types.ThinkingConfig(thinking_level=self.thinking_level)
        elif self.reasoning_effort is not None:
            budget = _REASONING_EFFORT_TO_BUDGET.get(self.reasoning_effort)
            if budget is not None:
                kw["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
        return types.GenerateContentConfig(**kw)

    # --- response parsing ---
    def _parse_response(self, response):
        choice = response.choices[0]
        output = choice.message.content or ""
        if not output.strip():
            logger.warning(
                f"Empty content from {self.model_name} (finish_reason={choice.finish_reason!r}); "
                f"consider raising max_completion_tokens or lowering the thinking budget."
            )
        # Return (text, serialisable metadata). The metadata is not a numpy array,
        # so factscorer.py routes to the text-parsing branch (as intended for APIs).
        return output, response.model_dump()

    def _parse_gemini(self, response):
        try:
            output = response.text or ""
        except Exception:
            output = ""
        if not output.strip():
            logger.warning(
                f"Empty content from {self.model_name} (gemini); a safety block or an "
                f"exhausted thinking budget can cause this — check max_completion_tokens."
            )
        um = getattr(response, "usage_metadata", None)
        meta = {}
        if um is not None:
            meta = {
                "prompt_token_count": getattr(um, "prompt_token_count", None),
                "candidates_token_count": getattr(um, "candidates_token_count", None),
                "thoughts_token_count": getattr(um, "thoughts_token_count", None),
            }
        return output, meta

    # --- single (sync) call: used by the base LM.generate path ---
    def _call_api(self, prompt: str):
        if self.provider == "gemini":
            config = self._gemini_config(self.max_completion_tokens)

            @backoff.on_exception(backoff.expo, Exception, max_tries=self.max_tries,
                                  on_backoff=_log_backoff, giveup=_is_non_retryable)
            def _call():
                return self.client.models.generate_content(
                    model=self.model_name, contents=prompt, config=config)

            return self._parse_gemini(_call())

        messages = [{"role": "user", "content": prompt}]
        kwargs = self._build_kwargs(messages, max_tokens=self.max_completion_tokens)

        @backoff.on_exception(backoff.expo, Exception, max_tries=self.max_tries,
                              on_backoff=_log_backoff, giveup=_is_non_retryable)
        def _call():
            return self.client.chat.completions.create(**kwargs)

        return self._parse_response(_call())

    def _generate(self, prompt: str, max_sequence_length: int = 2048, max_output_length: int = 128):
        self._ensure_loaded()
        if self.add_n % self.save_interval == 0:
            self.save_cache()
        return self._call_api(prompt)

    # --- batch (async) generation with rate-limit gating ---
    async def _acall(self, client, prompt: str):
        """Single async call with bounded retry (rate-limit / transient errors)."""
        for attempt in range(1, self.max_tries + 1):
            try:
                if self.provider == "gemini":
                    resp = await client.generate_content(
                        model=self.model_name, contents=prompt,
                        config=self._gemini_config(self.max_completion_tokens))
                    return self._parse_gemini(resp)
                kwargs = self._build_kwargs([{"role": "user", "content": prompt}],
                                            self.max_completion_tokens)
                return self._parse_response(await client.chat.completions.create(**kwargs))
            except Exception as e:
                if _is_non_retryable(e):
                    logger.error(f"generate_many: non-retryable error, skipping a prompt: {e}")
                    return "", {}
                if attempt >= self.max_tries:
                    logger.error(f"generate_many: giving up on a prompt after {attempt} tries: {e}")
                    return "", {}
                wait = _retry_wait(e, attempt)
                if attempt >= 2:
                    logger.warning(f"FActScore API backing off {wait:.1f}s (try {attempt}): {e}")
                await asyncio.sleep(wait)
        return "", {}

    async def _agenerate_many(self, pending: list, concurrency: int) -> dict:
        """Run unique `pending` (key, prompt) pairs concurrently with concurrency + rpm
        gating. Returns ``{key: (text, metadata)}``."""
        # Lazy import: reuse the repo's rate-limit monitor without coupling module import
        # to google.genai (gemini_utils imports it at module top).
        from annotation.gemini_utils import RequestMonitor
        api_key, base_url = self._client_params()
        if self.provider == "gemini":
            from google import genai
            client = genai.Client(api_key=api_key).aio.models
        else:
            client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        semaphore = asyncio.Semaphore(concurrency)
        monitor = RequestMonitor()
        max_rpm = self.resolved_max_rpm()
        out: dict = {}

        async def _work(key, prompt):
            # Per-minute gate (sliding window), mirroring annotation.gemini_utils.
            while max_rpm is not None and monitor.get_request_count() >= max_rpm:
                await asyncio.sleep(0.1)
            async with semaphore:
                if max_rpm is not None:
                    monitor.add_request()
                out[key] = await self._acall(client, prompt)

        try:
            await asyncio.gather(*(_work(k, p) for k, p in pending))
        finally:
            close = getattr(client, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    pass
        return out

    def generate_many(self, prompts: list[str], max_concurrency: Optional[int] = None) -> list:
        """Concurrently generate for many prompts (asyncio), populating the cache.

        Cache-aware (same cache_key convention as LM.generate: ``f"{prompt.strip()}_0"``):
        already-cached prompts are returned from cache and not re-requested. Concurrency is
        bounded by ``max_concurrency`` and throughput is gated to ``resolved_max_rpm()``
        requests/minute. A prompt whose call ultimately fails resolves to ("", {}) so one
        bad item can't abort the run.
        """
        results: list = [None] * len(prompts)
        # Dedupe identical prompts within this batch: one API call per unique cache key,
        # fanned out to every position that shares it (avoids duplicate cost / rpm spend).
        key_to_prompt: dict[str, str] = {}
        key_to_indices: dict[str, list[int]] = {}
        for i, p in enumerate(prompts):
            key = f"{p.strip()}_0"
            cached = self.cache_dict.get(key)
            if cached is not None:
                results[i] = cached
            else:
                key_to_indices.setdefault(key, []).append(i)
                key_to_prompt.setdefault(key, p.strip())

        if key_to_indices:
            pending = [(key, key_to_prompt[key]) for key in key_to_indices]
            concurrency = min(max_concurrency or self.max_concurrency, len(pending))
            out = asyncio.run(self._agenerate_many(pending, concurrency))
            for key, res in out.items():
                for idx in key_to_indices[key]:
                    results[idx] = res
                self.cache_dict[key] = res
                self.add_n += 1
            self.save_cache()

        return results


def _is_non_retryable(exc: Exception) -> bool:
    """Give up immediately on non-retryable client errors (4xx except 429).

    Retrying a 400 (e.g. an invalid thinking_level for the model, or auth errors)
    only wastes time and hides the real error. Rate limits (429) and transient
    connection/5xx errors are still retried. Handles both the OpenAI client
    (``status_code``) and the native Gemini SDK (``code``) error shapes.
    """
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(exc, "code", None)
    return isinstance(code, int) and 400 <= code < 500 and code != 429


def _retry_wait(exc: Exception, attempt: int) -> float:
    """Honor a server-provided Retry-After when present, else exponential backoff (cap 60s)."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        retry_after = headers.get("retry-after")
        if retry_after:
            try:
                return float(retry_after) + 1.0
            except (TypeError, ValueError):
                pass
    return min(2 ** (attempt - 1), 60)


def _log_backoff(details):
    if details["tries"] >= 2:
        logger.warning(
            f"FActScore API call backing off {details['wait']:.1f}s after "
            f"{details['tries']} tries. Exception: {details['exception']}"
        )
