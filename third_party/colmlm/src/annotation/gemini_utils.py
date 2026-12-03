import asyncio
import concurrent.futures
import json
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Optional, NamedTuple, Union, TYPE_CHECKING, Callable

import backoff
import pysbd
from google import genai
from google.genai.errors import ClientError
from google.genai.types import (
    GenerateContentConfig,
    GenerateContentResponse,
    CountTokensConfig,
    GenerateContentConfigDict,
    CreateCachedContentConfig,
    UpdateCachedContentConfig,
)
from loguru import logger

if TYPE_CHECKING:
    from annotation.annotate.sharded_cache import ShardedCache


class GeminiClientContextManager:
    """Context manager for creating a thread-safe Gemini client."""

    def __init__(self, api_key: Optional[str]):
        self.api_key = api_key
        self._client = None

    def __enter__(self):
        self._client = genai.Client(api_key=self.api_key)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._client = None
        return False

    def generate_content(self, model: str, contents: str,
                         config: Optional[GenerateContentConfig | GenerateContentConfigDict] = None):
        response = self._client.models.generate_content(
            model=model,
            contents=contents,
            config=config
        )
        return response

    def count_tokens(self, model: str, contents: str, config: Optional[CountTokensConfig] = None):
        return self._client.models.count_tokens(model=model, contents=contents, config=config)


class AsyncGeminiClientPool:
    """Async Gemini client pool that recreates clients periodically to avoid stale connections."""

    DEFAULT_MAX_REQUESTS_PER_CLIENT = 10000
    DEFAULT_MAX_AGE_SECONDS = 60

    def __init__(
            self,
            api_key: Optional[str],
            max_requests_per_client: int = DEFAULT_MAX_REQUESTS_PER_CLIENT,
            max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
    ):
        self.api_key = api_key
        self.max_requests_per_client = max_requests_per_client
        self.max_age_seconds = max_age_seconds
        self._client = None
        self._request_count = 0
        self._created_at = 0.0
        self._lock = asyncio.Lock()

    def _create_client(self):
        self._client = genai.Client(api_key=self.api_key).aio
        self._request_count = 0
        self._created_at = time.time()

    async def get_client(self):
        """Get a client, recreating if needed based on request count or age."""
        async with self._lock:
            needs_recreation = (
                    self._client is None
                    or self._request_count >= self.max_requests_per_client
                    or (time.time() - self._created_at) >= self.max_age_seconds
            )
            if needs_recreation:
                self._create_client()
            self._request_count += 1
            return self._client

    async def generate_content(self, model: str, contents: str,
                               config: Optional[GenerateContentConfig | GenerateContentConfigDict] = None):
        client = await self.get_client()
        response = await client.models.generate_content(
            model=model,
            contents=contents,
            config=config
        )
        return response

    async def count_tokens(self, model: str, contents: str, config: Optional[CountTokensConfig] = None):
        client = await self.get_client()
        return await client.models.count_tokens(model=model, contents=contents, config=config)


class SystemInstructionCacheManager:
    """
    Manages a Gemini context cache for system instructions.

    Creates a cache with a short TTL and periodically refreshes it to keep it alive
    while workers are processing. Ensures proper cleanup on exit.
    """

    DEFAULT_TTL_SECONDS = 240
    MIN_REMAINING_SECONDS = 120  # Extend when 2 minutes remaining
    REFRESH_INTERVAL_SECONDS = 30

    def __init__(self, api_key: str, model: str, system_instruction: str):
        self.api_key = api_key
        self.model = model
        self.system_instruction = system_instruction
        self._cache = None
        self._refresh_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._needs_recreation = threading.Event()  # Signal that cache needs recreation

    def create_cache(self) -> str:
        """Create the cache and return its name."""
        with GeminiClientContextManager(self.api_key) as client:
            self._cache = client._client.caches.create(
                model=self.model,
                config=CreateCachedContentConfig(
                    system_instruction=self.system_instruction,
                    ttl=f"{self.DEFAULT_TTL_SECONDS}s",
                )
            )
        logger.info(f"Created system instruction cache: {self._cache.name}")
        return self._cache.name

    def start_refresh_thread(self):
        """Start a background thread that periodically refreshes the cache TTL."""
        self._stop_event.clear()
        self._refresh_thread = threading.Thread(target=self._refresh_loop, daemon=True)
        self._refresh_thread.start()
        logger.debug("Started cache TTL refresh thread")

    def _refresh_loop(self):
        """Background loop that refreshes the cache TTL before it expires."""
        while not self._stop_event.wait(timeout=self.REFRESH_INTERVAL_SECONDS):
            # Retry with short backoff to avoid cache expiry during retries
            max_attempts = 3
            for attempt in range(1, max_attempts + 1):
                try:
                    self._refresh_ttl()
                    break  # Success, exit retry loop
                except Exception as e:
                    if attempt < max_attempts:
                        backoff_time = min(2 ** (attempt - 1), 5)  # 1s, 2s, max 5s
                        time.sleep(backoff_time)
                    else:
                        logger.error(f"Failed to refresh cache TTL after {max_attempts} attempts: {e}")
                        self._needs_recreation.set()  # Signal main thread to recreate

    def _refresh_ttl(self):
        """Refresh the cache TTL."""
        if self._cache is None:
            return

        # Check current expiry time
        with GeminiClientContextManager(self.api_key) as client:
            cache_info = client._client.caches.get(name=self._cache.name)
            now = datetime.now(timezone.utc)
            expire_time = cache_info.expire_time

            if expire_time is None:
                client._client.caches.update(
                    name=self._cache.name,
                    config=UpdateCachedContentConfig(ttl=f"{self.DEFAULT_TTL_SECONDS}s")
                )
                return

            # If expire_time is a string, parse it
            if isinstance(expire_time, str):
                expire_time = datetime.fromisoformat(expire_time.replace('Z', '+00:00'))

            remaining_seconds = (expire_time - now).total_seconds()

            if remaining_seconds < self.MIN_REMAINING_SECONDS:
                client._client.caches.update(
                    name=self._cache.name,
                    config=UpdateCachedContentConfig(ttl=f"{self.DEFAULT_TTL_SECONDS}s")
                )

    def stop_and_delete(self):
        """Stop the refresh thread and delete the cache."""
        # Stop the refresh thread
        self._stop_event.set()
        if self._refresh_thread is not None:
            self._refresh_thread.join(timeout=5)
            self._refresh_thread = None

        # Delete the cache with retries
        if self._cache is not None:
            max_attempts = 5
            for attempt in range(1, max_attempts + 1):
                try:
                    with GeminiClientContextManager(self.api_key) as client:
                        client._client.caches.delete(name=self._cache.name)
                        logger.info(f"Deleted system instruction cache: {self._cache.name}")
                    break  # Success, exit retry loop
                except Exception as e:
                    if attempt < max_attempts:
                        backoff_time = 2 ** (attempt - 1)  # 1s, 2s, 4s, 8s
                        time.sleep(backoff_time)
                    else:
                        logger.error(f"Failed to delete cache {self._cache.name} after {max_attempts} attempts: {e}")
            self._cache = None

    def __enter__(self):
        self.create_cache()
        self.start_refresh_thread()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_and_delete()
        return False

    @property
    def cache_name(self) -> Optional[str]:
        return self._cache.name if self._cache else None

    def check_health(self) -> bool:
        """Check if the cache is still accessible.

        Returns:
            True if cache is healthy, False if it needs recreation.
        """
        if self._cache is None:
            return False

        try:
            with GeminiClientContextManager(self.api_key) as client:
                client._client.caches.get(name=self._cache.name)
            return True
        except ClientError as e:
            logger.warning(f"Cache health check failed: {e}")
            return False
        except Exception as e:
            logger.warning(f"Unexpected error during cache health check: {e}")
            return False

    def needs_recreation(self) -> bool:
        """Check if the cache needs recreation (non-blocking)."""
        return self._needs_recreation.is_set()

    def recreate_cache(self) -> str:
        """Stop the current cache and create a new one.

        Returns:
            The new cache name.
        """
        old_cache_name = self._cache.name if self._cache else None
        logger.warning(f"Recreating system instruction cache (old: {old_cache_name})")

        # Stop the refresh thread
        self._stop_event.set()
        if self._refresh_thread is not None:
            self._refresh_thread.join(timeout=5)
            self._refresh_thread = None

        # Try to delete old cache (best effort, don't block on failure)
        if self._cache is not None:
            try:
                with GeminiClientContextManager(self.api_key) as client:
                    client._client.caches.delete(self._cache.name)
            except Exception as e:
                logger.debug(f"Could not delete old cache during recreation: {e}")
            self._cache = None

        # Create new cache and restart refresh thread
        self._needs_recreation.clear()  # Clear the recreation signal
        self._stop_event.clear()  # Reset stop event for new thread
        self.create_cache()
        self.start_refresh_thread()

        logger.info(f"Recreated system instruction cache: {self._cache.name}")
        return self._cache.name


@dataclass
class GeminiGenerationConfig:
    genai_config: GenerateContentConfigDict
    thinking_factor: Optional[float] = None
    num_output_tokens_excluding_thinking_factor: Optional[int] = None

    def __post_init__(self):
        assert (self.num_output_tokens_excluding_thinking_factor is None) or (self.thinking_factor is not None), \
            "num_output_tokens_excluding_thinking_factor cannot be provided if thinking_factor is not provided"


class RequestMonitor:
    def __init__(self):
        self.requests = deque()
        self.window_size = 60  # seconds

    def add_request(self):
        current_time = time.time()
        self.requests.append(current_time)
        self._remove_old_requests(current_time)

    def _remove_old_requests(self, current_time):
        while self.requests and (current_time - self.requests[0] > self.window_size):
            self.requests.popleft()

    def get_request_count(self):
        current_time = time.time()
        self._remove_old_requests(current_time)
        return len(self.requests)


class Prompt(NamedTuple):
    prompt: str
    id: str


class ChunkResponseWithOffset(NamedTuple):
    """A chunk response with its character offset in the original text."""
    response: GenerateContentResponse
    offset: int  # Character offset where this chunk starts in the original text


@dataclass
class ChunkingConfig:
    """Configuration for chat-based chunking approach."""
    max_input_chunk_tokens: int
    continuation_chunk_prompt_template: str  # Template for subsequent chunks, uses {content} (loaded from continue_prompt.txt)


class GeminiModels(StrEnum):
    GEMINI_2_0_FLASH_LITE = "gemini-2.0-flash-lite"
    GEMINI_2_0_FLASH = "gemini-2.0-flash"
    GEMINI_2_5_PRO = "gemini-2.5-pro"
    GEMINI_2_5_FLASH = "gemini-2.5-flash"
    GEMINI_2_5_FLASH_LITE = "gemini-2.5-flash-lite"
    GEMINI_3_FLASH = "gemini-3-flash-preview"
    GEMINI_3_5_FLASH = "gemini-3.5-flash"
    GEMINI_3_PRO = "gemini-3-pro-preview"
    GEMINI_3_1_PRO = "gemini-3.1-pro-preview"


model_to_per_minute_rate = {
    GeminiModels.GEMINI_3_1_PRO: 2000,
    GeminiModels.GEMINI_3_PRO: 2000,
    GeminiModels.GEMINI_3_FLASH: 20000,
    GeminiModels.GEMINI_3_5_FLASH: 20000,
    GeminiModels.GEMINI_2_5_PRO: 150,
    GeminiModels.GEMINI_2_5_FLASH: 20000,
    GeminiModels.GEMINI_2_5_FLASH_LITE: 4000,
    GeminiModels.GEMINI_2_0_FLASH: 2000,
    GeminiModels.GEMINI_2_0_FLASH_LITE: 4000,
}


def _on_backoff(details):
    if details['tries'] >= 2:
        prompt = details['args'][0]
        logger.warning(
            f"Gemini for sample {prompt.id} backing off {details['wait']:.1f}s after {details['tries']} tries. "
            f"Exception: {details['exception']}"
        )


def _on_giveup(details):
    prompt = details['args'][0]
    logger.error(f"Gemini for sample {prompt.id} failed after {details['tries']} attempts")


def _format_prompt(content: str, prompt_template: Optional[str]) -> str:
    if prompt_template is None:
        return content
    return prompt_template.format(content=content)


@backoff.on_exception(
    backoff.expo,
    Exception,
    max_tries=5,
    on_backoff=_on_backoff,
    on_giveup=_on_giveup,
)
def ask_gemini(
        prompt: Prompt,
        model: str,
        generation_config: GeminiGenerationConfig,
        api_key: str,
        prompt_template: Optional[str] = None,
) -> GenerateContentResponse:
    genai_api_generation_config = generation_config.genai_config.copy()
    formatted_prompt = _format_prompt(prompt.prompt, prompt_template)
    with GeminiClientContextManager(api_key) as client:
        if generation_config.thinking_factor is not None:
            prompt_tokens = client.count_tokens(model=model, contents=formatted_prompt).total_tokens
            thinking_budget = int(prompt_tokens * generation_config.thinking_factor)
            genai_api_generation_config['max_output_tokens'] = thinking_budget + (
                    generation_config.num_output_tokens_excluding_thinking_factor or 0)

        return client.generate_content(
            model=model,
            contents=formatted_prompt,
            config=genai_api_generation_config
        )


async def ask_gemini_async(
        prompt: Prompt,
        model: str,
        generation_config: GeminiGenerationConfig,
        api_key: str,
        client_pool: AsyncGeminiClientPool,
        prompt_template: Optional[str] = None,
        max_tries: int = 5,
) -> GenerateContentResponse:
    """Async version of ask_gemini with manual backoff.

    Retries on all exceptions with exponential backoff capped at 60s.
    For 429 RESOURCE_EXHAUSTED errors, uses the API-provided retryDelay.
    """
    genai_api_generation_config = generation_config.genai_config.copy()
    formatted_prompt = _format_prompt(prompt.prompt, prompt_template)

    # Note: thinking_factor with dynamic token counting would require async count_tokens
    # For simplicity, we skip dynamic thinking budget in async version (use fixed max_output_tokens)
    if generation_config.thinking_factor is not None:
        # Approximate token count to avoid extra API call
        prompt_tokens = len(formatted_prompt) // 4
        thinking_budget = int(prompt_tokens * generation_config.thinking_factor)
        genai_api_generation_config['max_output_tokens'] = thinking_budget + (
                generation_config.num_output_tokens_excluding_thinking_factor or 0)

    for attempt in range(1, max_tries + 1):
        try:
            return await client_pool.generate_content(
                model=model,
                contents=formatted_prompt,
                config=genai_api_generation_config
            )
        except Exception as e:
            if attempt >= max_tries:
                _on_giveup({"args": [prompt], "tries": attempt})
                raise

            wait_time = _compute_wait_time(e, attempt)
            _on_backoff({"args": [prompt], "tries": attempt, "wait": wait_time, "exception": e})
            await asyncio.sleep(wait_time)


def _split_text_into_chunks(
        text: str,
        max_chunk_tokens: int,
        count_tokens_fn: Callable[[str], int],
) -> list[str]:
    """
    Split text into chunks that fit within the token limit.

    Uses pysbd.Segmenter for sentence segmentation, which preserves all separators
    so that ''.join(segments) == text.
    """
    segmenter = pysbd.Segmenter(language="en", clean=False)
    segments = segmenter.segment(text)

    chunks = []
    current_chunk_segments = []
    current_chunk_tokens = 0

    for segment in segments:
        segment_tokens = count_tokens_fn(segment)

        # If a single segment exceeds the limit, we still need to include it
        # (can't split further without modifying text)
        if segment_tokens > max_chunk_tokens:
            # Flush current chunk first
            if current_chunk_segments:
                chunks.append(''.join(current_chunk_segments))
                current_chunk_segments = []
                current_chunk_tokens = 0
            # Add the large segment as its own chunk
            chunks.append(segment)
        elif current_chunk_tokens + segment_tokens > max_chunk_tokens:
            # Flush current chunk and start new one
            if current_chunk_segments:
                chunks.append(''.join(current_chunk_segments))
            current_chunk_segments = [segment]
            current_chunk_tokens = segment_tokens
        else:
            current_chunk_segments.append(segment)
            current_chunk_tokens += segment_tokens

    # Don't forget the last chunk
    if current_chunk_segments:
        chunks.append(''.join(current_chunk_segments))

    return chunks


def _on_backoff_send_message(details):
    if details['tries'] >= 2:
        logger.warning(
            f"Gemini chat send_message backing off {details['wait']:.1f}s after {details['tries']} tries. "
            f"Exception: {details['exception']}"
        )


def _on_giveup_send_message(details):
    logger.error(f"Gemini chat send_message failed after {details['tries']} attempts")


def _parse_retry_delay_from_429(exception: BaseException) -> Optional[float]:
    """Parse the retryDelay field from a 429 RESOURCE_EXHAUSTED error.
    
    Returns the delay in seconds if found, None otherwise.
    """
    if not isinstance(exception, ClientError):
        return None

    # Check if it's a 429 error
    if exception.code != 429:
        return None

    try:
        # Navigate to the details array in the error
        error_details = exception.details.get("error", {}).get("details", [])
        for detail in error_details:
            if detail.get("@type") == "type.googleapis.com/google.rpc.RetryInfo":
                retry_delay_str = detail.get("retryDelay")
                if retry_delay_str:
                    # Parse formats like "17s", "17.319852751s"
                    match = re.match(r"([\d.]+)s", retry_delay_str)
                    if match:
                        return float(match.group(1))
    except (KeyError, TypeError, AttributeError):
        pass

    return None


def _compute_wait_time(exception: BaseException, attempt: int) -> float:
    """Compute the wait time before retrying a failed Gemini API call.

    Handles two cases:
    - 429 RESOURCE_EXHAUSTED with a retryDelay: uses the API-provided delay + 5s buffer.
    - All other errors: exponential backoff capped at 60s.
    """
    retry_delay = _parse_retry_delay_from_429(exception)
    if retry_delay is not None:
        return retry_delay + 5.0
    return min(2 ** (attempt - 1), 60)


def _send_message_with_backoff(chat, message: str, config: Optional[dict] = None,
                               max_tries: int = 5) -> GenerateContentResponse:
    """Send a message in a chat session with exponential backoff retry.

    Retries on all exceptions with exponential backoff capped at 60s.
    For 429 RESOURCE_EXHAUSTED errors, uses the API-provided retryDelay.
    """
    for attempt in range(1, max_tries + 1):
        try:
            return chat.send_message(message, config=config)
        except Exception as e:

            if attempt >= max_tries:
                _on_giveup_send_message({"tries": attempt})
                raise

            wait_time = _compute_wait_time(e, attempt)
            _on_backoff_send_message({"tries": attempt, "wait": wait_time, "exception": e})
            time.sleep(wait_time)


def ask_gemini_chunked(
        prompt: Prompt,
        model: str,
        generation_config: GeminiGenerationConfig,
        api_key: str,
        chunking_config: ChunkingConfig,
        prompt_template: Optional[str] = None,
) -> list[ChunkResponseWithOffset]:
    """
    Ask Gemini using a chat-based chunking approach.

    The input is split into chunks, and each chunk is sent as a message in a chat session.
    This allows the model to think separately for each chunk, potentially improving
    performance on long contexts.

    Args:
        prompt: The prompt containing the full content to annotate
        model: Gemini model name
        generation_config: Generation configuration
        api_key: API key
        chunking_config: Configuration for chunking behavior
        prompt_template: Template for formatting prompts

    Returns:
        List of ChunkResponseWithOffset objects, one per chunk.
        Each contains the response and the character offset where the chunk starts.
    """
    with GeminiClientContextManager(api_key) as client:
        # Create token counting function
        def count_tokens(text: str) -> int:
            return len(text) // 4  # using gemini's count_tokens exceeds the api limits so we approximate

        # Split the raw content into chunks
        chunks = _split_text_into_chunks(
            prompt.prompt,
            chunking_config.max_input_chunk_tokens,
            count_tokens
        )

        # Calculate character offsets for each chunk
        chunk_offsets = []
        current_offset = 0
        for chunk in chunks:
            chunk_offsets.append(current_offset)
            current_offset += len(chunk)

        # If only one chunk, use the regular ask_gemini (already has backoff)
        if len(chunks) == 1:
            single_prompt = Prompt(prompt=chunks[0], id=prompt.id)
            response = ask_gemini(single_prompt, model, generation_config, api_key, prompt_template)
            return [ChunkResponseWithOffset(response=response, offset=0)]

        # Multiple chunks: use chat session
        genai_api_generation_config = generation_config.genai_config.copy()
        if generation_config.thinking_factor is not None:
            chunk_tokens = chunking_config.max_input_chunk_tokens
            thinking_budget = int(chunk_tokens * generation_config.thinking_factor)
            genai_api_generation_config['max_output_tokens'] = thinking_budget + (
                    generation_config.num_output_tokens_excluding_thinking_factor or 0)

        # Create chat with system instruction from generation config
        chat = client._client.chats.create(
            model=model,
            config=genai_api_generation_config
        )

        chunk_responses = []

        for i, (chunk, offset) in enumerate(zip(chunks, chunk_offsets)):
            # Use appropriate template
            if i == 0:
                formatted_chunk = _format_prompt(chunk, prompt_template)
            else:
                formatted_chunk = chunking_config.continuation_chunk_prompt_template.format(content=chunk)

            response = _send_message_with_backoff(chat, formatted_chunk)
            chunk_responses.append(ChunkResponseWithOffset(response=response, offset=offset))

        return chunk_responses


async def _send_message_with_backoff_async(chat, message: str, config: Optional[dict] = None,
                                           max_tries: int = 5) -> GenerateContentResponse:
    """Async version of send message with backoff.

    Retries on all exceptions with exponential backoff capped at 60s.
    For 429 RESOURCE_EXHAUSTED errors, uses the API-provided retryDelay.
    """
    for attempt in range(1, max_tries + 1):
        try:
            return await chat.send_message(message, config=config)
        except Exception as e:
            if attempt >= max_tries:
                _on_giveup_send_message({"tries": attempt})
                raise

            wait_time = _compute_wait_time(e, attempt)
            _on_backoff_send_message({"tries": attempt, "wait": wait_time, "exception": e})
            await asyncio.sleep(wait_time)


async def ask_gemini_chunked_async(
        prompt: Prompt,
        model: str,
        generation_config: GeminiGenerationConfig,
        api_key: str,
        client_pool: AsyncGeminiClientPool,
        chunking_config: ChunkingConfig,
        prompt_template: Optional[str] = None,
) -> list[ChunkResponseWithOffset]:
    """Async version of ask_gemini_chunked."""

    def count_tokens(text: str) -> int:
        return len(text) // 4

    chunks = _split_text_into_chunks(
        prompt.prompt,
        chunking_config.max_input_chunk_tokens,
        count_tokens
    )

    chunk_offsets = []
    current_offset = 0
    for chunk in chunks:
        chunk_offsets.append(current_offset)
        current_offset += len(chunk)

    if len(chunks) == 1:
        single_prompt = Prompt(prompt=chunks[0], id=prompt.id)
        response = await ask_gemini_async(single_prompt, model, generation_config, api_key, client_pool,
                                          prompt_template)
        return [ChunkResponseWithOffset(response=response, offset=0)]

    genai_api_generation_config = generation_config.genai_config.copy()
    if generation_config.thinking_factor is not None:
        chunk_tokens = chunking_config.max_input_chunk_tokens
        thinking_budget = int(chunk_tokens * generation_config.thinking_factor)
        genai_api_generation_config['max_output_tokens'] = thinking_budget + (
                generation_config.num_output_tokens_excluding_thinking_factor or 0)

    # Get client from pool for chat session
    client = await client_pool.get_client()
    chat = client.chats.create(
        model=model,
        config=genai_api_generation_config
    )

    chunk_responses = []
    for i, (chunk, offset) in enumerate(zip(chunks, chunk_offsets)):
        if i == 0:
            formatted_chunk = _format_prompt(chunk, prompt_template)
        else:
            formatted_chunk = chunking_config.continuation_chunk_prompt_template.format(content=chunk)

        response = await _send_message_with_backoff_async(chat, formatted_chunk)
        chunk_responses.append(ChunkResponseWithOffset(response=response, offset=offset))

    return chunk_responses


def load_gemini_results(results_json_path: Path) -> dict[str, GenerateContentResponse]:
    with results_json_path.open('r') as f:
        results = json.load(f)
        results = {
            docid:
                GenerateContentResponse.model_validate(doc_annotation) if isinstance(doc_annotation, dict)
                else GenerateContentResponse.model_validate_json(doc_annotation)
            for docid, doc_annotation in results.items()}
    return results


def save_gemini_results(
        results: dict[str, GenerateContentResponse | list[ChunkResponseWithOffset]],
        output_file: Path
):
    """Save Gemini results to a JSON file.

    Handles both single responses (dict) and chunked responses (list[ChunkResponseWithOffset]).
    """
    serialized = {}
    for docid, doc_annotation in results.items():
        if isinstance(doc_annotation, list):
            # Chunked: list of ChunkResponseWithOffset - save as list of dicts with response and offset
            serialized[docid] = [
                {"response": r.response.model_dump_json(), "offset": r.offset}
                for r in doc_annotation
            ]
        else:
            # Single response
            serialized[docid] = doc_annotation.model_dump_json()

    with output_file.open('w') as f:
        json.dump(serialized, f, indent=4)


def _save_batch_to_cache(
        cache: "ShardedCache",
        batch_results: dict[str, GenerateContentResponse | list[ChunkResponseWithOffset]]
):
    """Save a batch of Gemini results to the sharded cache.

    Handles both single responses (dict) and chunked responses (list[ChunkResponseWithOffset]).
    """
    raw_responses = {}
    for sample_id, response in batch_results.items():
        if isinstance(response, list):
            # Chunked: list of ChunkResponseWithOffset - save as list of dicts with response and offset
            raw_responses[sample_id] = [
                {"response": r.response.model_dump(mode="json"), "offset": r.offset}
                for r in response
            ]
        else:
            # Single response
            raw_responses[sample_id] = response.model_dump(mode="json")
    cache.put_many(raw_responses)


def _load_from_cache(
        cache: "ShardedCache",
        sample_ids: list[str]
) -> dict[str, GenerateContentResponse | list[ChunkResponseWithOffset]]:
    """Load Gemini results from the sharded cache.

    Handles both single responses (dict) and chunked responses (list[ChunkResponseWithOffset]).
    """
    raw_responses = cache.get_many(sample_ids)
    results = {}
    for sample_id, raw_response in raw_responses.items():
        if isinstance(raw_response, list):
            results[sample_id] = [
                ChunkResponseWithOffset(
                    response=GenerateContentResponse.model_validate(r["response"]),
                    offset=r["offset"]
                )
                for r in raw_response
            ]
        else:
            results[sample_id] = GenerateContentResponse.model_validate(raw_response)
    return results


def run_gemini_multiprocess(prompts: list[Prompt], num_workers: int,
                            api_key: str,
                            model: str,
                            generation_config: GeminiGenerationConfig,
                            save_every_n: Optional[int],
                            output_file: Optional[Path] = None,
                            cache: Optional["ShardedCache"] = None,
                            max_rpm: Optional[int] = None,
                            chunking_config: Optional[ChunkingConfig] = None,
                            prompt_template: Optional[str] = None,
                            use_system_instruction_cache: bool = False,
                            ) -> Union[dict[str, GenerateContentResponse], dict[str, list[ChunkResponseWithOffset]]]:
    """
    Run Gemini annotation with multiprocessing.

    Args:
        prompts: List of prompts to annotate
        num_workers: Number of concurrent workers
        api_key: Gemini API key
        model: Model name
        generation_config: Generation configuration
        save_every_n: Save checkpoint every N completions
        output_file: Path to single JSON output file (legacy mode)
        cache: ShardedCache instance for sharded cache mode (preferred)
        max_rpm: Maximum requests per minute
        chunking_config: Optional config for chat-based chunking. If provided,
            input will be split into chunks and processed via chat session.
        prompt_template: Optional template for formatting prompts
        use_system_instruction_cache: If True, cache the system instruction using
            Gemini's explicit caching feature. The cache is created by the main
            process, shared across workers, and automatically deleted on exit.

    Returns:
        If chunking_config is None: Dict mapping sample IDs to GenerateContentResponse objects
        If chunking_config is provided: Dict mapping sample IDs to list[ChunkResponseWithOffset]

    Note:
        If both output_file and cache are provided, cache takes precedence.
        If neither is provided, results are only returned without saving.
    """
    use_chunking = chunking_config is not None
    results = {}
    prompt_ids = [p.id for p in prompts]

    # Load existing results from cache or output_file
    if cache is not None:
        results = _load_from_cache(cache, prompt_ids)
        if results:
            logger.info(f"Loaded {len(results)} cached results from sharded cache")
    elif output_file is not None and output_file.exists():
        results = load_gemini_results(output_file)

    max_workers = min(num_workers, len(prompts))
    samples_to_answer = [sample for sample in prompts if sample.id not in results]
    sample_id2prompt = {sample.id: sample for sample in samples_to_answer}

    # Prepare generation config, potentially using system instruction cache
    effective_generation_config = generation_config
    system_instruction_cache_manager: Optional[SystemInstructionCacheManager] = None

    if use_system_instruction_cache:
        system_instruction = generation_config.genai_config.get('system_instruction')
        if system_instruction is None:
            logger.warning("use_system_instruction_cache=True but no system_instruction in config, ignoring")
        else:
            # Create cache manager and modify config to use cached_content
            system_instruction_cache_manager = SystemInstructionCacheManager(
                api_key=api_key,
                model=model,
                system_instruction=system_instruction,
            )
            system_instruction_cache_manager.create_cache()
            system_instruction_cache_manager.start_refresh_thread()

            # Create new config with cached_content instead of system_instruction
            new_genai_config = generation_config.genai_config.copy()
            del new_genai_config['system_instruction']
            new_genai_config['cached_content'] = system_instruction_cache_manager.cache_name

            effective_generation_config = GeminiGenerationConfig(
                genai_config=new_genai_config,
                thinking_factor=generation_config.thinking_factor,
                num_output_tokens_excluding_thinking_factor=generation_config.num_output_tokens_excluding_thinking_factor,
            )

    try:
        _run_gemini_multiprocess_inner(
            samples_to_answer=samples_to_answer,
            sample_id2prompt=sample_id2prompt,
            results=results,
            max_workers=max_workers,
            api_key=api_key,
            model=model,
            generation_config=effective_generation_config,
            save_every_n=save_every_n,
            output_file=output_file,
            cache=cache,
            max_rpm=max_rpm,
            chunking_config=chunking_config,
            prompt_template=prompt_template,
            use_chunking=use_chunking,
            system_instruction_cache_manager=system_instruction_cache_manager,
        )
    finally:
        # Ensure cache is cleaned up even if an exception occurs
        if system_instruction_cache_manager is not None:
            system_instruction_cache_manager.stop_and_delete()

    desired_ids = set(p.id for p in prompts)
    results_only_prompt_ids = {k: v for k, v in results.items() if k in desired_ids}
    return results_only_prompt_ids


def _run_gemini_multiprocess_inner(
        samples_to_answer: list[Prompt],
        sample_id2prompt: dict[str, Prompt],
        results: dict,
        max_workers: int,
        api_key: str,
        model: str,
        generation_config: GeminiGenerationConfig,
        save_every_n: Optional[int],
        output_file: Optional[Path],
        cache: Optional["ShardedCache"],
        max_rpm: Optional[int],
        chunking_config: Optional[ChunkingConfig],
        prompt_template: Optional[str],
        use_chunking: bool,
        system_instruction_cache_manager: Optional[SystemInstructionCacheManager] = None,
):
    """Inner function that runs the actual multiprocess loop."""
    # Limit pending futures to avoid overwhelming the API
    # If max_rpm is set, limit to 2 * max_rpm (rpm running + rpm queued)
    max_pending_futures = 2 * min(max_rpm or max_workers, max_workers)

    logger.info(f"Running gemini prompting with {max_workers} workers and {max_rpm} RPM")

    with concurrent.futures.ThreadPoolExecutor(
            max_workers=max_workers,
    ) as executor:
        from tqdm import tqdm
        desc = "Asking Gemini (chunked)" if use_chunking else "Asking Gemini"
        progressbar = tqdm(total=len(samples_to_answer), desc=desc)
        requests_monitor = RequestMonitor()

        # Track pending futures and their corresponding sample IDs
        pending_futures = {}
        sample_index = 0
        completed_count = 0
        batch_results = {}  # For batched cache saves

        # Main loop: submit jobs and collect results continuously
        while sample_index < len(samples_to_answer) or pending_futures:
            # Submit new jobs if we're under the rate limit, queue limit, and have samples remaining
            while sample_index < len(samples_to_answer):
                if max_rpm is not None and requests_monitor.get_request_count() >= max_rpm:
                    break
                if max_pending_futures is not None and len(pending_futures) >= max_pending_futures:
                    break

                # Check if background thread signaled cache needs recreation (non-blocking)
                if system_instruction_cache_manager is not None and system_instruction_cache_manager.needs_recreation():
                    logger.info("Background thread signaled cache needs recreation")
                    new_cache_name = system_instruction_cache_manager.recreate_cache()
                    generation_config.genai_config['cached_content'] = new_cache_name

                sample = samples_to_answer[sample_index]
                if use_chunking:
                    future = executor.submit(
                        ask_gemini_chunked,
                        sample,
                        model,
                        generation_config,
                        api_key,
                        chunking_config,
                        prompt_template,
                    )
                else:
                    future = executor.submit(
                        ask_gemini,
                        sample,
                        model,
                        generation_config,
                        api_key,
                        prompt_template,
                    )
                pending_futures[future] = sample.id
                if max_rpm is not None:
                    requests_monitor.add_request()
                sample_index += 1
                current_rpm = requests_monitor.get_request_count() if max_rpm is not None else 0
                progressbar.set_postfix({"queue": len(pending_futures), "rpm": current_rpm})

            # Collect any completed results without blocking if we can still submit more
            if pending_futures:
                # Use a short timeout to check for completed futures without blocking indefinitely
                timeout = 0.1 if sample_index < len(samples_to_answer) else None
                done, _ = concurrent.futures.wait(
                    pending_futures.keys(),
                    timeout=timeout,
                    return_when=concurrent.futures.FIRST_COMPLETED
                )

                for future in done:
                    sample_id = pending_futures.pop(future)
                    try:
                        result = future.result()
                        results[sample_id] = result
                        batch_results[sample_id] = result
                    except Exception as exc:
                        logger.exception(f"sample {sample_id} generated an exception: {exc}"
                                         f"\n\tPrompt: {sample_id2prompt[sample_id].prompt}")

                    completed_count += 1

                    # Save checkpoint
                    if save_every_n and completed_count % save_every_n == 0:
                        if cache is not None:
                            _save_batch_to_cache(cache, batch_results)
                            batch_results = {}
                        elif output_file is not None:
                            save_gemini_results(results, output_file)

                    progressbar.update(1)
                    current_rpm = requests_monitor.get_request_count() if max_rpm is not None else 0
                    progressbar.set_postfix({"queue": len(pending_futures), "rpm": current_rpm})

            # Small sleep to avoid busy waiting when at rate limit
            if max_rpm is not None and sample_index < len(
                    samples_to_answer) and requests_monitor.get_request_count() >= max_rpm:
                time.sleep(0.5)

        # Final save
        if cache is not None:
            if batch_results:  # Save any remaining batch results
                _save_batch_to_cache(cache, batch_results)
        elif output_file is not None:
            save_gemini_results(results, output_file)


async def _run_gemini_async_inner(
        samples_to_answer: list[Prompt],
        sample_id2prompt: dict[str, Prompt],
        results: dict,
        max_concurrency: int,
        api_key: str,
        model: str,
        generation_config: GeminiGenerationConfig,
        save_every_n: Optional[int],
        output_file: Optional[Path],
        cache: Optional["ShardedCache"],
        max_rpm: Optional[int],
        chunking_config: Optional[ChunkingConfig],
        prompt_template: Optional[str],
        use_chunking: bool,
        system_instruction_cache_manager: Optional[SystemInstructionCacheManager] = None,
):
    """Async version of the multiprocess inner loop using asyncio."""
    from tqdm import tqdm

    # Create client pool that recreates clients periodically to avoid stale connections
    client_pool = AsyncGeminiClientPool(api_key)
    semaphore = asyncio.Semaphore(max_concurrency)
    requests_monitor = RequestMonitor()

    progressbar = tqdm(total=len(samples_to_answer),
                       desc="Asking Gemini (async, chunked)" if use_chunking else "Asking Gemini (async)")
    completed_count = 0
    batch_results = {}

    async def process_sample(sample: Prompt) -> tuple[str, any]:
        """Process a single sample with rate limiting and concurrency control."""
        # Wait for rate limit
        while max_rpm is not None and requests_monitor.get_request_count() >= max_rpm:
            await asyncio.sleep(0.1)

        async with semaphore:
            if max_rpm is not None:
                requests_monitor.add_request()

            if use_chunking:
                result = await ask_gemini_chunked_async(
                    sample, model, generation_config, api_key, client_pool,
                    chunking_config, prompt_template
                )
            else:
                result = await ask_gemini_async(
                    sample, model, generation_config, api_key, client_pool, prompt_template
                )
            return sample.id, result

    async def process_with_callback(sample: Prompt):
        """Process sample and handle result."""
        nonlocal completed_count, batch_results

        try:
            sample_id, result = await process_sample(sample)
            results[sample_id] = result
            batch_results[sample_id] = result
        except Exception as exc:
            logger.exception(f"sample {sample.id} generated an exception: {exc}"
                             f"\n\tPrompt: {sample_id2prompt[sample.id].prompt}")
            return

        completed_count += 1

        # Save checkpoint
        if save_every_n and completed_count % save_every_n == 0:
            if cache is not None:
                _save_batch_to_cache(cache, batch_results)
                batch_results = {}
            elif output_file is not None:
                save_gemini_results(results, output_file)

        progressbar.update(1)
        current_rpm = requests_monitor.get_request_count() if max_rpm is not None else 0
        progressbar.set_postfix({"pending": max_concurrency - semaphore._value, "rpm": current_rpm})

    # Check cache recreation periodically in a background task
    async def cache_recreation_monitor():
        while True:
            await asyncio.sleep(1.0)
            if system_instruction_cache_manager is not None and system_instruction_cache_manager.needs_recreation():
                logger.info("Background thread signaled cache needs recreation")
                new_cache_name = system_instruction_cache_manager.recreate_cache()
                generation_config.genai_config['cached_content'] = new_cache_name

    # Start cache monitor if needed
    cache_monitor_task = None
    if system_instruction_cache_manager is not None:
        cache_monitor_task = asyncio.create_task(cache_recreation_monitor())

    try:
        # Process all samples concurrently
        tasks = [process_with_callback(sample) for sample in samples_to_answer]
        await asyncio.gather(*tasks)
    finally:
        if cache_monitor_task is not None:
            cache_monitor_task.cancel()
            try:
                await cache_monitor_task
            except asyncio.CancelledError:
                pass

    progressbar.close()

    # Final save
    if cache is not None:
        if batch_results:
            _save_batch_to_cache(cache, batch_results)
    elif output_file is not None:
        save_gemini_results(results, output_file)


def run_gemini_async(
        prompts: list[Prompt],
        model: str,
        generation_config: GeminiGenerationConfig,
        api_key: str,
        num_workers: int,
        output_file: Optional[Path] = None,
        save_every_n: Optional[int] = None,
        max_rpm: Optional[int] = None,
        cache: Optional["ShardedCache"] = None,
        chunking_config: Optional[ChunkingConfig] = None,
        prompt_template: Optional[str] = None,
        use_system_instruction_cache: bool = False,
) -> dict[str, Union[GenerateContentResponse, list[ChunkResponseWithOffset]]]:
    """
    Async version of run_gemini_multiprocess using asyncio instead of ThreadPoolExecutor.

    Much more efficient for thousands of concurrent requests since coroutines are
    lightweight compared to threads.

    Args:
        Same as run_gemini_multiprocess.

    Returns:
        Same as run_gemini_multiprocess.
    """
    use_chunking = chunking_config is not None
    results = {}
    prompt_ids = [p.id for p in prompts]

    # Load existing results from cache or output_file
    if cache is not None:
        results = _load_from_cache(cache, prompt_ids)
        if results:
            logger.info(f"Loaded {len(results)} cached results from sharded cache")
    elif output_file is not None and output_file.exists():
        results = load_gemini_results(output_file)

    max_concurrency = min(num_workers, len(prompts))
    samples_to_answer = [sample for sample in prompts if sample.id not in results]
    sample_id2prompt = {sample.id: sample for sample in samples_to_answer}

    if not samples_to_answer:
        logger.info("All samples already processed")
        return results

    # Prepare generation config, potentially using system instruction cache
    effective_generation_config = generation_config
    system_instruction_cache_manager: Optional[SystemInstructionCacheManager] = None

    if use_system_instruction_cache:
        system_instruction = generation_config.genai_config.get('system_instruction')
        if system_instruction is None:
            logger.warning("use_system_instruction_cache=True but no system_instruction in config, ignoring")
        else:
            system_instruction_cache_manager = SystemInstructionCacheManager(
                api_key=api_key,
                model=model,
                system_instruction=system_instruction,
            )
            system_instruction_cache_manager.create_cache()
            system_instruction_cache_manager.start_refresh_thread()

            new_genai_config = generation_config.genai_config.copy()
            del new_genai_config['system_instruction']
            new_genai_config['cached_content'] = system_instruction_cache_manager.cache_name

            effective_generation_config = GeminiGenerationConfig(
                genai_config=new_genai_config,
                thinking_factor=generation_config.thinking_factor,
                num_output_tokens_excluding_thinking_factor=generation_config.num_output_tokens_excluding_thinking_factor,
            )

    try:
        asyncio.run(_run_gemini_async_inner(
            samples_to_answer=samples_to_answer,
            sample_id2prompt=sample_id2prompt,
            results=results,
            max_concurrency=max_concurrency,
            api_key=api_key,
            model=model,
            generation_config=effective_generation_config,
            save_every_n=save_every_n,
            output_file=output_file,
            cache=cache,
            max_rpm=max_rpm,
            chunking_config=chunking_config,
            prompt_template=prompt_template,
            use_chunking=use_chunking,
            system_instruction_cache_manager=system_instruction_cache_manager,
        ))
    finally:
        if system_instruction_cache_manager is not None:
            system_instruction_cache_manager.stop_and_delete()

    desired_ids = set(p.id for p in prompts)
    results_only_prompt_ids = {k: v for k, v in results.items() if k in desired_ids}
    return results_only_prompt_ids
