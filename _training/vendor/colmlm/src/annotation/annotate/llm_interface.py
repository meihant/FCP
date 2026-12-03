import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any, NamedTuple

from annotation.annotate.sharded_cache import ShardedCache

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"


def load_system_prompt(prompt_version: str) -> str:
    with open(PROMPTS_DIR / prompt_version / "system.txt", "r") as f:
        return f.read()


def load_prompt_template(prompt_version: str) -> str:
    with open(PROMPTS_DIR / prompt_version / "prompt.txt", "r") as f:
        return f.read()


def load_continue_prompt_template(prompt_version: str) -> Optional[str]:
    """Load continuation prompt template for chunked annotation, if it exists."""
    continue_prompt_path = PROMPTS_DIR / prompt_version / "continue_prompt.txt"
    if continue_prompt_path.exists():
        with open(continue_prompt_path, "r") as f:
            return f.read()
    return None


class Prompt(NamedTuple):
    """A prompt with its unique identifier and optional metadata."""
    prompt: str
    id: str
    metadata: Optional[dict[str, Any]] = None


@dataclass(kw_only=True)
class LLMResponse:
    """Generic response from any LLM backend"""
    text: str
    thinking: Optional[str] = None  # Reasoning/thinking content for thinking models
    raw_response: dict[str, Any] | list[dict[str, Any]]  # Store full response for expensive APIs


class BaseAnnotator(ABC):
    """Abstract base class for annotation backends"""

    def __init__(self, model_name: str, system_prompt: Optional[str] = None, prompt_template: Optional[str] = None):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.prompt_template = prompt_template

    @abstractmethod
    def get_annotator_details(self) -> dict[str, Any]:
        pass

    def format_prompt(self, content: str) -> str:
        if self.prompt_template is None:
            return content
        return self.prompt_template.format(content=content)

    @abstractmethod
    def annotate_batch(self, prompts: list[Prompt]) -> dict[str, LLMResponse]:
        """Annotate a batch of prompts. Returns dict mapping prompt IDs to responses."""
        pass

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        pass

    @classmethod
    def save_raw_responses(cls, results: dict[str, LLMResponse], output_file: Path):
        """Save responses to a JSON file (for full_responses.json - subset mirror)."""
        with output_file.open("w") as f:
            raw_responses = {k: v.raw_response for k, v in results.items()}
            json.dump(raw_responses, f, indent=4)

    @classmethod
    def save_raw_responses_to_cache(
        cls,
        results: dict[str, LLMResponse],
        cache: ShardedCache,
    ):
        """Save responses to a sharded cache."""
        raw_responses = {k: v.raw_response for k, v in results.items()}
        cache.put_many(raw_responses)

    def load_responses_from_cache(
        self,
        cache: ShardedCache,
        sample_ids: Optional[list[str]] = None,
            original_texts: Optional[dict[str, str]] = None,
    ) -> dict[str, LLMResponse]:
        """Load responses from a sharded cache."""
        if sample_ids is not None:
            raw_responses = cache.get_many(sample_ids)
        else:
            raw_responses = cache.get_all()
        return self._convert_raw_responses_to_llm_responses(raw_responses, original_texts)

    def _convert_raw_responses_to_llm_responses(
            self, raw_responses: dict[str, dict[str, Any]],
            original_texts: Optional[dict[str, str]] = None,
    ) -> dict[str, LLMResponse]:
        """Convert raw response dicts to LLMResponse objects. Override in subclasses if needed."""
        # Default implementation - subclasses should override for proper conversion
        return {
            k: LLMResponse(text=v.get("text", ""), thinking=None, raw_response=v)
            for k, v in raw_responses.items()
        }
