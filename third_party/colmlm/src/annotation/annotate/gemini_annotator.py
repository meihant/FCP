import re
import string
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Any, TYPE_CHECKING

import Levenshtein
from google.genai.types import GenerateContentResponse

from annotation.annotate.llm_interface import BaseAnnotator, LLMResponse, Prompt
from annotation.common import extract_annotations, Annotation, FACT_OPEN_TAG_PATTERN
from annotation.gemini_utils import (
    GeminiGenerationConfig,
    GeminiClientContextManager,
    Prompt as GeminiPrompt, ChunkingConfig,
    ChunkResponseWithOffset, run_gemini_async,
)

if TYPE_CHECKING:
    from annotation.annotate.sharded_cache import ShardedCache


def _get_leading_whitespace(text: str) -> str:
    """Extract leading whitespace from text."""
    match = re.match(r'^(\s*)', text)
    return match.group(1) if match else ''


def _get_trailing_whitespace(text: str) -> str:
    """Extract trailing whitespace from text."""
    match = re.search(r'(\s*)$', text)
    return match.group(1) if match else ''


def _strip_fact_tags(text: str) -> str:
    """Remove all fact tags from text, preserving the content inside."""
    text = FACT_OPEN_TAG_PATTERN.sub('', text)
    text = text.replace('</FACT>', '')
    return text


def _fix_annotated_chunk_whitespace(original_chunk: str, annotated_chunk: str) -> str:
    """
    Fix leading/trailing whitespace in an annotated chunk to match the original.
    
    Whitespace is always added OUTSIDE of fact tags to preserve annotations.
    """
    if not annotated_chunk:
        return original_chunk

    stripped_annotated = _strip_fact_tags(annotated_chunk)

    expected_leading = _get_leading_whitespace(original_chunk)
    expected_trailing = _get_trailing_whitespace(original_chunk)
    actual_leading = _get_leading_whitespace(stripped_annotated)
    actual_trailing = _get_trailing_whitespace(stripped_annotated)

    result = annotated_chunk

    if expected_leading != actual_leading:
        result = result.lstrip()
        result = expected_leading + result

    if expected_trailing != actual_trailing:
        result = result.rstrip()
        result = result + expected_trailing

    return result


# Characters considered as whitespace or punctuation for edit tolerance
_WHITESPACE_AND_PUNCTUATION = set(string.whitespace + string.punctuation)


def _is_whitespace_or_punctuation(char: str) -> bool:
    """Check if a character is whitespace or punctuation."""
    return char in _WHITESPACE_AND_PUNCTUATION


def _reconstruct_annotated_text(text: str, annotations: list[Annotation]) -> str:
    """
    Reconstruct annotated text from plain text and annotations.
    
    Args:
        text: The plain text without any tags
        annotations: List of Annotation objects with span positions relative to text
        
    Returns:
        Text with <FACT q="...">...</FACT> tags inserted at annotation positions
    """
    if not annotations:
        return text

    # Sort annotations by start position
    sorted_annotations = sorted(annotations, key=lambda a: a.span_start)

    result_parts = []
    current_pos = 0

    for ann in sorted_annotations:
        # Add text before this annotation
        result_parts.append(text[current_pos:ann.span_start])

        # Add the annotated span with tags
        span_text = text[ann.span_start:ann.span_end]
        if ann.annotation_question is not None:
            result_parts.append(f'<FACT q="{ann.annotation_question}">{span_text}</FACT>')
        else:
            result_parts.append(f'<FACT>{span_text}</FACT>')

        current_pos = ann.span_end

    # Add remaining text after last annotation
    result_parts.append(text[current_pos:])

    return ''.join(result_parts)


def _fix_annotated_text_with_levenshtein(original_text: str, annotated_text: str,
                                         validate_output: bool = True) -> str:
    """
    Fix whitespace/punctuation differences between original and annotated text.
    
    This function attempts to correct the annotated text when the only differences
    from the original are whitespace or punctuation characters that are NOT inside
    any annotation span. If any edit would alter annotation content or involves
    non-whitespace/punctuation characters, the original annotated text is returned.
    
    Args:
        original_text: The original text that was annotated
        annotated_text: The annotated text with <FACT> tags
        
    Returns:
        Corrected annotated text if only acceptable edits found, else original annotated_text
    """
    if not annotated_text:
        return annotated_text

    # Step 1: Extract annotations and get stripped text
    annotations, stripped_annotated_text = extract_annotations(annotated_text)

    # If texts are already identical, nothing to do
    if stripped_annotated_text == original_text:
        return annotated_text

    # Step 2: Get edit operations
    editops = Levenshtein.editops(stripped_annotated_text, original_text)

    if not editops:
        return annotated_text

    # Step 4-7: Process edit operations and compute new annotation offsets
    new_annotations: list[Annotation] = []
    annotation_iter = iter(annotations)
    try:
        next_annotation = next(annotation_iter)
    except StopIteration:
        next_annotation = None

    edit_offset = 0

    for op_type, src_pos, dst_pos in editops:
        # Process annotations that end before this edit position
        while next_annotation is not None and next_annotation.span_end <= src_pos:
            # Apply offset to annotation
            adjusted_annotation = Annotation(
                span_start=next_annotation.span_start + edit_offset,
                span_end=next_annotation.span_end + edit_offset,
                annotated_text=next_annotation.annotated_text,
                annotation_question=next_annotation.annotation_question,
                annotation_answer=next_annotation.annotation_answer,
            )
            new_annotations.append(adjusted_annotation)
            try:
                next_annotation = next(annotation_iter)
            except StopIteration:
                next_annotation = None

        # Check if edit is inside an annotation span (using next_annotation)
        is_inside_annotation = next_annotation is not None and next_annotation.span_start <= src_pos < next_annotation.span_end

        # Check if the edit involves only whitespace/punctuation
        src_char = stripped_annotated_text[src_pos] if src_pos < len(stripped_annotated_text) else ''
        dst_char = original_text[dst_pos] if dst_pos < len(original_text) else ''

        if op_type == 'replace':
            if is_inside_annotation:
                return annotated_text
            if not (_is_whitespace_or_punctuation(src_char) or _is_whitespace_or_punctuation(dst_char)):
                return annotated_text
            # No offset change for replace
        elif op_type == 'insert':
            if not _is_whitespace_or_punctuation(dst_char):
                return annotated_text
            if is_inside_annotation and next_annotation.span_start < src_pos:
                # if we insert exactly at src_pos then actually the annotation will not be affected by this
                return annotated_text
            edit_offset += 1
        elif op_type == 'delete':
            if is_inside_annotation:
                return annotated_text
            if not _is_whitespace_or_punctuation(src_char):
                return annotated_text
            edit_offset -= 1

    # Step 8: Process remaining annotations after all edits
    while next_annotation is not None:
        adjusted_annotation = Annotation(
            span_start=next_annotation.span_start + edit_offset,
            span_end=next_annotation.span_end + edit_offset,
            annotated_text=next_annotation.annotated_text,
            annotation_question=next_annotation.annotation_question,
            annotation_answer=next_annotation.annotation_answer,
        )
        new_annotations.append(adjusted_annotation)
        try:
            next_annotation = next(annotation_iter)
        except StopIteration:
            next_annotation = None

    # Step 10-11: Apply edits and verify
    transformed_text = Levenshtein.apply_edit(editops, stripped_annotated_text, original_text)
    assert transformed_text == original_text, (
        f"Levenshtein apply_edit sanity check failed: "
        f"transformed={transformed_text!r}, original={original_text!r}"
    )

    if validate_output:
        assert len(new_annotations) == len(annotations), (
            f"Number of annotations changed: "
            f"new={len(new_annotations)}, original={len(annotations)}"
        )
        for annotation_old, annotation_new in zip(annotations, new_annotations):
            assert annotation_old.annotated_text == annotation_new.annotated_text
            assert annotation_old.annotation_question == annotation_new.annotation_question
            assert original_text[annotation_new.span_start:annotation_new.span_end] == annotation_new.annotated_text

    # Step 12-13: Reconstruct and return
    return _reconstruct_annotated_text(original_text, new_annotations)


def _merge_annotated_chunks_with_offsets(
        original_text: str,
        chunk_responses: list[ChunkResponseWithOffset],
) -> str:
    """
    Merge annotated chunks while preserving original whitespace at boundaries.
    
    Uses the stored character offsets to extract original chunks without re-tokenizing.
    
    Args:
        original_text: The original full text that was split into chunks
        chunk_responses: List of ChunkResponseWithOffset with responses and offsets
        
    Returns:
        Combined annotated text with corrected whitespace
    """
    # Extract original chunks using offsets
    original_chunks = []
    for i, cr in enumerate(chunk_responses):
        start = cr.offset
        if i + 1 < len(chunk_responses):
            end = chunk_responses[i + 1].offset
        else:
            end = len(original_text)
        original_chunks.append(original_text[start:end])

    # Fix whitespace for each chunk, then apply Levenshtein-based correction
    fixed_chunks = []
    for orig, cr in zip(original_chunks, chunk_responses):
        # First fix leading/trailing whitespace
        chunk = _fix_annotated_chunk_whitespace(orig, cr.response.text or '')
        # Then apply Levenshtein-based whitespace/punctuation correction
        chunk = _fix_annotated_text_with_levenshtein(orig, chunk)
        fixed_chunks.append(chunk)

    return ''.join(fixed_chunks)


_FLEX_SERVICE_TIER = "flex"


@dataclass
class GeminiAnnotatorGenerationConfig:
    # ~ how many thinking tokens per prompt token do we allow (excluding system instruction)
    thinking_factor: float
    generation_kwargs: dict
    # Chunking configuration for chat-based approach (only the token limit)
    max_input_chunk_tokens: Optional[int] = None
    # Flex inference mode: cheaper but higher latency. Opt-in.
    # When enabled, injects service_tier='flex' into the Gemini API call.
    use_flex: bool = False


class GeminiAnnotator(BaseAnnotator):
    """Gemini annotator using gemini_utils infrastructure"""

    def __init__(
            self,
            model_name: str,
            api_key: Optional[str],
            system_prompt: str,
            prompt_template: str,
            generation_config: GeminiAnnotatorGenerationConfig,
            max_workers: int = 32,
            max_rpm: Optional[int] = None,
            save_every_n: Optional[int] = None,
            cache_file: Optional[Path] = None,
            cache: Optional["ShardedCache"] = None,
            continue_prompt_template: Optional[str] = None,
            use_system_instruction_cache: bool = False,
    ):
        """
        Initialize Gemini annotator
        
        Args:
            model_name: Gemini model name
            api_key: Google API key
            system_prompt: System instruction
            prompt_template: Template for initial/single prompts (loaded from prompt.txt)
            generation_config: Generation configuration
            max_workers: Maximum number of concurrent workers
            max_rpm: Maximum requests per minute (for rate limiting)
            save_every_n: Save checkpoint every N completions
            cache_file: Path to single JSON cache file (legacy mode)
            cache: ShardedCache instance for sharded cache mode (preferred)
            continue_prompt_template: Template for continuation chunks (loaded from continue_prompt.txt)
        """
        super().__init__(model_name, system_prompt, prompt_template)

        self.generation_config = generation_config
        self.api_key = api_key
        self.max_workers = max_workers
        self.max_rpm = max_rpm
        self.save_every_n = save_every_n
        self.cache_file = cache_file
        self.cache = cache
        self.continue_prompt_template = continue_prompt_template
        self.use_system_instruction_cache = use_system_instruction_cache

    def get_annotator_details(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "system_prompt": self.system_prompt,
            "prompt_template": self.prompt_template,
            "generation_config": self.generation_config.generation_kwargs,
        }

    def _build_gemini_config(self) -> GeminiGenerationConfig:
        """Build GeminiGenerationConfig from GenerationConfig.

        When use_flex is enabled, injects service_tier='flex' into the generation kwargs
        to use Gemini's cheaper, higher-latency flex inference mode.
        """
        system_instruction_length = self.count_tokens(text=self.system_prompt)

        gen_kwargs = dict(system_instruction=self.system_prompt, **self.generation_config.generation_kwargs)
        if self.generation_config.use_flex:
            gen_kwargs['service_tier'] = _FLEX_SERVICE_TIER

        # noinspection PyTypeChecker
        generation_config = GeminiGenerationConfig(
            genai_config=gen_kwargs,
            thinking_factor=self.generation_config.thinking_factor,
            num_output_tokens_excluding_thinking_factor=system_instruction_length,
        )
        return generation_config

    def _get_chunking_config(self) -> Optional[ChunkingConfig]:
        """Build ChunkingConfig if chunking is enabled."""
        if self.generation_config.max_input_chunk_tokens is None:
            return None
        if self.continue_prompt_template is None:
            raise ValueError(
                "continue_prompt_template must be provided when max_input_chunk_tokens is set. "
                "Create a continue_prompt.txt file in the prompt version directory."
            )
        return ChunkingConfig(
            max_input_chunk_tokens=self.generation_config.max_input_chunk_tokens,
            continuation_chunk_prompt_template=self.continue_prompt_template,
        )

    def annotate_batch(self, prompts: list[Prompt]) -> dict[str, LLMResponse]:
        """Annotate batch using gemini_utils infrastructure"""

        # Get chunking config if enabled
        chunking_config = self._get_chunking_config()
        use_chunking = chunking_config is not None

        # Convert to GeminiPrompt format
        # Always pass raw content; formatting is handled in gemini_utils
        gemini_prompts = [
            GeminiPrompt(prompt=p.prompt, id=p.id)
            for p in prompts
        ]

        # Build mapping from prompt_id to original text for whitespace fixing
        prompt_id_to_text = {p.id: p.prompt for p in prompts}

        # Build Gemini generation config
        gemini_config = self._build_gemini_config()

        # Use gemini_utils to run multiprocess annotation
        gemini_results = run_gemini_async(
            prompts=gemini_prompts,
            num_workers=self.max_workers,
            api_key=self.api_key,
            model=self.model_name,
            generation_config=gemini_config,
            save_every_n=self.save_every_n,
            output_file=self.cache_file,
            cache=self.cache,
            max_rpm=self.max_rpm,
            chunking_config=chunking_config,
            prompt_template=self.prompt_template,
            use_system_instruction_cache=self.use_system_instruction_cache,
        )

        # Convert responses to LLMResponse
        results = {}
        for prompt_id, gemini_response in gemini_results.items():
            if use_chunking:
                gemini_response: list[ChunkResponseWithOffset]
                original_text = prompt_id_to_text.get(prompt_id, '')
                combined_text = _merge_annotated_chunks_with_offsets(
                    original_text=original_text,
                    chunk_responses=gemini_response,
                )
                results[prompt_id] = LLMResponse(
                    text=combined_text,
                    thinking=None,
                    raw_response=[
                        {"response": r.response.model_dump(mode="json"), "offset": r.offset}
                        for r in gemini_response
                    ]
                )
            else:
                gemini_response: GenerateContentResponse
                results[prompt_id] = LLMResponse(
                    text=gemini_response.text,
                    thinking=None,
                    raw_response=gemini_response.model_dump(mode="json")
                )

        return results

    def count_tokens(self, text: str) -> int:
        """Count tokens in text"""
        with GeminiClientContextManager(self.api_key) as client:
            result = client.count_tokens(
                model=self.model_name,
                contents=text
            )
            return result.total_tokens

    def _convert_raw_responses_to_llm_responses(
            self,
            raw_responses: dict[str, Any],
            original_texts: Optional[dict[str, str]] = None,
    ) -> dict[str, LLMResponse]:
        """Convert raw response dicts to LLMResponse objects for Gemini.
        
        Handles both formats:
        - Single response: dict (non-chunked)
        - Chunked response: list[dict] with "response" and "offset" keys

        Args:
            raw_responses: Dict mapping sample IDs to raw response dicts
            original_texts: Optional dict mapping sample IDs to original text.
                Required for whitespace fixing in chunked responses.
        """
        results = {}
        for sample_id, raw_response in raw_responses.items():
            if isinstance(raw_response, list):
                chunk_responses = [
                    ChunkResponseWithOffset(
                        response=GenerateContentResponse.model_validate(r["response"]),
                        offset=r["offset"]
                    )
                    for r in raw_response
                ]

                # Apply whitespace fixing if we have original text
                original_text = original_texts.get(sample_id, '') if original_texts else ''
                if not original_text:
                    combined_text = ''.join([x.response.text for x in chunk_responses])
                else:
                    combined_text = _merge_annotated_chunks_with_offsets(
                        original_text=original_text,
                        chunk_responses=chunk_responses,
                    )

                results[sample_id] = LLMResponse(
                    raw_response=raw_response,
                    thinking=None,
                    text=combined_text
                )
            else:
                # Non-chunked response: single dict
                gemini_response = GenerateContentResponse.model_validate(raw_response)
                results[sample_id] = LLMResponse(
                    raw_response=raw_response,
                    text=gemini_response.text,
                    thinking=None
                )
        return results
