"""
Hybrid annotator combining MLM span detection with targeted question generation.

This annotator:
1. Uses an MLM model to predict fact spans (<FACT>...</FACT>)
2. Adds fact IDs to the annotated text
3. Creates prompts for each fact ID asking for its question
4. Generates all questions in parallel using either:
   - vLLM with automatic prefix caching (APC) and document interleaving
   - Transformers with explicit batched prefilling
5. Places generated questions back into the fact tags

The vLLM implementation uses automatic prefix caching, with document interleaving
to maximize cache hits while avoiding cache eviction.
"""

import atexit
import gc
import os
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, List, Tuple

import torch
from loguru import logger
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)

from annotation.annotate.llm_interface import BaseAnnotator, LLMResponse, Prompt
from annotation.annotate.mlm_annotator import MLMAnnotator
from annotation.training.common import load_prompt_from_file
from annotation.training.question_generator.dataset_utils import (
    remove_questions_and_add_fact_ids,
    insert_questions_into_context,
    count_facts_in_context,
    build_prompt_suffix,
    parse_generated_qa_output,
    has_qa_special_tokens,
    is_valid_new_format_qa_output,
    DOC_SEP_TOKEN,
)
from consts import PROMPTS_DIR, TMP_DIR


@dataclass(kw_only=True)
class QuestionHybridMLMConfig:
    """Configuration for the MLM component of the question hybrid annotator."""
    model_name_or_path: str
    max_seq_length: int = 512
    batch_size: int = 32
    use_peft: bool = False
    base_model_name_or_path: Optional[str] = None

    def __post_init__(self):
        if self.use_peft and self.base_model_name_or_path is None:
            raise ValueError("base_model_name_or_path is required when use_peft is True")


@dataclass(kw_only=True)
class QuestionGeneratorConfig:
    """Configuration for the question generator model."""
    model_name_or_path: str
    base_model_name_or_path: Optional[str] = None
    use_peft: bool = False
    max_question_tokens: int = 64
    dtype: str = "bfloat16"
    generate_kwargs: dict = None
    merge_with_hf_defaults: bool = True
    # Prompt configuration - should match training
    use_chat_template: bool = True
    system_prompt_path: Optional[Path] = None
    user_prompt_template_path: Optional[Path] = None
    # Optional stop strings - generation stops when any of these are encountered
    stop_strings: Optional[list[str]] = None
    # Document chunking - limits fact-to-prompt distance for long documents
    max_fact_to_end_tokens: Optional[int] = None  # Max tokens from first fact to end of chunk. None = no chunking.
    next_chunk_buffer_size: Optional[int] = None  # Tokens from next chunk appended as context buffer.

    def __post_init__(self):
        if self.generate_kwargs is None:
            self.generate_kwargs = {}
        if self.use_peft and self.base_model_name_or_path is None:
            raise ValueError("base_model_name_or_path is required when use_peft is True")
        if self.system_prompt_path is not None and not self.system_prompt_path.is_absolute():
            self.system_prompt_path = PROMPTS_DIR / self.system_prompt_path
        if self.user_prompt_template_path is not None and not self.user_prompt_template_path.is_absolute():
            self.user_prompt_template_path = PROMPTS_DIR / self.user_prompt_template_path
        assert (self.max_fact_to_end_tokens is None) == (self.next_chunk_buffer_size is None), \
            "Must specify both max_fact_to_end_tokens and next_chunk_buffer_size or neither"


@dataclass(kw_only=True)
class QuestionHybridModelConfig:
    """Combined configuration for the question hybrid annotator models."""
    mlm_config: QuestionHybridMLMConfig
    question_generator_config: QuestionGeneratorConfig
    device: str = "cuda"
    trust_remote_code: bool = False
    minibatch_document_interleave_size: int = 8
    max_retries_for_broken_annotations: int = 0
    # When True, run span_repair.repair_document on each annotated text before
    # returning it. The repaired text is what gets saved as the annotation output.
    apply_span_repair: bool = False

    def get_cache_ready_details(self) -> dict:
        details: dict[str, Any] = dict(
            mlm_model_name_or_path=self.mlm_config.model_name_or_path,
            mlm_max_seq_length=self.mlm_config.max_seq_length,
            mlm_use_peft=self.mlm_config.use_peft,
            mlm_base_model_name_or_path=self.mlm_config.base_model_name_or_path,
            qgen_model_name_or_path=self.question_generator_config.model_name_or_path,
            qgen_use_peft=self.question_generator_config.use_peft,
            qgen_base_model_name_or_path=self.question_generator_config.base_model_name_or_path,
            qgen_max_question_tokens=self.question_generator_config.max_question_tokens,
            qgen_dtype=self.question_generator_config.dtype,
            qgen_generate_kwargs=self.question_generator_config.generate_kwargs,
            qgen_merge_with_hf_defaults=self.question_generator_config.merge_with_hf_defaults,
            qgen_use_chat_template=self.question_generator_config.use_chat_template,
            qgen_system_prompt_path=str(
                self.question_generator_config.system_prompt_path) if self.question_generator_config.system_prompt_path else None,
            qgen_user_prompt_template_path=str(
                self.question_generator_config.user_prompt_template_path) if self.question_generator_config.user_prompt_template_path else None,
        )
        if self.question_generator_config.stop_strings:
            details["qgen_stop_strings"] = self.question_generator_config.stop_strings
        if self.question_generator_config.max_fact_to_end_tokens:
            details["qgen_max_fact_to_end_tokens"] = self.question_generator_config.max_fact_to_end_tokens
        if self.question_generator_config.next_chunk_buffer_size:
            details["qgen_next_chunk_buffer_size"] = self.question_generator_config.next_chunk_buffer_size
        if self.apply_span_repair:
            details["apply_span_repair"] = True
        return details


class BaseQuestionGenerator(ABC):
    """Abstract base class for question generation backends."""

    @abstractmethod
    def generate_questions_for_documents(
            self,
            documents: list[tuple[str, str, list[int]]],
            seed: Optional[int] = None,
    ) -> dict[str, dict[int, str]]:
        """
        Generate questions for multiple documents.
        
        Args:
            documents: List of (doc_id, context_with_ids, fact_ids) tuples
            seed: Optional random seed for sampling. Used for retrying broken annotations.
            
        Returns:
            Dict mapping doc_id to {fact_id: question} dict
        """
        pass

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        pass


class VLLMQuestionGenerator(BaseQuestionGenerator):
    """
    Question generator using vLLM with automatic prefix caching.
    
    Sends raw text prompts to vLLM and relies on automatic prefix caching (APC)
    to deduplicate shared document prefixes. Documents are interleaved within
    minibatches to maximize cache hits.
    """

    def __init__(
            self,
            config: QuestionGeneratorConfig,
            minibatch_size: int,
            trust_remote_code: bool = False,
            tensor_parallel_size: int = 1,
            gpu_memory_utilization: float = 0.9,
            generate_batch_size: int = 20_000,
    ):
        from vllm import LLM, SamplingParams

        self.config = config
        self.minibatch_size = minibatch_size
        self.generate_batch_size = generate_batch_size
        self._merged_model_tmpdir = None

        model_path = config.model_name_or_path
        tokenizer_path = config.model_name_or_path

        if config.use_peft and config.base_model_name_or_path:
            model_path = self._merge_peft_model(config.base_model_name_or_path, config.model_name_or_path)
            tokenizer_path = config.model_name_or_path

        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            trust_remote_code=trust_remote_code,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.llm = LLM(
            model=model_path,
            tokenizer=tokenizer_path,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=config.dtype,
            trust_remote_code=trust_remote_code,
            enable_prefix_caching=True,
        )

        self.sampling_kwargs = self._build_sampling_kwargs()
        self.sampling_params = SamplingParams(**self.sampling_kwargs)

        # Load prompts from files if specified
        self.system_prompt = None
        self.user_prompt_template = None
        if config.system_prompt_path is not None:
            self.system_prompt = load_prompt_from_file(config.system_prompt_path)
            logger.info(f"Loaded system prompt from {config.system_prompt_path}")
        if config.user_prompt_template_path is not None:
            self.user_prompt_template = load_prompt_from_file(config.user_prompt_template_path)
            logger.info(f"Loaded user prompt template from {config.user_prompt_template_path}")

        logger.info(f"Initialized vLLM question generator (offline) with prefix caching, "
                    f"minibatch_size={minibatch_size}, generate_batch={generate_batch_size}")
        logger.info(f"Sampling kwargs: {self.sampling_kwargs}")

    def _convert_stop_strings_to_token_ids(self) -> Optional[List[int]]:
        """Convert stop strings to token IDs, raising error if any string is not a single token."""
        if self.config.stop_strings is None:
            return None

        stop_token_ids = []
        for s in self.config.stop_strings:
            token_ids = self.tokenizer.encode(s, add_special_tokens=False)
            if len(token_ids) != 1:
                raise ValueError(
                    f"Stop string '{s}' must correspond to exactly one token, "
                    f"but got {len(token_ids)} tokens: {token_ids}"
                )
            stop_token_ids.append(token_ids[0])
        return stop_token_ids

    def _build_sampling_kwargs(self) -> dict:
        """Build sampling kwargs, optionally merging with HuggingFace model defaults."""
        base_kwargs = dict(
            max_tokens=self.config.max_question_tokens,
            skip_special_tokens=False,
            **self.config.generate_kwargs,
        )
        stop_token_ids = self._convert_stop_strings_to_token_ids()
        if stop_token_ids is not None:
            base_kwargs['stop_token_ids'] = stop_token_ids
        if self.config.merge_with_hf_defaults:
            model_default_sampling_params = self.llm.llm_engine.model_config.get_diff_sampling_param()
            return {**model_default_sampling_params, **base_kwargs}
        return base_kwargs

    def _merge_peft_model(self, base_model_path: str, peft_model_path: str) -> str:
        """Merge PEFT adapter with base model and save to temp directory."""
        tokenizer = AutoTokenizer.from_pretrained(peft_model_path)

        logger.info(f"Loading base model from {base_model_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            dtype=torch.bfloat16,
            device_map="cpu",
        )
        base_model.resize_token_embeddings(len(tokenizer))

        logger.info(f"Loading PEFT adapter from {peft_model_path}")
        model = PeftModel.from_pretrained(base_model, peft_model_path)

        logger.info("Merging PEFT adapter into base model")
        model = model.merge_and_unload()

        self._merged_model_tmpdir = tempfile.TemporaryDirectory(prefix="qgen_merged_peft_",
                                                                dir=str(TMP_DIR))
        atexit.register(self._cleanup_merged_model)
        merged_model_path = self._merged_model_tmpdir.name

        logger.info(f"Saving merged model to {merged_model_path}")
        model.save_pretrained(merged_model_path)
        tokenizer.save_pretrained(merged_model_path)

        del model
        del base_model
        gc.collect()
        torch.cuda.empty_cache()

        return merged_model_path

    def _cleanup_merged_model(self):
        """Cleanup temporary merged model directory."""
        if self._merged_model_tmpdir is not None:
            logger.info(f"Cleaning up merged model directory: {self._merged_model_tmpdir.name}")
            self._merged_model_tmpdir.cleanup()
            self._merged_model_tmpdir = None

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _format_prompt_text(self, context_with_ids: str, fact_id: int) -> str:
        """Format a prompt as a raw text string for vLLM."""
        suffix_str = build_prompt_suffix(fact_id, self.user_prompt_template)
        user_content = context_with_ids + DOC_SEP_TOKEN + suffix_str

        if self.config.use_chat_template:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": user_content})
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        else:
            return user_content

    def generate_questions_for_documents(
            self,
            documents: list[tuple[str, str, list[int]]],
            seed: Optional[int] = None,
    ) -> dict[str, dict[int, str]]:
        """
        Generate questions for all facts in all documents.

        Args:
            documents: List of (doc_id, context_with_ids, fact_ids) tuples
            seed: Optional random seed for sampling. Used for retrying broken annotations.

        Returns:
            Dict mapping doc_id to {fact_id: question} dict
        """
        from vllm import SamplingParams

        all_results: dict[str, dict[int, str]] = {doc_id: {} for doc_id, _, _ in documents}

        if not documents:
            return all_results

        # Use seed-specific sampling params if provided
        sampling_params = self.sampling_params
        if seed is not None:
            sampling_params = SamplingParams(**{**self.sampling_kwargs, 'seed': seed})

        # Build interleaved request order to maximize prefix cache hits
        interleaved_order: list[tuple[str, int]] = []
        doc_id_to_context: dict[str, str] = {doc_id: context for doc_id, context, _ in documents}

        for mb_start in range(0, len(documents), self.minibatch_size):
            mb_end = min(mb_start + self.minibatch_size, len(documents))
            mb_docs = documents[mb_start:mb_end]

            mb_facts = [(doc_id, fact_ids) for doc_id, _, fact_ids in mb_docs]
            max_facts = max(len(fids) for _, fids in mb_facts) if mb_facts else 0

            for fact_idx in range(max_facts):
                for doc_id, fids in mb_facts:
                    if fact_idx < len(fids):
                        interleaved_order.append((doc_id, fids[fact_idx]))

        if not interleaved_order:
            return all_results

        logger.info(f"Generating {len(interleaved_order)} questions with vLLM offline engine")

        pbar = tqdm(total=len(interleaved_order), desc="Generating questions")

        batch_prompts: list[str] = []
        batch_metadata: list[tuple[str, int]] = []

        for doc_id, fact_id in interleaved_order:
            context = doc_id_to_context[doc_id]
            prompt_text = self._format_prompt_text(context, fact_id)
            batch_prompts.append(prompt_text)
            batch_metadata.append((doc_id, fact_id))

            if len(batch_prompts) >= self.generate_batch_size:
                outputs = self.llm.generate(batch_prompts, sampling_params, use_tqdm=True)
                for (did, fid), output in zip(batch_metadata, outputs):
                    question = output.outputs[0].text.strip() if output.outputs else ""
                    all_results[did][fid] = question
                pbar.update(len(batch_prompts))
                batch_prompts.clear()
                batch_metadata.clear()

        if batch_prompts:
            outputs = self.llm.generate(batch_prompts, sampling_params, use_tqdm=True)
            for (did, fid), output in zip(batch_metadata, outputs):
                question = output.outputs[0].text.strip() if output.outputs else ""
                all_results[did][fid] = question
            pbar.update(len(batch_prompts))

        pbar.close()
        return all_results


class TransformersQuestionGenerator(BaseQuestionGenerator):
    """
    Question generator using Transformers with explicit KV cache prefilling.
    
    For each document:
    1. Prefill the KV cache with the annotated document context
    2. For each fact, append the question prompt and generate using the cached KV
    3. This reuses the context encoding for all facts in the document
    """

    def __init__(
            self,
            config: QuestionGeneratorConfig,
            device: str = "cuda",
            trust_remote_code: bool = False,
    ):
        self.config = config
        self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=trust_remote_code,
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        torch_dtype = dtype_map.get(config.dtype, torch.bfloat16)

        if config.use_peft and config.base_model_name_or_path:
            logger.info(f"Loading base model from {config.base_model_name_or_path}")
            base_model = AutoModelForCausalLM.from_pretrained(
                config.base_model_name_or_path,
                dtype=torch_dtype,
                device_map=device,
                trust_remote_code=trust_remote_code,
            )
            base_model.resize_token_embeddings(len(self.tokenizer))

            logger.info(f"Loading PEFT adapter from {config.model_name_or_path}")
            self.model = PeftModel.from_pretrained(base_model, config.model_name_or_path)
            self.model = self.model.merge_and_unload()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                config.model_name_or_path,
                dtype=torch_dtype,
                device_map=device,
                trust_remote_code=trust_remote_code,
            )

        self.model.eval()

        # Load prompts from files if specified
        self.system_prompt = None
        self.user_prompt_template = None
        if config.system_prompt_path is not None:
            self.system_prompt = load_prompt_from_file(config.system_prompt_path)
            logger.info(f"Loaded system prompt from {config.system_prompt_path}")
        if config.user_prompt_template_path is not None:
            self.user_prompt_template = load_prompt_from_file(config.user_prompt_template_path)
            logger.info(f"Loaded user prompt template from {config.user_prompt_template_path}")

        logger.info("Initialized Transformers question generator with explicit KV cache prefilling")

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _format_context_for_prefill(self, context: str) -> str:
        """
        Format the context for prefilling WITHOUT message end tokens.
        
        Uses continue_final_message=True to get partial message that can be
        continued with the question prompt suffix.
        
        Structure: [system (if any)][user message start][context][DOC_SEP] (no message end)
        
        Note: We include DOC_SEP_TOKEN in the prefill so that it's cached
        and consistent with training format.
        """
        if not self.config.use_chat_template:
            # Plain text continuation format
            return f"{context}{DOC_SEP_TOKEN}"

        content_with_sep = f"{context}{DOC_SEP_TOKEN}"
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": content_with_sep})

        formatted = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )
        return formatted

    def _format_question_suffix_with_generation_prompt(self, fact_id: int) -> str:
        """
        Format the question prompt suffix WITH message end tokens and generation prompt.
        
        This completes the user message started in prefill and adds generation prompt.
        We use a trick: format full message with question, then subtract the prefix-only part.
        
        Structure: [prompt_suffix][user message end][assistant start]
        
        Note: The prefill already includes DOC_SEP_TOKEN, so we only need the prompt suffix here.
        """
        prompt_suffix = build_prompt_suffix(fact_id, self.user_prompt_template)

        if not self.config.use_chat_template:
            # Plain text continuation format
            return prompt_suffix

        prefix_content = "PREFIX_MARKER"
        full_content = f"{prefix_content}{prompt_suffix}"

        messages_full = [{"role": "user", "content": full_content}]
        full_formatted = self.tokenizer.apply_chat_template(
            messages_full,
            tokenize=False,
            add_generation_prompt=True,
        )

        messages_prefix = [{"role": "user", "content": prefix_content}]
        prefix_formatted = self.tokenizer.apply_chat_template(
            messages_prefix,
            tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
        )

        suffix = full_formatted[len(prefix_formatted):]
        return suffix

    @torch.no_grad()
    def _prefill_context(self, context_with_ids: str) -> Tuple[torch.Tensor, Any]:
        """
        Prefill the KV cache with the document context.
        
        Returns:
            Tuple of (prefix_input_ids, past_key_values)
        """
        prefix_text = self._format_context_for_prefill(context_with_ids)
        prefix_inputs = self.tokenizer(
            prefix_text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=4096,
        ).to(self.device)

        outputs = self.model(
            **prefix_inputs,
            use_cache=True,
            return_dict=True,
        )

        return prefix_inputs["input_ids"], outputs.past_key_values

    @torch.no_grad()
    def _generate_with_cached_prefix(
            self,
            prefix_length: int,
            past_key_values: Any,
            suffix_text: str,
    ) -> str:
        """
        Generate a question using a prefilled KV cache.
        
        Args:
            prefix_length: Number of tokens in the prefilled prefix
            past_key_values: Cached KV from the prefix
            suffix_text: Text to append (question prompt + generation prompt)
            
        Returns:
            Generated question text
        """
        suffix_inputs = self.tokenizer(
            suffix_text,
            return_tensors="pt",
            padding=False,
            add_special_tokens=False,
        ).to(self.device)

        suffix_ids = suffix_inputs["input_ids"]

        position_ids = torch.arange(
            prefix_length,
            prefix_length + suffix_ids.shape[1],
            dtype=torch.long,
            device=self.device,
        ).unsqueeze(0)

        generate_kwargs = dict(
            input_ids=suffix_ids,
            past_key_values=past_key_values,
            position_ids=position_ids,
            max_new_tokens=self.config.max_question_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
            **self.config.generate_kwargs,
        )
        outputs = self.model.generate(**generate_kwargs)

        generated_ids = outputs[0][suffix_ids.shape[1]:]
        question = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return question

    @torch.no_grad()
    def generate_questions_for_documents(
            self,
            documents: list[tuple[str, str, list[int]]],
            seed: Optional[int] = None,
    ) -> dict[str, dict[int, str]]:
        """
        Generate questions using explicit KV cache prefilling.
        
        For each document:
        1. Prefill the KV cache with context (partial user message, no end tokens)
        2. For each fact, append question prompt + message end + generation prompt
        3. Generate question reusing the cached KV
        """
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        all_results: dict[str, dict[int, str]] = {}

        for doc_id, context_with_ids, fact_ids in tqdm(documents, desc="Generating questions"):
            all_results[doc_id] = {}

            if not fact_ids:
                continue

            prefix_ids, past_key_values = self._prefill_context(context_with_ids)
            prefix_length = prefix_ids.shape[1]

            for fact_id in fact_ids:
                suffix_text = self._format_question_suffix_with_generation_prompt(fact_id)

                question = self._generate_with_cached_prefix(
                    prefix_length=prefix_length,
                    past_key_values=past_key_values,
                    suffix_text=suffix_text,
                )
                all_results[doc_id][fact_id] = question

        return all_results


class QuestionHybridAnnotator(BaseAnnotator):
    """
    Hybrid annotator combining MLM span detection with targeted question generation.
    
    Pipeline:
    1. MLM annotates fact spans
    2. Add fact IDs to annotated text
    3. Generate questions for each fact ID (vLLM or Transformers backend)
    4. Insert questions back into fact tags
    """

    def __init__(
            self,
            config: QuestionHybridModelConfig,
            use_vllm: bool = True,
            vllm_tensor_parallel_size: int = 1,
            vllm_gpu_memory_utilization: float = 0.9,
    ):
        mlm_config = config.mlm_config
        qgen_config = config.question_generator_config

        super().__init__(
            model_name=f"question_hybrid:{mlm_config.model_name_or_path}+{qgen_config.model_name_or_path}",
            system_prompt=None,
            prompt_template=None,
        )

        self.config = config
        self.device = config.device
        self.use_vllm = use_vllm

        logger.info("Loading MLM annotator for span detection...")
        self.mlm_annotator = MLMAnnotator(
            model_name_or_path=mlm_config.model_name_or_path,
            max_seq_length=mlm_config.max_seq_length,
            batch_size=mlm_config.batch_size,
            device=config.device,
            use_peft=mlm_config.use_peft,
            base_model_name_or_path=mlm_config.base_model_name_or_path,
            trust_remote_code=config.trust_remote_code,
        )

        logger.info("Loading question generator...")
        if use_vllm:
            self.question_generator: BaseQuestionGenerator = VLLMQuestionGenerator(
                config=qgen_config,
                minibatch_size=config.minibatch_document_interleave_size,
                trust_remote_code=config.trust_remote_code,
                tensor_parallel_size=vllm_tensor_parallel_size,
                gpu_memory_utilization=vllm_gpu_memory_utilization,
            )
        else:
            self.question_generator = TransformersQuestionGenerator(
                config=qgen_config,
                device=config.device,
                trust_remote_code=config.trust_remote_code,
            )

        logger.info(f"Initialized QuestionHybridAnnotator (vLLM={use_vllm})")

    def get_annotator_details(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "mlm_annotator": self.mlm_annotator.get_annotator_details(),
            "use_vllm": self.use_vllm,
        }

    def count_tokens(self, text: str) -> int:
        """Count tokens using MLM tokenizer."""
        return self.mlm_annotator.count_tokens(text)

    def annotate_batch(self, prompts: list[Prompt]) -> dict[str, LLMResponse]:
        """
        Annotate a batch of texts.
        
        Pipeline:
        1. MLM annotates spans for all texts (or use pre-annotated if provided in metadata)
        2. Add fact IDs to each annotated text
        3. Generate questions for all facts across all documents
        4. Insert questions back into tags
        
        If a prompt has 'annotated_text_input' in its metadata, that pre-annotated text
        is used instead of running MLM (useful for re-generating questions on existing annotations).
        """
        prompts_needing_mlm = []
        prompts_with_preannotated = []

        for prompt in prompts:
            if prompt.metadata and 'annotated_text_input' in prompt.metadata:
                prompts_with_preannotated.append(prompt)
            else:
                prompts_needing_mlm.append(prompt)

        mlm_results = {}
        if prompts_needing_mlm:
            logger.info(f"Step 1: MLM span annotation for {len(prompts_needing_mlm)} texts")
            mlm_results = self.mlm_annotator.annotate_batch(prompts_needing_mlm)

        if prompts_with_preannotated:
            logger.info(f"Step 1: Using pre-annotated input for {len(prompts_with_preannotated)} texts")

        logger.info("Step 2: Adding fact IDs to annotated texts")
        documents = []
        mlm_annotated_map = {}
        original_context_map: dict[str, str] = {}

        for prompt in prompts_needing_mlm:
            if prompt.id not in mlm_results:
                continue
            mlm_annotated = mlm_results[prompt.id].text
            mlm_annotated_map[prompt.id] = mlm_annotated
            context_with_ids = remove_questions_and_add_fact_ids(mlm_annotated)
            num_facts = count_facts_in_context(context_with_ids)
            original_context_map[prompt.id] = context_with_ids
            documents.append((prompt.id, context_with_ids, list(range(1, num_facts + 1))))

        for prompt in prompts_with_preannotated:
            preannotated = prompt.metadata['annotated_text_input']
            mlm_annotated_map[prompt.id] = preannotated
            context_with_ids = remove_questions_and_add_fact_ids(preannotated)
            num_facts = count_facts_in_context(context_with_ids)
            original_context_map[prompt.id] = context_with_ids
            documents.append((prompt.id, context_with_ids, list(range(1, num_facts + 1))))

        # Apply document chunking if configured
        qgen_config = self.config.question_generator_config
        if qgen_config.max_fact_to_end_tokens is not None:
            documents = self._apply_chunking(documents, qgen_config)

        total_facts = sum(len(fids) for _, _, fids in documents)
        logger.info(f"Step 3: Generating questions for {total_facts} facts "
                    f"across {len(documents)} documents/chunks")
        question_results = self.question_generator.generate_questions_for_documents(documents)

        # Step 3.5: Validate generated questions and optionally retry broken ones
        broken_original_ids = self._validate_and_retry_questions(documents, question_results)
        # Audit the released recipe's exclusions without changing annotation behavior.
        if broken_original_ids and os.environ.get('COLMLM_EXCLUSION_AUDIT'):
            import json
            with open(os.environ['COLMLM_EXCLUSION_AUDIT'], 'a') as audit:
                for identity in sorted(broken_original_ids):
                    audit.write(json.dumps({'id': identity, 'reason': 'official_broken_qa_after_retries'}) + '\n')

        # Merge chunk results back to original document IDs
        # Parse raw generated text into (question, answer) pairs
        merged_questions: dict[str, dict[int, str]] = {}
        merged_answers: dict[str, dict[int, str]] = {}
        for doc_id in question_results:
            original_id = doc_id.rsplit('_chunk', 1)[0] if '_chunk' in doc_id else doc_id
            if original_id in broken_original_ids:
                continue
            if original_id not in merged_questions:
                merged_questions[original_id] = {}
                merged_answers[original_id] = {}
            for fact_id, raw_output in question_results[doc_id].items():
                question, answer = parse_generated_qa_output(raw_output)
                merged_questions[original_id][fact_id] = question
                if answer is not None:
                    merged_answers[original_id][fact_id] = answer

        logger.info("Step 4: Inserting questions and answers into fact tags")
        if self.config.apply_span_repair:
            from annotation.span_repair import repair_document
            logger.info("Span repair enabled: repairing annotated text before save")
        else:
            repair_document = None

        final_results = {}
        for original_id, context_with_ids in original_context_map.items():
            if original_id in broken_original_ids:
                continue
            fact_id_to_question = merged_questions.get(original_id, {})
            fact_id_to_answer = merged_answers.get(original_id, {})
            final_text = insert_questions_into_context(
                context_with_ids, fact_id_to_question, fact_id_to_answer,
            )
            if repair_document is not None:
                final_text = repair_document(final_text)

            final_results[original_id] = LLMResponse(
                text=final_text,
                thinking=None,
                raw_response={
                    "mlm_annotated": mlm_annotated_map.get(original_id, ""),
                    "context_with_ids": context_with_ids,
                    "generated_questions": fact_id_to_question,
                    "generated_answers": fact_id_to_answer,
                },
            )

        return final_results

    def _validate_and_retry_questions(
            self,
            documents: list[tuple[str, str, list[int]]],
            question_results: dict[str, dict[int, str]],
    ) -> set[str]:
        """
        Validate generated questions and optionally retry broken ones.

        Checks each generated output with is_valid_generated_qa_output. If retries are
        configured, re-generates only the broken facts with an incremented seed.
        Updates question_results in-place with retry results.

        Args:
            documents: The (possibly chunked) document list passed to the generator.
            question_results: Raw generation results, updated in-place on retries.

        Returns:
            Set of original document IDs to exclude due to remaining broken annotations.
        """
        # Determine validator based on whether the tokenizer has QA special tokens.
        # Legacy tokenizers (no QA special tokens) produce plain-text questions; skip validation.
        if has_qa_special_tokens(self.question_generator.tokenizer):
            validator = is_valid_new_format_qa_output
        else:
            logger.info("Legacy question generator detected (no QA special tokens): skipping annotation validation")
            return set()

        def _find_broken_docs() -> list[tuple[str, str, list[int]]]:
            broken: list[tuple[str, str, list[int]]] = []
            for doc_id, context, fids in tqdm(documents, desc="Finding invalid outputs"):
                broken_fids = [
                    fid for fid in fids
                    if not validator(
                        question_results.get(doc_id, {}).get(fid, "")
                    )
                ]
                if broken_fids:
                    broken.append((doc_id, context, broken_fids))
            return broken

        max_retries = self.config.max_retries_for_broken_annotations

        # Count initial broken annotations
        initial_broken_docs = _find_broken_docs()
        initial_broken_facts = sum(len(fids) for _, _, fids in initial_broken_docs)
        if initial_broken_facts > 0:
            logger.info(
                f"Found {initial_broken_facts} broken annotation(s) across "
                f"{len(initial_broken_docs)} documents/chunks"
            )
            for doc_id, _, broken_fids in initial_broken_docs:
                for fid in broken_fids:
                    raw = question_results.get(doc_id, {}).get(fid, "")
                    logger.debug(f"Broken annotation doc={doc_id} fact={fid}: {raw[:200]}")
        else:
            logger.info("All generated annotations are valid")
            return set()

        # Retry loop
        for retry_attempt in range(max_retries):
            broken_docs = _find_broken_docs()
            if not broken_docs:
                logger.info(f"All annotations valid after {retry_attempt} retry(ies)")
                break

            total_broken = sum(len(fids) for _, _, fids in broken_docs)
            seed = retry_attempt + 1
            logger.info(
                f"Retry {seed}/{max_retries}: re-generating {total_broken} broken "
                f"annotation(s) across {len(broken_docs)} documents/chunks (seed={seed})"
            )

            retry_results = self.question_generator.generate_questions_for_documents(
                broken_docs, seed=seed,
            )

            for doc_id in retry_results:
                if doc_id not in question_results:
                    question_results[doc_id] = {}
                question_results[doc_id].update(retry_results[doc_id])

        # After all retries, identify original doc IDs that still have broken annotations
        broken_original_ids: set[str] = set()
        remaining_broken_facts = 0
        for doc_id, _, fids in documents:
            original_id = doc_id.rsplit('_chunk', 1)[0] if '_chunk' in doc_id else doc_id
            for fid in fids:
                raw_output = question_results.get(doc_id, {}).get(fid, "")
                if not validator(raw_output):
                    broken_original_ids.add(original_id)
                    remaining_broken_facts += 1

        if broken_original_ids:
            sample = sorted(broken_original_ids)[:10]
            suffix = " (showing first 10)" if len(broken_original_ids) > 10 else ""
            logger.warning(
                f"Excluding {len(broken_original_ids)} document(s) with "
                f"{remaining_broken_facts} broken annotation(s) after "
                f"{max_retries} retries{suffix}: {sample}"
            )

        return broken_original_ids

    def _apply_chunking(
            self,
            documents: list[tuple[str, str, list[int]]],
            qgen_config: QuestionGeneratorConfig,
    ) -> list[tuple[str, str, list[int]]]:
        """Split documents into chunks to reduce fact-to-prompt distance.

        Uses datasets.Dataset.map for parallel processing.
        """
        from datasets import Dataset as HFDataset
        from annotation.training.question_generator.document_splitting import split_document_into_chunk_samples

        tokenizer = self.question_generator.tokenizer
        max_fte = qgen_config.max_fact_to_end_tokens
        next_buf = qgen_config.next_chunk_buffer_size

        ds = HFDataset.from_dict({
            'doc_id': [d[0] for d in documents],
            'context_with_ids': [d[1] for d in documents],
            'fact_ids': [d[2] for d in documents],
        })

        def count_tokens(text: str) -> int:
            return len(tokenizer.encode(text, add_special_tokens=False))

        def chunk_doc(batch: dict[str, list]) -> dict[str, list]:
            doc_id = batch['doc_id'][0]
            context = batch['context_with_ids'][0]
            fact_ids = batch['fact_ids'][0]

            facts_info = [(fid, "", "") for fid in fact_ids]
            chunk_samples = split_document_into_chunk_samples(
                context_with_ids=context,
                facts_info=facts_info,
                max_fact_to_end_tokens=max_fte,
                next_chunk_buffer_tokens=next_buf,
                count_tokens_fn=count_tokens,
            )

            if not chunk_samples:
                return {
                    'doc_id': [doc_id],
                    'context_with_ids': [context],
                    'fact_ids': [fact_ids],
                }

            return {
                'doc_id': [f"{doc_id}_chunk{i}" for i in range(len(chunk_samples))],
                'context_with_ids': [context[:char_end] for char_end, _, _ in chunk_samples],
                'fact_ids': [fids for _, fids, _ in chunk_samples],
            }

        num_proc = min(16, len(ds), os.cpu_count() or 1) or None
        result = ds.map(
            chunk_doc,
            batched=True,
            batch_size=1,
            remove_columns=ds.column_names,
            num_proc=num_proc,
            desc="Splitting documents into chunks",
        )

        chunked_documents = [
            (row['doc_id'], row['context_with_ids'], row['fact_ids'])
            for row in result
        ]
        logger.info(f"Document chunking: {len(documents)} docs -> {len(chunked_documents)} chunks")
        return chunked_documents
