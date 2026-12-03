"""
Question generator training script using HuggingFace TRL's SFTTrainer.

This module trains a model to generate questions for specific fact spans.
Given a context with fact IDs and a prompt asking for a specific fact's question,
the model learns to output the corresponding question.

Supports:
- Chat template and plain text continuation formats
- Completion mask for loss computation only on assistant tokens
- Prompt loading from version files
- LoRA and full finetuning
- Masked metrics for question and answer tokens
"""
import copy
import gc
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import pyrallis
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed, broadcast_object_list
from datasets import Dataset, Split
from loguru import logger
from peft import TaskType, get_peft_model, LoraConfig
from tqdm import tqdm
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
    PreTrainedModel,
    IntervalStrategy, ProgressCallback, TrainerCallback,
)
from trl import SFTConfig

from annotation.training.common import init_wandb, init_logging, get_torch_dtype, load_prompt_from_file
from annotation.training.dataset_utils import log_dataloader_samples_to_wandb
from annotation.training.sft_trainer import CustomSFTTrainer
from annotation.training.question_generator.config import (
    QuestionGeneratorExperimentConfig,
    ModelConfig,
    DataConfig,
)
from annotation.training.question_generator.dataset_utils import (
    prepare_question_generator_dataset,
    build_prompt_suffix,
    DOC_SEP_TOKEN, )
from annotation.training.question_generator.question_packing import (
    PackedQGDataset,
    PackedQGCollator,
    PACKED_ATTN_IMPLEMENTATION,
)


@dataclass
class PromptConfig:
    """Configuration for prompts used in training."""
    use_chat_template: bool
    system_prompt: Optional[str] = None
    user_prompt_template: Optional[str] = None


@dataclass
class TokenizerInfo:
    """Information about tokenizer with special tokens for model embedding resize."""
    tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast
    num_added_tokens: int
    token_ids: Dict[str, int]


@dataclass
class DataPrepResult:
    """Result of data preparation for training."""
    train_dataset: "PreTokenizedQGDataset"
    val_dataset: Optional["PreTokenizedQGDataset"]
    tokenizer_info: TokenizerInfo


def load_prompt_config(data_config: DataConfig) -> PromptConfig:
    """Load prompts from files if specified.
    
    Prompts can be loaded either:
    1. From a prompt_version directory (e.g., "question_generator/v2")
    2. From explicit file paths (system_prompt_path, user_prompt_template_path)
    
    The user_prompt_template should have format placeholders:
    - {context}: The annotated context with fact IDs
    - {fact_id}: The fact ID to generate a question for
    """
    system_prompt = None
    user_prompt_template = None

    if data_config.system_prompt_path is not None:
        system_prompt = load_prompt_from_file(data_config.system_prompt_path)
    if data_config.user_prompt_template_path is not None:
        user_prompt_template = load_prompt_from_file(data_config.user_prompt_template_path)

    return PromptConfig(
        use_chat_template=data_config.use_chat_template,
        system_prompt=system_prompt,
        user_prompt_template=user_prompt_template,
    )


class PreTokenizedQGDataset(torch.utils.data.Dataset):
    """
    Memory-efficient dataset for question generator training.
    
    Uses HuggingFace datasets.Dataset internally for:
    - Memory-mapped storage (efficient when copied by DataLoader workers)
    - Batched parallel tokenization via Dataset.map()
    
    Pre-tokenizes documents once and shares them across all samples from the same document.
    Uses DOC_SEP token to ensure tokenization consistency when concatenating.
    
    Structure (continuation mode):
        [BOS] + doc_tokens + [DOC_SEP] + prompt_suffix_tokens + question_tokens + [EOS]
        
    Structure (chat template mode):
        Applied chat template with DOC_SEP between document and prompt suffix in user content.
    """

    def __init__(
            self,
            compact_dataset: Dataset,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            prompt_config: PromptConfig,
            original_text_max_len: Optional[int],
            total_sequence_max_len: int,
            enable_logging: bool,
            num_proc: Optional[int] = None,
    ):
        self.prompt_config = prompt_config
        self.total_sequence_max_len = total_sequence_max_len

        self.doc_sep_id = tokenizer.convert_tokens_to_ids(DOC_SEP_TOKEN)
        self.bos_id = tokenizer.bos_token_id
        self.eos_id = tokenizer.eos_token_id

        if prompt_config.use_chat_template:
            self._compute_chat_template_structure(tokenizer, prompt_config)

        self.use_chat_template = prompt_config.use_chat_template

        self._build_datasets(
            compact_dataset, tokenizer, prompt_config,
            original_text_max_len, total_sequence_max_len,
            enable_logging, num_proc
        )

    def _compute_chat_template_structure(
            self,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            prompt_config: PromptConfig,
    ):
        """Pre-compute chat template prefix/suffix structure."""
        messages = []
        if prompt_config.system_prompt:
            messages.append({"role": "system", "content": prompt_config.system_prompt})
        messages.append({"role": "user", "content": DOC_SEP_TOKEN})

        prompt_template_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True
        )["input_ids"]
        sep_idx = len(prompt_template_ids) - 1 - prompt_template_ids[::-1].index(self.doc_sep_id)
        self.chat_prefix_ids = prompt_template_ids[:sep_idx]
        self.chat_suffix_wrapper_ids = prompt_template_ids[sep_idx + 1:]

        full_messages = list(messages)
        full_messages.append({"role": "assistant", "content": DOC_SEP_TOKEN})
        full_template_ids = tokenizer.apply_chat_template(
            full_messages, add_generation_prompt=False, tokenize=True
        )["input_ids"]

        if self.doc_sep_id in full_template_ids[len(prompt_template_ids):]:
            assistant_sep_idx = len(prompt_template_ids) + full_template_ids[len(prompt_template_ids):].index(
                self.doc_sep_id)
            self.assistant_prefix_ids = full_template_ids[len(prompt_template_ids):assistant_sep_idx]
            self.assistant_suffix_ids = full_template_ids[assistant_sep_idx + 1:]
        else:
            self.assistant_prefix_ids = []
            self.assistant_suffix_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else []

        self.template_overhead = (
                len(self.chat_prefix_ids) + len(self.chat_suffix_wrapper_ids) +
                len(self.assistant_prefix_ids) + len(self.assistant_suffix_ids) + 1
        )

    def _build_datasets(
            self,
            compact_dataset: Dataset,
            tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
            prompt_config: PromptConfig,
            original_text_max_len: Optional[int],
            total_sequence_max_len: int,
            enable_logging: bool,
            num_proc: Optional[int],
    ):
        """Build the internal datasets with batched tokenization.
        
        Input compact_dataset has columns:
        - context_with_ids: Document text (one per document, no duplication)
        - fact_ids: List[int] of fact IDs per document
        - questions: List[str] of questions per document (parallel to fact_ids)
        
        When document chunking is used (chunk_token_end column present), multiple
        chunks may share the same original document. In that case, unique documents
        are tokenized once and stored in _unique_docs_dataset, while docs_dataset
        stores only per-chunk metadata (unique_doc_idx, chunk_token_end, doc_len).
        get_prefix_ids performs the indirection and slicing at access time.
        """
        is_chunked = "chunk_token_end" in compact_dataset.column_names

        if is_chunked:
            self._is_chunked = True

            # Deduplicate documents by _original_doc_idx
            orig_doc_indices = compact_dataset["_original_doc_idx"]
            chunk_token_ends = compact_dataset["chunk_token_end"]

            seen: Dict[int, int] = {}
            unique_doc_contexts: List[str] = []
            unique_doc_idx_per_row: List[int] = []

            for i, orig_idx in enumerate(orig_doc_indices):
                if orig_idx not in seen:
                    seen[orig_idx] = len(unique_doc_contexts)
                    unique_doc_contexts.append(compact_dataset[i]["context_with_ids"])
                unique_doc_idx_per_row.append(seen[orig_idx])

            if enable_logging:
                logger.info(
                    f"Tokenizing {len(unique_doc_contexts)} unique documents "
                    f"({len(compact_dataset)} chunks)..."
                )

            unique_doc_ids = tokenizer(
                unique_doc_contexts, add_special_tokens=False
            )["input_ids"]
            unique_doc_lens = [len(ids) for ids in unique_doc_ids]

            self._unique_docs_dataset = Dataset.from_dict({
                "doc_input_ids": unique_doc_ids,
            })

            # Compute effective doc_len per chunk
            effective_doc_lens = []
            for uid, cte in zip(unique_doc_idx_per_row, chunk_token_ends):
                effective_doc_lens.append(
                    cte if cte >= 0 else unique_doc_lens[uid]
                )

            # Add per-chunk metadata columns to the dataset
            docs_dataset = compact_dataset
            docs_dataset = docs_dataset.add_column(
                "unique_doc_idx", unique_doc_idx_per_row
            )
            docs_dataset = docs_dataset.add_column("doc_len", effective_doc_lens)

            if original_text_max_len is not None:
                original_count = len(docs_dataset)
                docs_dataset = docs_dataset.filter(
                    lambda x: x["doc_len"] <= original_text_max_len,
                    num_proc=num_proc,
                )
                if enable_logging and len(docs_dataset) < original_count:
                    logger.info(
                        f"Filtered {original_count - len(docs_dataset)} chunks "
                        f"exceeding {original_text_max_len} tokens"
                    )

            self.docs_dataset = docs_dataset.select_columns(
                ["unique_doc_idx", "chunk_token_end", "doc_len"]
            )

        else:
            self._is_chunked = False
            self._unique_docs_dataset = None

            if enable_logging:
                logger.info(f"Tokenizing {len(compact_dataset)} documents...")

            def tokenize_docs(batch):
                return {"doc_input_ids": tokenizer(batch["context_with_ids"], add_special_tokens=False)["input_ids"]}

            docs_dataset = compact_dataset.map(
                tokenize_docs,
                batched=True,
                num_proc=num_proc,
                desc="Tokenizing documents",
            )

            docs_dataset = docs_dataset.add_column(
                "doc_len", [len(ids) for ids in docs_dataset["doc_input_ids"]]
            )

            if original_text_max_len is not None:
                original_count = len(docs_dataset)
                docs_dataset = docs_dataset.filter(
                    lambda x: x["doc_len"] <= original_text_max_len,
                    num_proc=num_proc,
                )
                if enable_logging and len(docs_dataset) < original_count:
                    logger.info(
                        f"Filtered {original_count - len(docs_dataset)} documents "
                        f"exceeding {original_text_max_len} tokens"
                    )

            self.docs_dataset = docs_dataset.select_columns(
                ["doc_input_ids", "doc_len"]
            )

        if enable_logging:
            total_questions = sum(len(fids) for fids in docs_dataset["fact_ids"])
            logger.info(f"Building sample dataset from {len(docs_dataset)} documents, {total_questions} questions...")

        user_prompt_template = prompt_config.user_prompt_template

        def expand_facts(batch, indices):
            doc_idxs = []
            prompt_suffixes = []
            questions = []
            answers = []

            for idx, fact_ids, qs, ans_list in zip(indices, batch["fact_ids"], batch["questions"], batch["answers"]):
                for fact_id, question, answer in zip(fact_ids, qs, ans_list):
                    doc_idxs.append(idx)
                    prompt_suffixes.append(build_prompt_suffix(fact_id, user_prompt_template))
                    questions.append(question)
                    answers.append(answer)

            return {
                "doc_idx": doc_idxs,
                "prompt_suffix": prompt_suffixes,
                "question": questions,
                "answer": answers,
            }

        # Apply the map with batching and parallelization
        samples_dataset = docs_dataset.map(
            expand_facts,
            batched=True,
            batch_size=100,
            remove_columns=docs_dataset.column_names,
            with_indices=True,
            num_proc=num_proc,  # Adjust based on available CPUs
        )

        if len(samples_dataset) == 0:
            self.samples_dataset = Dataset.from_dict({
                "doc_idx": [], "prompt_suffix_ids": [], "completion_ids": [],
                "suffix_ids": [], "completion_start_offset": [], "suffix_len": [], "total_len": [],
            })
            if enable_logging:
                logger.info("No valid samples after document filtering")
            return

        from annotation.training.dataset_utils import (
            QUESTION_START_TOKEN,
            QUESTION_END_TOKEN,
            ANSWER_START_TOKEN,
            ANSWER_END_TOKEN,
        )
        q_start_id = tokenizer.convert_tokens_to_ids(QUESTION_START_TOKEN)
        q_end_id = tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN)
        a_start_id = tokenizer.convert_tokens_to_ids(ANSWER_START_TOKEN)
        a_end_id = tokenizer.convert_tokens_to_ids(ANSWER_END_TOKEN)

        def tokenize_samples(batch):
            prompt_suffix_ids = tokenizer(batch["prompt_suffix"], add_special_tokens=False)["input_ids"]
            raw_question_ids = tokenizer(batch["question"], add_special_tokens=False)["input_ids"]
            raw_answer_ids = tokenizer(batch["answer"], add_special_tokens=False)["input_ids"]

            # Build completion_ids: <QUESTION>q</QUESTION><ANSWER>a</ANSWER>
            completion_ids_list = []
            for q_ids, a_ids in zip(raw_question_ids, raw_answer_ids):
                comp = [q_start_id] + list(q_ids) + [q_end_id] + [a_start_id] + list(a_ids) + [a_end_id]
                completion_ids_list.append(comp)

            return {
                "prompt_suffix_ids": prompt_suffix_ids,
                "completion_ids": completion_ids_list,
            }

        samples_dataset = samples_dataset.map(
            tokenize_samples,
            batched=True,
            batch_size=min(5000, max(1, len(samples_dataset) // (num_proc or 1))),
            num_proc=num_proc,
            remove_columns=["prompt_suffix", "question", "answer"],
            desc="Tokenizing prompts, questions, and answers",
        )

        doc_lens = list(self.docs_dataset["doc_len"])

        # Pre-compute constant parts for suffix construction
        if self.use_chat_template:
            _chat_suffix_wrapper = list(self.chat_suffix_wrapper_ids)
            _assistant_prefix = list(self.assistant_prefix_ids)
            _assistant_suffix = list(self.assistant_suffix_ids)
            prefix_overhead = len(self.chat_prefix_ids) + 1  # chat_prefix + doc_sep
        else:
            prefix_overhead = 1  # doc_sep
            if self.bos_id is not None:
                prefix_overhead += 1
        use_chat = self.use_chat_template
        eos_id = self.eos_id

        def compute_suffix_ids_and_total_len(batch):
            all_suffix_ids = []
            all_offsets = []
            all_suffix_lens = []
            all_total_lens = []
            for doc_idx, ps_ids, comp_ids in zip(
                    batch["doc_idx"], batch["prompt_suffix_ids"], batch["completion_ids"]
            ):
                if use_chat:
                    prompt_part = list(ps_ids) + _chat_suffix_wrapper
                    completion_part = _assistant_prefix + list(comp_ids) + _assistant_suffix
                else:
                    prompt_part = list(ps_ids)
                    completion_part = list(comp_ids)
                    if eos_id is not None:
                        completion_part.append(eos_id)

                suffix = prompt_part + completion_part
                all_suffix_ids.append(suffix)
                all_offsets.append(len(prompt_part))
                all_suffix_lens.append(len(suffix))
                all_total_lens.append(prefix_overhead + doc_lens[doc_idx] + len(suffix))
            return {
                "suffix_ids": all_suffix_ids,
                "completion_start_offset": all_offsets,
                "suffix_len": all_suffix_lens,
                "total_len": all_total_lens,
            }

        samples_dataset = samples_dataset.map(
            compute_suffix_ids_and_total_len, num_proc=num_proc, batched=True,
            desc="Computing suffix IDs and lengths",
        )

        original_count = len(samples_dataset)
        samples_dataset = samples_dataset.filter(
            lambda x: x["total_len"] <= total_sequence_max_len,
            num_proc=num_proc,
        )

        self.samples_dataset = samples_dataset

        if enable_logging:
            if len(samples_dataset) < original_count:
                logger.info(
                    f"Filtered {original_count - len(samples_dataset)} samples exceeding {total_sequence_max_len} total tokens")
            if self._is_chunked:
                logger.info(
                    f"Pre-tokenized {len(self._unique_docs_dataset)} unique documents "
                    f"({len(self.docs_dataset)} chunks)"
                )
            else:
                logger.info(f"Pre-tokenized {len(self.docs_dataset)} unique documents")
            logger.info(f"Created {len(self.samples_dataset)} training samples")

    def __len__(self) -> int:
        return len(self.samples_dataset)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        """Build a training sample by combining prefix and suffix IDs."""
        sample = self.samples_dataset[idx]
        doc_idx = sample["doc_idx"]

        prefix_ids = self.get_prefix_ids(doc_idx)
        suffix_ids, completion_start_offset = self.get_suffix_ids(idx)

        input_ids = prefix_ids + suffix_ids
        prompt_length = len(prefix_ids) + completion_start_offset
        completion_mask = [False] * prompt_length + [True] * (len(input_ids) - prompt_length)

        return {
            "input_ids": input_ids,
            "completion_mask": completion_mask,
        }

    def get_prefix_ids(self, doc_idx: int) -> List[int]:
        """
        Get the shared prefix token IDs for a document/chunk (for KV cache prefilling).
        
        This is the portion of the sequence that is shared across all facts from
        the same document (or chunk):
        - Chat mode: chat_prefix + doc_ids + [DOC_SEP]
        - Continuation mode: [BOS] + doc_ids + [DOC_SEP]
        
        When document chunking is active, performs a two-level lookup:
        docs_dataset[doc_idx] → (unique_doc_idx, chunk_token_end) →
        _unique_docs_dataset[unique_doc_idx]["doc_input_ids"][:chunk_token_end].
        """
        if self._is_chunked:
            chunk_info = self.docs_dataset[doc_idx]
            unique_idx = chunk_info["unique_doc_idx"]
            token_end = chunk_info["chunk_token_end"]
            doc_ids = self._unique_docs_dataset[unique_idx]["doc_input_ids"]
            if token_end >= 0:
                doc_ids = doc_ids[:token_end]
        else:
            doc_ids = self.docs_dataset[doc_idx]["doc_input_ids"]

        if self.use_chat_template:
            return (
                    list(self.chat_prefix_ids) +
                    list(doc_ids) +
                    [self.doc_sep_id]
            )
        else:
            prefix_ids = []
            if self.bos_id is not None:
                prefix_ids.append(self.bos_id)
            prefix_ids.extend(doc_ids)
            prefix_ids.append(self.doc_sep_id)
            return prefix_ids

    def get_suffix_ids(self, sample_idx: int) -> Tuple[List[int], int]:
        """
        Get the suffix token IDs for a specific sample (for loss computation with cached prefix).
        
        Returns:
            Tuple of (suffix_ids, completion_start_offset)
            - suffix_ids: prompt_suffix + completion tokens
            - completion_start_offset: position in suffix where completion (loss) tokens begin
        """
        sample = self.samples_dataset[sample_idx]
        return list(sample["suffix_ids"]), int(sample["completion_start_offset"])


def create_lora_config(model_config: ModelConfig, added_token_ids: Optional[list[int]]) -> LoraConfig:
    """Create LoRA configuration."""
    kwargs = {}
    if added_token_ids:
        kwargs = dict(trainable_token_indices={'embed_tokens': added_token_ids})
    return LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=model_config.lora.r,
        lora_alpha=model_config.lora.alpha,
        lora_dropout=model_config.lora.dropout,
        target_modules=model_config.lora.target_modules,
        bias="none",
        **kwargs
    )


def load_tokenizer(
        model_config: ModelConfig,
        enable_logging: bool = True,
) -> TokenizerInfo:
    """Load tokenizer and add special tokens (without model).
    
    Returns TokenizerInfo with the tokenizer, number of added tokens, and token IDs
    for later use in resizing model embeddings.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        model_config.model_name_or_path,
        trust_remote_code=model_config.trust_remote_code,
    )

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
        if enable_logging:
            logger.info("Added <|pad|> as pad token")

    from annotation.training.question_generator.dataset_utils import (
        FACT_ID_TOKEN as QG_FACT_ID,
        FACT_START_TOKEN as QG_FACT_START,
        FACT_END_TOKEN as QG_FACT_END,
        DOC_SEP_TOKEN as QG_DOC_SEP,
    )
    from annotation.training.dataset_utils import (
        QUESTION_START_TOKEN,
        QUESTION_END_TOKEN,
        ANSWER_START_TOKEN,
        ANSWER_END_TOKEN,
    )
    special_tokens = [
        QG_FACT_START, QG_FACT_END, QG_FACT_ID, QG_DOC_SEP,
        QUESTION_START_TOKEN, QUESTION_END_TOKEN,
        ANSWER_START_TOKEN, ANSWER_END_TOKEN,
    ]
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": special_tokens})
    if enable_logging and num_added > 0:
        logger.info(f"Added {num_added} special tokens to tokenizer")

    token_ids = {
        "fact_start": tokenizer.convert_tokens_to_ids(QG_FACT_START),
        "fact_end": tokenizer.convert_tokens_to_ids(QG_FACT_END),
        "fact_id_token": tokenizer.convert_tokens_to_ids(QG_FACT_ID),
        "doc_sep": tokenizer.convert_tokens_to_ids(QG_DOC_SEP),
        "question_start": tokenizer.convert_tokens_to_ids(QUESTION_START_TOKEN),
        "question_end": tokenizer.convert_tokens_to_ids(QUESTION_END_TOKEN),
        "answer_start": tokenizer.convert_tokens_to_ids(ANSWER_START_TOKEN),
        "answer_end": tokenizer.convert_tokens_to_ids(ANSWER_END_TOKEN),
    }

    return TokenizerInfo(
        tokenizer=tokenizer,
        num_added_tokens=num_added,
        token_ids=token_ids,
    )


def load_model(
        model_config: ModelConfig,
        tokenizer_info: TokenizerInfo,
        accelerator: Accelerator,
) -> PreTrainedModel:
    """Load model with the specified configuration.
    
    Uses tokenizer_info to properly resize model embeddings for added special tokens.
    """
    model_kwargs = {
        "trust_remote_code": model_config.trust_remote_code,
        "dtype": get_torch_dtype(model_config.torch_dtype),
    }

    if model_config.attn_implementation:
        model_kwargs["attn_implementation"] = model_config.attn_implementation

    with accelerator.main_process_first():
        model = AutoModelForCausalLM.from_pretrained(
            model_config.model_name_or_path,
            **model_kwargs,
        )

    if tokenizer_info.num_added_tokens > 0:
        new_size = max(len(tokenizer_info.tokenizer), model.model.embed_tokens.num_embeddings)
        model.resize_token_embeddings(new_size)
        if accelerator.is_main_process:
            logger.info(f"Resized embeddings to {new_size} for {tokenizer_info.num_added_tokens} added tokens")

    if model_config.lora is not None:
        if accelerator.is_main_process:
            logger.info("Applying LoRA configuration")
        lora_config = create_lora_config(model_config, list(tokenizer_info.token_ids.values()))
        model = get_peft_model(model, lora_config)
        if accelerator.is_main_process:
            model.print_trainable_parameters()

    return model


def prepare_dataset_for_sft(
        compact_dataset: Dataset,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        prompt_config: PromptConfig,
        data_config: DataConfig,
        enable_logging: bool,
        num_proc: Optional[int] = None,
) -> PreTokenizedQGDataset:
    """Prepare dataset by formatting samples for SFT training.
    
    Args:
        compact_dataset: Dataset with columns:
            - context_with_ids: Document text (one per document, no duplication)
            - fact_ids: List[int] of fact IDs per document
            - questions: List[str] of questions per document (parallel to fact_ids)
    
    Uses PreTokenizedQGDataset for memory-efficient tokenization:
    - Documents are tokenized once and shared across all samples from the same document
    - DOC_SEP token ensures tokenization consistency when concatenating chunks
    - Filtering by length happens during dataset creation
    - Internal datasets.Dataset storage enables memory-mapped access for DataLoader workers
    - Batched parallel tokenization via Dataset.map()
    
    Supports both chat template and continuation formats with completion_mask.
    Filters samples based on:
    - original_text_max_len: max tokens in original text (context_with_ids)
    - total_sequence_max_len: max total sequence length (input_ids)
    """
    return PreTokenizedQGDataset(
        compact_dataset=compact_dataset,
        tokenizer=tokenizer,
        prompt_config=prompt_config,
        original_text_max_len=data_config.original_text_max_len,
        total_sequence_max_len=data_config.total_sequence_max_len,
        enable_logging=enable_logging,
        num_proc=num_proc,
    )


def load_tokenizer_and_data(
        config: QuestionGeneratorExperimentConfig,
        enable_logging: bool = True,
) -> DataPrepResult:
    """
    Load tokenizer and prepare datasets for training.
    
    This function handles:
    - Loading and configuring the tokenizer with special tokens
    - Loading and filtering training/validation datasets
    - Formatting datasets with completion_mask
    
    Args:
        config: The experiment configuration
        enable_logging: Whether to log progress
        
    Returns:
        DataPrepResult with train_dataset, val_dataset, and tokenizer_info
    """
    if enable_logging:
        logger.info(f"Loading tokenizer from {config.model.model_name_or_path}")
    tokenizer_info = load_tokenizer(config.model, enable_logging=enable_logging)
    tokenizer = tokenizer_info.tokenizer

    prompt_config = load_prompt_config(config.data)
    if enable_logging:
        logger.info(f"Prompt config: use_chat_template={prompt_config.use_chat_template}, "
                    f"has_system_prompt={prompt_config.system_prompt is not None}, "
                    f"has_user_template={prompt_config.user_prompt_template is not None}")

    if enable_logging:
        logger.info(f"Loading training dataset from {config.data.train_dataset_path}")
    train_dataset = prepare_question_generator_dataset(
        dataset_path=config.data.train_dataset_path,
        filter_non_faithful=config.data.filter_non_faithful,
        max_edit_distance=config.data.max_edit_distance,
        question_filtering=config.data.question_filtering,
        train_on_facts_without_answers=config.data.train_on_facts_without_answers,
        enable_logging=enable_logging,
    )

    if config.data.num_train_samples is not None:
        train_dataset = train_dataset.shuffle(seed=config.data.subsample_seed).select(
            range(min(config.data.num_train_samples, len(train_dataset)))
        )
        if enable_logging:
            logger.info(f"Subsampled to {len(train_dataset)} training samples")
    elif config.data.train_sample_fraction is not None:
        n_samples = int(len(train_dataset) * config.data.train_sample_fraction)
        train_dataset = train_dataset.shuffle(seed=config.data.subsample_seed).select(range(n_samples))
        if enable_logging:
            logger.info(
                f"Subsampled to {len(train_dataset)} training samples ({config.data.train_sample_fraction:.1%})")

    if config.data.max_fact_to_end_tokens is not None:
        from annotation.training.question_generator.document_splitting import apply_document_chunking
        train_dataset = apply_document_chunking(
            train_dataset, tokenizer,
            max_fact_to_end_tokens=config.data.max_fact_to_end_tokens,
            next_chunk_buffer_tokens=config.data.next_chunk_buffer_size,
            enable_logging=enable_logging,
            num_proc=config.training.dataset_num_proc,
        )

    train_dataset = train_dataset.shuffle(seed=config.training.seed)
    train_dataset = prepare_dataset_for_sft(
        train_dataset, tokenizer, prompt_config, config.data, enable_logging=enable_logging,
        num_proc=config.training.dataset_num_proc,
    )
    if enable_logging:
        logger.info(f"Training dataset size: {len(train_dataset)}")

    val_dataset = None
    if config.data.val_dataset_path is not None:
        if enable_logging:
            logger.info(f"Loading validation dataset from {config.data.val_dataset_path}")
        val_filter = config.data.val_filter_non_faithful
        if val_filter is None:
            val_filter = config.data.filter_non_faithful
        val_max_ed = config.data.val_max_edit_distance
        if val_max_ed is None:
            val_max_ed = config.data.max_edit_distance
        val_question_filtering = config.data.val_question_filtering
        if val_question_filtering is None:
            val_question_filtering = config.data.question_filtering

        val_dataset = prepare_question_generator_dataset(
            dataset_path=config.data.val_dataset_path,
            filter_non_faithful=val_filter,
            max_edit_distance=val_max_ed,
            question_filtering=val_question_filtering,
            train_on_facts_without_answers=config.data.train_on_facts_without_answers,
            enable_logging=enable_logging,
        )
        if config.data.max_fact_to_end_tokens is not None:
            from annotation.training.question_generator.document_splitting import apply_document_chunking
            val_dataset = apply_document_chunking(
                val_dataset, tokenizer,
                max_fact_to_end_tokens=config.data.max_fact_to_end_tokens,
                next_chunk_buffer_tokens=config.data.next_chunk_buffer_size,
                enable_logging=enable_logging,
                num_proc=config.training.dataset_num_proc,
            )
        val_dataset = prepare_dataset_for_sft(
            val_dataset, tokenizer, prompt_config, config.data, enable_logging=enable_logging,
            num_proc=config.training.dataset_num_proc,
        )
        if enable_logging:
            logger.info(f"Validation dataset size: {len(val_dataset)}")

    return DataPrepResult(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        tokenizer_info=tokenizer_info,
    )


def change_epoch_intervals_to_steps(config: QuestionGeneratorExperimentConfig,
                                    dataset_length: int,
                                    num_gpus: int) -> QuestionGeneratorExperimentConfig:
    new_config = copy.deepcopy(config)

    def num_epochs_to_num_steps(num_epochs: int) -> int:
        effective_batch_size = config.training.per_device_train_batch_size * config.training.gradient_accumulation_steps * num_gpus
        return num_epochs * (dataset_length // effective_batch_size)

    if config.training.max_steps <= 0:
        new_config.training.max_steps = num_epochs_to_num_steps(config.training.num_train_epochs)
    if config.training.eval_strategy == IntervalStrategy.EPOCH:
        new_config.training.eval_strategy = IntervalStrategy.STEPS
        new_config.training.eval_steps = num_epochs_to_num_steps(config.training.eval_steps)
    if config.training.save_strategy == IntervalStrategy.EPOCH:
        new_config.training.save_strategy = IntervalStrategy.STEPS
        new_config.training.save_steps = num_epochs_to_num_steps(config.training.save_steps)
    if config.training.logging_strategy == IntervalStrategy.EPOCH:
        new_config.training.logging_strategy = IntervalStrategy.STEPS
        new_config.training.logging_steps = num_epochs_to_num_steps(config.training.logging_steps)
    return new_config


class ClearCacheCallback(TrainerCallback):
    """Free GPU memory before eval and when resuming training to avoid OOM from torch.compile cache buildup."""

    def __init__(self):
        self._just_evaluated = False

    def on_evaluate(self, args, state, control, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        self._just_evaluated = True

    def on_step_begin(self, args, state, control, **kwargs):
        if self._just_evaluated:
            gc.collect()
            torch.cuda.empty_cache()
            self._just_evaluated = False


class IterableEvalProgressbarCallback(ProgressCallback):
    def __init__(self, num_eval_samples: int, eval_batch_size: int, **kwargs):
        super().__init__(**kwargs)
        self.num_eval_samples = num_eval_samples
        self.eval_batch_size = eval_batch_size
        self.num_eval_steps = num_eval_samples // eval_batch_size

    def on_prediction_step(self, args, state, control, eval_dataloader=None, **kwargs):
        if state.is_world_process_zero:
            if self.prediction_bar is None:
                self.prediction_bar = tqdm(
                    total=self.num_eval_steps, leave=self.training_bar is None, dynamic_ncols=True
                )
            self.prediction_bar.update(1)


def main(
        config: QuestionGeneratorExperimentConfig,
        data_only: bool = False,
) -> Optional[DataPrepResult]:
    """Main training function.
    
    Args:
        config: The experiment configuration
        data_only: If True, only load tokenizer and prepare datasets (no model, no wandb, no training).
                   Useful for inspecting data in Jupyter notebooks. Returns DataPrepResult.
    
    Returns:
        None in normal mode, or DataPrepResult in data_only mode.
    """
    set_seed(config.training.seed)

    if data_only:
        logger.info("Running in data_only mode - no model will be loaded")
        return load_tokenizer_and_data(config, enable_logging=True)

    accelerator = Accelerator()
    num_gpus = accelerator.num_processes

    output_path_container = [None]
    if accelerator.is_main_process:
        init_wandb(config)
        config.training.output_dir.mkdir(exist_ok=False, parents=True)
        output_path_container[0] = config.training.output_dir
        init_logging(output_parent_dir=config.training.output_dir, logger_subdir=config.logging.logger_subdir)
        logger.info(f"Starting training with config: {config}")
        logger.info(f"Number of processes: {accelerator.num_processes}")
        logger.info(f"Process index: {accelerator.process_index}")
    else:
        wandb.init(mode='disabled')

    broadcast_object_list(output_path_container, from_process=0)
    config.training.output_dir = output_path_container[0]

    if accelerator.is_main_process:
        config_dump_path = config.training.output_dir / "training_config.yaml"
        with open(config_dump_path, "w") as f:
            pyrallis.dump(config, f)
        logger.info(f"Saved config to {config_dump_path}")

    with accelerator.main_process_first():
        data_prep = load_tokenizer_and_data(config, enable_logging=accelerator.is_main_process)
    tokenizer = data_prep.tokenizer_info.tokenizer

    # Build packed training dataset
    packed_train = PackedQGDataset(
        qg_dataset=data_prep.train_dataset,
        max_seq_length=config.data.total_sequence_max_len,
        shuffle_seed=config.training.seed,
    )
    train_dataset, train_dataset_length = packed_train.as_hf_iterable_dataset(
        seed=config.training.seed, shuffle=True, world_size=num_gpus)
    if accelerator.is_main_process:
        logger.info(f"Packed training dataset: {train_dataset_length} effective packed samples "
                    f"(from {len(data_prep.train_dataset)} individual samples)")

    # Build packed eval dataset
    val_dataset_for_trainer = None
    eval_strategy_for_trainer = "no"
    eval_on_start_for_trainer = False
    val_dataset_length = None
    if data_prep.val_dataset is not None:
        packed_val = PackedQGDataset(
            qg_dataset=data_prep.val_dataset,
            max_seq_length=config.data.total_sequence_max_len,
            shuffle_seed=config.training.seed,
        )
        val_dataset_for_trainer, val_dataset_length = packed_val.as_hf_iterable_dataset(
            shuffle=False, split=Split.VALIDATION, world_size=num_gpus)
        eval_strategy_for_trainer = config.training.eval_strategy
        eval_on_start_for_trainer = config.training.eval_on_start
        if accelerator.is_main_process:
            logger.info(f"Packed eval dataset: {val_dataset_length} effective packed samples "
                        f"(from {len(data_prep.val_dataset)} individual samples)")

    accelerator.wait_for_everyone()
    config = change_epoch_intervals_to_steps(config, train_dataset_length, num_gpus)

    # Override attention implementation for question packing
    model_config = copy.deepcopy(config.model)
    model_config.attn_implementation = PACKED_ATTN_IMPLEMENTATION
    if accelerator.is_main_process:
        logger.info(f"Using packed FlexAttention backend: {PACKED_ATTN_IMPLEMENTATION}")

    logger.info(f"Loading model from {model_config.model_name_or_path}")
    model = load_model(model_config, data_prep.tokenizer_info, accelerator)

    # Disable attention dropout for FlexAttention compatibility
    if hasattr(model.config, "attention_dropout"):
        model.config.attention_dropout = 0.0

    train_dataset.shuffle(seed=config.training.seed, buffer_size=1024)

    sft_config = SFTConfig(
        output_dir=str(config.training.output_dir),
        num_train_epochs=config.training.num_train_epochs,
        max_steps=config.training.max_steps,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        dataloader_num_workers=config.training.dataloader_num_workers,
        shuffle_dataset=False,  # We take care of shuffling
        dataset_num_proc=config.training.dataset_num_proc,
        optim=config.optimizer.optim,
        learning_rate=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        adam_beta1=config.optimizer.adam_beta1,
        adam_beta2=config.optimizer.adam_beta2,
        adam_epsilon=config.optimizer.adam_epsilon,
        max_grad_norm=config.optimizer.max_grad_norm,
        warmup_ratio=config.optimizer.warmup_ratio,
        warmup_steps=config.optimizer.warmup_steps if config.optimizer.warmup_steps else 0,
        lr_scheduler_type=config.optimizer.lr_scheduler_type,
        lr_scheduler_kwargs=config.optimizer.lr_scheduler_kwargs,
        pad_to_multiple_of=config.training.pad_to_multiple_of,

        logging_first_step=config.training.logging_first_step,
        logging_strategy=config.training.logging_strategy,
        logging_steps=config.training.logging_steps,

        eval_on_start=eval_on_start_for_trainer,
        eval_strategy=eval_strategy_for_trainer,
        eval_steps=config.training.eval_steps,

        save_strategy=config.training.save_strategy,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,

        max_length=config.data.total_sequence_max_len,
        packing=False,

        seed=config.training.seed,
        report_to="wandb",
        run_name=config.logging.wandb_run_name,
        remove_unused_columns=False,
        gradient_checkpointing=config.model.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        accelerator_config={'dispatch_batches': False}
    )

    data_collator = PackedQGCollator(pad_token_id=tokenizer.pad_token_id,
                                     pad_to_multiple_of=config.training.pad_to_multiple_of)

    callbacks = []
    if val_dataset_for_trainer is not None:
        callbacks.append(ClearCacheCallback())
        callbacks.append(IterableEvalProgressbarCallback(
            num_eval_samples=val_dataset_length,
            eval_batch_size=config.training.per_device_eval_batch_size * num_gpus)
        )

    trainer = CustomSFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_dataset,
        eval_dataset=val_dataset_for_trainer,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
        token_ids=data_prep.tokenizer_info.token_ids,
        accelerator=accelerator,
        loss_masks_to_use=['question', 'answer'],
    )

    if accelerator.is_main_process:
        logger.info("Logging first dataloader samples to wandb...")
        # Use a plain DataLoader (not Accelerate-wrapped) to avoid dispatch_batches errors
        # with variable-length packed sequences in multi-GPU setups.
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=config.training.per_device_train_batch_size,
            collate_fn=data_collator,
        )
        log_dataloader_samples_to_wandb(
            train_dataloader,
            tokenizer,
            num_samples=3,
            task_type="generative",
            extra_fields=["position_ids", "prefix_lengths", "y_block_sizes", "packed_attention_mask", "labels"],
        )

    logger.info("Starting training...")
    trainer.train()
    logger.info("Training complete!")
    if val_dataset_for_trainer is not None:
        # Skip final evaluation if trainer already evaluated at the last step
        final_step = trainer.state.global_step
        eval_steps = config.training.eval_steps
        already_evaluated = eval_steps > 0 and final_step % eval_steps == 0
        if not already_evaluated:
            logger.info("Evaluating final model...")
            trainer.evaluate()
            logger.info("Evaluation complete!")
        else:
            logger.info(f"Skipping final evaluation (already evaluated at step {final_step})")

    logger.info(f"Saving final model to {config.training.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(config.training.output_dir)

    if accelerator.is_main_process:
        wandb.finish()

    logger.info("Training complete!")
    return None


@pyrallis.wrap()
def wrapped_main(config: QuestionGeneratorExperimentConfig):
    main(config, data_only=False)


if __name__ == "__main__":
    wrapped_main()
