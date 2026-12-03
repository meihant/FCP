"""
MLM (Masked Language Model) annotator for token classification-based fact annotation.

This annotator uses a trained BERT-style token classification model to predict
BIO labels and convert them into <FACT>...</FACT> tags.
"""

from copy import deepcopy
from dataclasses import dataclass
from multiprocessing import cpu_count
from typing import Any, Optional, List

import numpy as np
import torch
from loguru import logger
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
)

from annotation.annotate.llm_interface import BaseAnnotator, LLMResponse, Prompt
from annotation.training.dataset_utils import (
    TokenBIOLabels,
    FACT_START_TOKEN,
    FACT_END_TOKEN,
    add_fact_tokens_to_tokenizer,
    decode_preserving_annotation_tokens,
    bio_labels_to_annotated_token_ids,
)
from annotation.training.mlm.train import ID2LABEL


@dataclass
class MLMAnnotatorConfig:
    """Configuration for MLM annotator."""
    model_name_or_path: str
    max_seq_length: int = 512
    batch_size: int = 32
    device: str = "cuda"
    use_peft: bool = False
    base_model_name_or_path: Optional[str] = None  # Required if use_peft is True
    trust_remote_code: bool = False


class MLMAnnotator(BaseAnnotator):
    """
    Token classification annotator that uses a trained BERT-style model
    to predict fact spans and convert them to <FACT>...</FACT> tags.
    """

    class _TextDataset(Dataset):
        """Simple dataset wrapper around a list of texts with their original indices."""

        def __init__(self, texts: List[str], indices: List[int]):
            self.texts = texts
            self.indices = indices

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> tuple[str, int]:
            return self.texts[idx], self.indices[idx]

    def __init__(
            self,
            model_name_or_path: str,
            max_seq_length: int = 512,
            batch_size: int = 32,
            device: str = "cuda",
            use_peft: bool = False,
            base_model_name_or_path: Optional[str] = None,
            trust_remote_code: bool = False,
    ):
        """
        Initialize MLM annotator.
        
        Args:
            model_name_or_path: Path to the trained token classification model
            max_seq_length: Maximum sequence length for tokenization
            batch_size: Batch size for inference
            device: Device to run inference on
            use_peft: Whether the model is a PEFT/LoRA model
            base_model_name_or_path: Base model path (required if use_peft is True)
            trust_remote_code: Whether to trust remote code for the model
        """
        super().__init__(model_name=model_name_or_path, system_prompt=None, prompt_template=None)
        
        self.model_name_or_path = model_name_or_path
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.device = device
        self.use_peft = use_peft
        self.base_model_name_or_path = base_model_name_or_path
        self.trust_remote_code = trust_remote_code

        self.tokenizer = self._load_tokenizer()
        self.model = self._load_model()
        self.model.eval()

        self.tokenizer_with_facts = deepcopy(self.tokenizer)
        add_fact_tokens_to_tokenizer(self.tokenizer_with_facts)
        self.fact_start_id = self.tokenizer_with_facts.convert_tokens_to_ids(FACT_START_TOKEN)
        self.fact_end_id = self.tokenizer_with_facts.convert_tokens_to_ids(FACT_END_TOKEN)

    def _load_tokenizer(self) -> PreTrainedTokenizer | PreTrainedTokenizerFast:
        """Load the tokenizer from the model path."""
        return AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            trust_remote_code=self.trust_remote_code,
        )

    def _load_model(self) -> torch.nn.Module:
        """Load the token classification model."""
        if self.use_peft:
            if self.base_model_name_or_path is None:
                raise ValueError("base_model_name_or_path is required when use_peft is True")
            
            base_model = AutoModelForTokenClassification.from_pretrained(
                self.base_model_name_or_path,
                num_labels=len(TokenBIOLabels),
                trust_remote_code=self.trust_remote_code,
                dtype=torch.bfloat16,
            )
            model = PeftModel.from_pretrained(base_model, self.model_name_or_path)
            model = model.merge_and_unload()
        else:
            model = AutoModelForTokenClassification.from_pretrained(
                self.model_name_or_path,
                num_labels=len(TokenBIOLabels),
                trust_remote_code=self.trust_remote_code,
                dtype=torch.bfloat16,
            )
        
        model.to(self.device)
        return model

    def get_annotator_details(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name_or_path,
            "model_type": "mlm_token_classification",
            "max_seq_length": self.max_seq_length,
            "use_peft": self.use_peft,
            "base_model_name_or_path": self.base_model_name_or_path,
        }

    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        return len(self.tokenizer.encode(text, add_special_tokens=True))

    def _create_inference_dataloader(self, texts: List[str], pin_memory: bool) -> tuple[DataLoader, int]:
        """Create dataloader with length-sorted batching for efficient padding."""
        # Sort texts by length (descending) to group similar lengths together
        indexed_texts = list(enumerate(texts))
        indexed_texts.sort(key=lambda x: len(x[1]), reverse=True)
        sorted_indices = [idx for idx, _ in indexed_texts]
        sorted_texts = [text for _, text in indexed_texts]

        dataset = self._TextDataset(sorted_texts, sorted_indices)
        available_cpus = cpu_count() or 1
        num_workers = max(1, min(available_cpus - 1, 8))

        def collate_fn(batch: List[tuple[str, int]]) -> tuple[dict[str, torch.Tensor], List[int]]:
            batch_texts = [text for text, _ in batch]
            batch_indices = [idx for _, idx in batch]
            encodings = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_seq_length,
                return_tensors="pt",
            )
            return encodings, batch_indices

        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
        )
        return dataloader, len(texts)

    def _predict_bio_labels_batch(
            self,
            texts: List[str],
    ) -> List[tuple[List[int], List[int]]]:
        """
        Predict BIO labels for a list of texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of (input_ids, labels) tuples for each text.
            Labels are aligned with input_ids (including special tokens, which get -100).
        """
        use_pin_memory = self.device.lower().startswith(("cuda", "mps"))
        dataloader, total_count = self._create_inference_dataloader(texts, pin_memory=use_pin_memory)

        # Phase 1: Run all forward passes, collect raw outputs on CPU as numpy
        raw_batches = []
        for encodings, batch_indices in tqdm(dataloader, desc="Predicting BIO labels"):
            encodings = {
                k: v.to(self.device, non_blocking=use_pin_memory) for k, v in encodings.items()
            }

            with torch.no_grad():
                outputs = self.model(**encodings)
                predictions = torch.argmax(outputs.logits, dim=-1)

            # Move to CPU immediately as numpy arrays
            raw_batches.append((
                encodings["input_ids"].cpu().numpy(),
                predictions.cpu().numpy(),
                encodings["attention_mask"].cpu().numpy(),
                batch_indices,
            ))

        # Phase 2: Vectorized post-processing with numpy
        special_ids_set = self.tokenizer.all_special_ids
        results_by_idx = [None] * total_count

        for input_ids_batch, preds_batch, masks_batch, batch_indices in raw_batches:
            batch_size = input_ids_batch.shape[0]
            for i in range(batch_size):
                input_ids = input_ids_batch[i]
                preds = preds_batch[i]
                mask = masks_batch[i]
                original_idx = batch_indices[i]

                # Vectorized: filter by mask
                valid_mask = mask == 1
                valid_input_ids = input_ids[valid_mask]
                valid_preds = preds[valid_mask]

                # Vectorized: mark special tokens with -100
                is_special = np.isin(valid_input_ids, list(special_ids_set))
                valid_labels = np.where(is_special, -100, valid_preds)

                results_by_idx[original_idx] = (valid_input_ids.tolist(), valid_labels.tolist())

        return results_by_idx

    def _bio_labels_to_annotated_tokens(
            self,
            input_ids: List[int],
            labels: List[int],
    ) -> List[int]:
        """
        Convert BIO labels back to token sequence with <FACT>...</FACT> tags inserted.
        
        This is the inverse of process_batch_for_token_classification from training/datasets.py.
        
        Args:
            input_ids: List of token IDs from the tokenizer
            labels: List of BIO labels (0=O, 1=B, 2=I, -100=special token)
            
        Returns:
            New token sequence with FACT_START and FACT_END tokens inserted
        """
        return bio_labels_to_annotated_token_ids(
            input_ids=input_ids,
            labels=labels,
            fact_start_id=self.fact_start_id,
            fact_end_id=self.fact_end_id,
        )

    def _decode_annotated_tokens(self, token_ids: List[int]) -> str:
        """
        Decode token IDs back to text, preserving FACT tags.
        
        Args:
            token_ids: Token IDs including FACT_START and FACT_END tokens
            
        Returns:
            Decoded text with <FACT>...</FACT> tags
        """
        # Decode while removing non-annotation special tokens (e.g., CLS, SEP)
        return decode_preserving_annotation_tokens(self.tokenizer_with_facts, token_ids)

    def annotate_batch(self, prompts: list[Prompt]) -> dict[str, LLMResponse]:
        """
        Annotate a batch of prompts using token classification.
        
        Args:
            prompts: List of prompts to annotate
            
        Returns:
            Dictionary mapping prompt IDs to LLMResponse objects
        """
        texts = [p.prompt for p in prompts]
        prompt_ids = [p.id for p in prompts]
        
        logger.info(f"Processing {len(texts)} texts for token classification")
        
        # Get BIO predictions (input_ids and labels for each text)
        all_predictions = self._predict_bio_labels_batch(texts)

        # Convert predictions to annotated text
        results = {}
        for prompt_id, original_text, (input_ids, labels) in zip(prompt_ids, texts, all_predictions):
            # Insert FACT tokens based on BIO labels
            annotated_token_ids = self._bio_labels_to_annotated_tokens(input_ids, labels)
            
            # Decode back to text
            annotated_text = self._decode_annotated_tokens(annotated_token_ids)
            
            # Count facts for logging
            num_facts = sum(1 for l in labels if l == TokenBIOLabels.B)
            
            results[prompt_id] = LLMResponse(
                text=annotated_text,
                thinking=None,
                raw_response={
                    "original_text": original_text,
                    "annotated_text": annotated_text,
                    "num_facts": num_facts,
                    "labels": [ID2LABEL.get(l, "SPECIAL") for l in labels],
                },
            )
        
        return results

    def _convert_raw_responses_to_llm_responses(
            self, raw_responses: dict[str, dict[str, Any]],
            original_texts: Optional[dict[str, str]] = None,
    ) -> dict[str, LLMResponse]:
        """Convert raw response dicts to LLMResponse objects for MLM."""
        responses = {}
        for k, v in raw_responses.items():
            responses[k] = LLMResponse(
                text=v.get("annotated_text", ""),
                thinking=None,
                raw_response=v,
            )
        return responses
