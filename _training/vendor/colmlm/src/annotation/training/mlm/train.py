"""
Token classification training script for fact annotation using BERT-style models.

Supports:
- BIO tagging for fact span detection (B=beginning, I=inside, O=outside)
- LoRA and full finetuning
- Multi-GPU training via accelerate
- Token classification metrics (seqeval) and span-level IoU metrics
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import evaluate
import numpy as np
import pyrallis
import torch
import wandb
from accelerate import Accelerator
from accelerate.utils import set_seed, broadcast_object_list
from datasets import Dataset
from loguru import logger
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
    Trainer,
    TrainingArguments,
    DataCollatorForTokenClassification,
    EvalPrediction,
)

from annotation.annotation_metrics import (
    create_annotation_report, word_level_edit_distance, MetricsConfig, default_token_matching_metrics,
    default_span_matching_metrics,
)
from annotation.common import remove_questions_from_fact_tags, extract_annotations
from annotation.training.common import init_wandb, init_logging
from annotation.training.dataset_utils import (
    load_generative_dataset,
    remove_non_faithful_samples,
    process_dataset_for_token_classification,
    TokenBIOLabels,
    log_dataloader_samples_to_wandb,
    bio_labels_to_annotated_token_ids,
    decode_preserving_annotation_tokens,
    add_fact_tokens_to_tokenizer,
    FACT_START_TOKEN,
    FACT_END_TOKEN,
)
from annotation.training.mlm.config import MLMExperimentConfig, ModelConfig

LABEL_LIST = [label.name for label in TokenBIOLabels]
LABEL2ID = {label.name: label.value for label in TokenBIOLabels}
ID2LABEL = {label.value: label.name for label in TokenBIOLabels}


@dataclass
class PrepareDatasetConfig:
    annotated_text_column: str
    original_text_column: str
    max_length: int
    num_workers: int


def prepare_dataset(
        dataset_path: Path,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        config: PrepareDatasetConfig,
        filter_non_faithful: bool = True,
        max_edit_distance: Optional[float] = None,
        enable_logging: bool = False,
        remove_initial_columns: bool = True
) -> Dataset:
    """Load and prepare dataset for token classification.
    
    Args:
        dataset_path: Path to the dataset JSON file
        tokenizer: Tokenizer to use for processing
        config: Experiment configuration
        filter_non_faithful: Whether to filter out non-faithful samples (edit distance > 0)
        max_edit_distance: Maximum edit distance threshold for filtering samples.
            If None, no edit distance filtering is applied.
        enable_logging: Whether to log progress messages
        remove_initial_columns: Whether to remove non-essential columns after processing
    """
    df = load_generative_dataset(dataset_path)
    initial_count = len(df)
    if enable_logging:
        logger.info(f"Loaded {initial_count} samples from {dataset_path}")

    use_clean_text_only = False

    if filter_non_faithful:
        df = remove_non_faithful_samples(df)
        if enable_logging:
            logger.info(f"After filtering non-faithful samples: {len(df)} samples")

    if max_edit_distance is not None:
        df['_annotations_and_text'] = df['annotated_text'].apply(extract_annotations)
        df['_stripped_text'] = df['_annotations_and_text'].apply(lambda x: x[1])
        df['_annotations'] = df['_annotations_and_text'].apply(lambda x: x[0])

        df['_edit_distance'] = df.apply(
            lambda row: word_level_edit_distance(
                labels=([], row['text']),
                preds=([], row['_stripped_text']),
                normalize=max_edit_distance < 1,
            ),
            axis=1
        )

        df = df.loc[df['_edit_distance'] <= max_edit_distance].copy()
        if enable_logging:
            logger.info(f"After filtering by max edit distance ({max_edit_distance}): {len(df)} samples")

        df = df.drop(columns=['_annotations_and_text', '_stripped_text', '_annotations', '_edit_distance'])

        use_clean_text_only = True

    df['annotated_text'] = df['annotated_text'].apply(remove_questions_from_fact_tags)

    dataset = Dataset.from_pandas(df, preserve_index=False)

    processed_dataset = process_dataset_for_token_classification(
        dataset=dataset,
        tokenizer=tokenizer,
        original_text_column=config.original_text_column,
        annotated_text_column=config.annotated_text_column,
        num_proc=config.num_workers,
        max_seq_length=config.max_length,
        use_clean_text_only=use_clean_text_only,
    )

    if remove_initial_columns:
        processed_dataset = processed_dataset.select_columns(["input_ids", "labels", "attention_mask"])

    return processed_dataset


class MetricsComputer:
    """
    Computes seqeval and span metrics for token classification.
    
    Uses create_annotation_report for span metrics, ensuring consistency
    between training evaluation and post-hoc annotation evaluation.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast):
        """
        Initialize metrics computer.
        
        Args:
            tokenizer: Tokenizer with FACT tokens added (needed for decoding)
        """
        self.seqeval = evaluate.load("seqeval")
        self.tokenizer = tokenizer

        # Create tokenizer with FACT tokens for decoding annotated text
        from copy import deepcopy
        self.tokenizer_with_facts = deepcopy(tokenizer)
        add_fact_tokens_to_tokenizer(self.tokenizer_with_facts)
        self.fact_start_id = self.tokenizer_with_facts.convert_tokens_to_ids(FACT_START_TOKEN)
        self.fact_end_id = self.tokenizer_with_facts.convert_tokens_to_ids(FACT_END_TOKEN)

    def _bio_to_annotated_text(
            self,
            input_ids: List[int],
            labels: List[int],
    ) -> str:
        """
        Convert BIO labels to annotated text with <FACT>...</FACT> tags.
        Same as MLMAnnotator._bio_labels_to_annotated_tokens + _decode_annotated_tokens.
        """
        annotated_token_ids = bio_labels_to_annotated_token_ids(
            input_ids=input_ids,
            labels=labels,
            fact_start_id=self.fact_start_id,
            fact_end_id=self.fact_end_id,
        )
        return decode_preserving_annotation_tokens(self.tokenizer_with_facts, annotated_token_ids)

    def __call__(self, eval_pred: EvalPrediction) -> Dict[str, float]:
        predictions = eval_pred.predictions
        labels = eval_pred.label_ids
        input_ids = eval_pred.inputs  # Requires include_for_metrics=["inputs"]

        if isinstance(predictions, tuple):
            predictions = predictions[0]

        predictions = np.argmax(predictions, axis=-1)

        true_labels_for_seqeval = []
        pred_labels_for_seqeval = []

        # Build annotation dicts for create_annotation_report
        reference_annotations = {}
        pred_annotations = {}

        for sample_idx, (pred_seq, label_seq) in enumerate(zip(predictions, labels)):
            true_seq = []
            pred_seq_filtered = []

            # Filter to valid tokens (not -100) for seqeval
            valid_input_ids = []
            valid_true_labels = []
            valid_pred_labels = []

            for i, (pred_label, true_label) in enumerate(zip(pred_seq, label_seq)):
                if true_label != -100:
                    true_seq.append(ID2LABEL[true_label])
                    pred_seq_filtered.append(ID2LABEL[pred_label])
                    valid_input_ids.append(int(input_ids[sample_idx][i]))
                    valid_true_labels.append(int(true_label))
                    valid_pred_labels.append(int(pred_label))

            true_labels_for_seqeval.append(true_seq)
            pred_labels_for_seqeval.append(pred_seq_filtered)

            # Decode BIO labels to annotated text format (same as MLMAnnotator)
            true_annotated_text = self._bio_to_annotated_text(valid_input_ids, valid_true_labels)
            pred_annotated_text = self._bio_to_annotated_text(valid_input_ids, valid_pred_labels)

            # Get plain text (decode without labels = all O labels)
            plain_text = self.tokenizer.decode(valid_input_ids, skip_special_tokens=True)

            sample_key = str(sample_idx)
            reference_annotations[sample_key] = {
                "annotated_text": true_annotated_text,
                "text": plain_text,
            }
            pred_annotations[sample_key] = {
                "annotated_text": pred_annotated_text,
                "text": plain_text,
            }

        # Seqeval metrics (token-level)
        seqeval_results = self.seqeval.compute(
            predictions=pred_labels_for_seqeval,
            references=true_labels_for_seqeval,
            scheme="IOB2",
            mode="strict",
        )

        # Use create_annotation_report for span metrics (same as post-hoc evaluation)
        # No questions in MLM, so bertscore_config=None
        unfaithful_config = MetricsConfig(
            span_metrics=default_token_matching_metrics(),
            bertscore_config=None
        )
        faithful_config = MetricsConfig(
            span_metrics=default_span_matching_metrics(),
            bertscore_config=None
        )
        report = create_annotation_report(
            reference_annotations=reference_annotations,
            pred_annotations=pred_annotations,
            n_workers=None,
            unfaithful_config=unfaithful_config,
            faithful_config=faithful_config,
        )

        # Extract metrics from report
        metrics = {
            "precision": seqeval_results["overall_precision"],
            "recall": seqeval_results["overall_recall"],
            "f1": seqeval_results["overall_f1"],
            "accuracy": seqeval_results["overall_accuracy"],
        }

        for label in LABEL_LIST:
            if label in seqeval_results:
                metrics[f"{label}_precision"] = seqeval_results[label]["precision"]
                metrics[f"{label}_recall"] = seqeval_results[label]["recall"]
                metrics[f"{label}_f1"] = seqeval_results[label]["f1"]

        # Extract span metrics from create_annotation_report nested structure
        mean_metrics = report.get("mean_metrics", {})

        # Helper to extract prf metrics with prefix
        def extract_prf(metrics_dict: dict, metric_name: str, prefix: str):
            if metric_name in metrics_dict:
                m = metrics_dict[metric_name]
                metrics[f"{prefix}_precision"] = m.get("precision")
                metrics[f"{prefix}_recall"] = m.get("recall")
                metrics[f"{prefix}_f1"] = m.get("f1")

        # Unfaithful metrics (all samples) - both macro and micro
        unfaithful_agg = mean_metrics.get("unfaithful_metrics", {})
        for avg_type in ("macro", "micro"):
            unfaithful_m = unfaithful_agg.get(avg_type, {})
            extract_prf(unfaithful_m, "span_iou", f"span_iou_{avg_type}")
            extract_prf(unfaithful_m, "token_f1", f"token_f1_tm_{avg_type}")

        # Faithful metrics (faithful samples only) - both macro and micro
        faithful_agg = mean_metrics.get("faithful_metrics", {})
        for avg_type in ("macro", "micro"):
            faithful_m = faithful_agg.get(avg_type, {})
            extract_prf(faithful_m, "token_f1", f"token_f1_sm_{avg_type}")

        return metrics


def create_lora_config(model_config: ModelConfig) -> LoraConfig:
    """Create LoRA configuration for token classification."""
    return LoraConfig(
        task_type=TaskType.TOKEN_CLS,
        r=model_config.lora.r,
        lora_alpha=model_config.lora.alpha,
        lora_dropout=model_config.lora.dropout,
        target_modules=model_config.lora.target_modules,
        bias="none",
    )


class WeightedTrainer(Trainer):
    """
    Custom Trainer that supports class weights for token classification.
    
    Overrides compute_loss to apply weighted CrossEntropyLoss.
    """

    def __init__(self, class_weights: Optional[dict[TokenBIOLabels, float]] = None, **kwargs):
        super().__init__(**kwargs)
        self.class_weights = class_weights
        self._loss_fn = None

    def _get_loss_fn(self, device: torch.device) -> nn.CrossEntropyLoss:
        """Get or create the loss function with class weights."""
        if self._loss_fn is None:
            if self.class_weights is not None:
                # Create weight tensor ordered by label value
                weight_tensor = torch.tensor(
                    [self.class_weights[label] for label in TokenBIOLabels],
                    dtype=torch.float,
                    device=device,
                )
                self._loss_fn = nn.CrossEntropyLoss(weight=weight_tensor, ignore_index=-100)
            else:
                self._loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
        return self._loss_fn

    def compute_loss(
            self,
            model: nn.Module,
            inputs: Dict[str, Union[torch.Tensor, Any]],
            return_outputs: bool = False,
            num_items_in_batch: Optional[int] = None,
    ):
        """
        Compute loss with optional class weights.
        
        For token classification, we need to reshape logits and labels
        before computing the cross entropy loss.
        """
        labels = inputs.pop("labels", None)
        outputs = model(**inputs)
        logits = outputs.logits

        if labels is not None:
            loss_fn = self._get_loss_fn(logits.device)
            # Reshape for cross entropy: (batch * seq_len, num_classes) and (batch * seq_len,)
            loss = loss_fn(
                logits.view(-1, logits.shape[-1]),
                labels.view(-1),
            )
        else:
            loss = outputs.loss

        return (loss, outputs) if return_outputs else loss


@pyrallis.wrap()
def main(config: MLMExperimentConfig):
    """Main training function."""
    accelerator = Accelerator()

    set_seed(config.training.seed)

    output_path_container = [None]
    if accelerator.is_main_process:
        init_wandb(config)
        config.training.output_dir.mkdir(exist_ok=False, parents=True)
        output_path_container[0] = config.training.output_dir
        init_logging(output_parent_dir=config.training.output_dir, logger_subdir=config.logging.logger_subdir)
        logger.info(f"Starting token classification training with config: {config}")
        logger.info(f"Number of processes: {accelerator.num_processes}")

    broadcast_object_list(output_path_container, from_process=0)
    config.training.output_dir = output_path_container[0]

    if accelerator.is_main_process:
        config_dump_path = config.training.output_dir / "training_config.yaml"
        with open(config_dump_path, "w") as f:
            pyrallis.dump(config, f)
        logger.info(f"Saved config to {config_dump_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        config.model.model_name_or_path,
        trust_remote_code=config.model.trust_remote_code,
    )

    model = AutoModelForTokenClassification.from_pretrained(
        config.model.model_name_or_path,
        num_labels=len(LABEL_LIST),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        trust_remote_code=config.model.trust_remote_code,
        dtype=torch.bfloat16
    )

    if config.model.lora is not None:
        if accelerator.is_main_process:
            logger.info("Applying LoRA configuration")
        lora_config = create_lora_config(config.model)
        model = get_peft_model(model, lora_config)
        if accelerator.is_main_process:
            model.print_trainable_parameters()

    prepare_dataset_config = PrepareDatasetConfig(
        annotated_text_column=config.data.annotated_text_column,
        original_text_column=config.data.original_text_column,
        max_length=config.data.max_seq_length,
        num_workers=config.training.dataloader_num_workers,
    )

    train_dataset = prepare_dataset(
        Path(config.data.train_dataset_path),
        tokenizer,
        prepare_dataset_config,
        filter_non_faithful=config.data.filter_non_faithful,
        max_edit_distance=config.data.max_edit_distance,
        enable_logging=accelerator.is_main_process,
    )

    # Subsample training data if requested
    original_train_size = len(train_dataset)

    # Determine desired number of samples
    desired_num_samples = None
    if config.data.num_train_samples is not None:
        if config.data.num_train_samples > original_train_size:
            raise ValueError(
                f"num_train_samples ({config.data.num_train_samples}) cannot be larger than dataset size ({original_train_size})")
        desired_num_samples = config.data.num_train_samples
    elif config.data.train_sample_fraction is not None:
        desired_num_samples = int(math.ceil(original_train_size * config.data.train_sample_fraction))

    # Perform subsampling if needed
    if desired_num_samples is not None:
        train_dataset = train_dataset.shuffle(seed=config.data.subsample_seed).select(range(desired_num_samples))
        if accelerator.is_main_process:
            if config.data.num_train_samples is not None:
                logger.info(f"Subsampled training data: {desired_num_samples} samples (from {original_train_size})")
            else:
                logger.info(
                    f"Subsampled training data: {desired_num_samples} samples ({config.data.train_sample_fraction:.1%} of {original_train_size})")

    if accelerator.is_main_process:
        logger.info(f"Train dataset size: {len(train_dataset)}")
        # Log to wandb under a separate hierarchy
        if wandb.run is not None:
            wandb.config.update({
                "dataset_info": {
                    "original_train_size": original_train_size,
                    "actual_train_size": len(train_dataset),
                    "subsampled": len(train_dataset) != original_train_size,
                }
            }, allow_val_change=True)

    eval_dataset = None
    if config.data.val_dataset_path:
        val_filter_non_faithful = config.data.val_filter_non_faithful
        if val_filter_non_faithful is None:
            val_filter_non_faithful = config.data.filter_non_faithful
        val_max_edit_distance = config.data.val_max_edit_distance
        if val_max_edit_distance is None:
            val_max_edit_distance = config.data.max_edit_distance
        eval_dataset = prepare_dataset(
            Path(config.data.val_dataset_path),
            tokenizer,
            prepare_dataset_config,
            filter_non_faithful=val_filter_non_faithful,
            max_edit_distance=val_max_edit_distance,
            enable_logging=accelerator.is_main_process,
        )
        if accelerator.is_main_process:
            logger.info(f"Eval dataset size: {len(eval_dataset)}")

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding=True,
        pad_to_multiple_of=config.training.pad_to_multiple_of,
    )

    metrics_computer = MetricsComputer(tokenizer)

    training_args = TrainingArguments(
        output_dir=str(config.training.output_dir),
        num_train_epochs=config.training.num_train_epochs,
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        optim=config.optimizer.optim,
        learning_rate=config.optimizer.learning_rate,
        adam_beta1=config.optimizer.adam_beta1,
        adam_beta2=config.optimizer.adam_beta2,
        adam_epsilon=config.optimizer.adam_epsilon,
        warmup_ratio=config.optimizer.warmup_ratio,
        weight_decay=config.optimizer.weight_decay,
        max_grad_norm=config.optimizer.max_grad_norm,
        lr_scheduler_type=config.optimizer.lr_scheduler_type,
        lr_scheduler_kwargs=config.optimizer.lr_scheduler_kwargs,
        logging_first_step=config.training.logging_first_step,
        logging_strategy=config.training.logging_strategy,
        logging_steps=config.training.logging_steps,
        eval_on_start=config.training.eval_on_start,
        eval_strategy=config.training.eval_strategy if eval_dataset else "no",
        eval_steps=config.training.eval_steps if eval_dataset else None,
        save_strategy=config.training.save_strategy,
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        seed=config.training.seed,
        dataloader_num_workers=config.training.dataloader_num_workers,
        gradient_checkpointing=config.model.gradient_checkpointing,
        remove_unused_columns=False,
        include_for_metrics=["inputs"],  # Required for character-level span IoU metrics
        load_best_model_at_end=False if config.training.save_strategy == "no" else (True if eval_dataset else False),
        metric_for_best_model="eval_token_f1_sm_micro_f1" if eval_dataset else None,
        greater_is_better=True if eval_dataset else None,
    )

    trainer_kwargs = dict(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=metrics_computer,
    )

    if config.training.class_weights is not None:
        if accelerator.is_main_process:
            logger.info(f"Using class weights: {config.training.class_weights}")
        trainer = WeightedTrainer(class_weights=config.training.class_weights, **trainer_kwargs)
    else:
        trainer = Trainer(**trainer_kwargs)

    if accelerator.is_main_process:
        logger.info("Logging first dataloader samples to wandb...")
        train_dataloader = trainer.get_train_dataloader()
        log_dataloader_samples_to_wandb(
            train_dataloader,
            tokenizer,
            num_samples=3,
            task_type="token_classification",
            label_names=LABEL_LIST,
        )
        logger.info("Starting training...")
    trainer.train()

    # Only save model if save_strategy is not "no"
    if config.training.save_strategy != "no":
        logger.info(f"Saving model to {config.training.output_dir}")
        trainer.save_model()
        if accelerator.is_main_process:
            logger.info(f"Saving tokenizer and config to {config.training.output_dir}")
            tokenizer.save_pretrained(config.training.output_dir)
    else:
        logger.info("Skipping model save (save_strategy='no')")

    if accelerator.is_main_process:
        logger.info("Training complete!")

        if wandb.run is not None:
            wandb.finish()

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
