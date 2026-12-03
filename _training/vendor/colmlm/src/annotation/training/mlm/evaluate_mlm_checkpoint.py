import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pyrallis
import torch
from loguru import logger
from peft import PeftModel
from tqdm import tqdm
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    DataCollatorForTokenClassification,
)

from annotation.training.mlm.train import MetricsComputer, LABEL_LIST, ID2LABEL, LABEL2ID, PrepareDatasetConfig, \
    prepare_dataset


@dataclass
class EvalConfig:
    """Configuration for standalone evaluation."""

    # Model/checkpoint path (required)
    checkpoint_path: Path = field(default=None)

    # Dataset path (required)
    eval_dataset_path: Path = field(default=None)

    # Model settings
    trust_remote_code: bool = False

    # Data settings
    max_seq_length: int = 512
    original_text_column: str = "text"
    annotated_text_column: str = "annotated_text"
    filter_non_faithful: bool = True
    max_edit_distance: Optional[float] = None

    # Evaluation settings
    batch_size: int = 16
    num_workers: int = 4
    num_samples: Optional[int] = None  # Limit number of samples to evaluate
    seed: int = 18

    # Output settings
    output_file: Optional[Path] = None  # If None, print to stdout

    def __post_init__(self):
        if self.checkpoint_path is None:
            raise ValueError("checkpoint_path is required")
        if self.eval_dataset_path is None:
            raise ValueError("eval_dataset_path is required")


def load_model_and_tokenizer(config: EvalConfig):
    """Load model and tokenizer from checkpoint."""
    checkpoint_path = Path(config.checkpoint_path)

    logger.info(f"Loading tokenizer from {checkpoint_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        trust_remote_code=config.trust_remote_code,
    )

    # Check if this is a PEFT/LoRA checkpoint
    adapter_config_path = checkpoint_path / "adapter_config.json"
    is_peft = adapter_config_path.exists()

    if is_peft:
        logger.info("Detected PEFT/LoRA checkpoint, loading base model and adapter")
        # Load adapter config to get base model name
        with open(adapter_config_path) as f:
            adapter_config = json.load(f)
        base_model_name = adapter_config.get("base_model_name_or_path")

        # Load base model
        base_model = AutoModelForTokenClassification.from_pretrained(
            base_model_name,
            num_labels=len(LABEL_LIST),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            trust_remote_code=config.trust_remote_code,
        )

        # Load PEFT adapter
        model = PeftModel.from_pretrained(base_model, checkpoint_path)
        model = model.merge_and_unload()  # Merge for faster inference
    else:
        logger.info("Loading full model checkpoint")
        model = AutoModelForTokenClassification.from_pretrained(
            checkpoint_path,
            num_labels=len(LABEL_LIST),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            trust_remote_code=config.trust_remote_code,
        )

    return model, tokenizer


def prepare_eval_dataset(config: EvalConfig, tokenizer):
    """Prepare evaluation dataset."""
    logger.info(f"Loading dataset from {config.eval_dataset_path}")
    prepare_dataset_config = PrepareDatasetConfig(
        annotated_text_column=config.annotated_text_column,
        original_text_column=config.original_text_column,
        max_length=config.max_seq_length,
        num_workers=config.num_workers,
    )

    processed_dataset = prepare_dataset(
        dataset_path=config.eval_dataset_path,
        tokenizer=tokenizer,
        config=prepare_dataset_config,
        filter_non_faithful=config.filter_non_faithful,
        max_edit_distance=config.max_edit_distance,
        enable_logging=True,
    )

    return processed_dataset


def run_evaluation(model, tokenizer, dataset, config: EvalConfig):
    """Run evaluation and compute metrics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model = model.to(device)
    model.eval()

    data_collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer,
        padding='max_length',
        max_length=config.max_seq_length,
        pad_to_multiple_of=8,
    )

    # Create dataloader
    from torch.utils.data import DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        collate_fn=data_collator,
        num_workers=config.num_workers,
        shuffle=False,
    )

    metrics_computer = MetricsComputer(tokenizer)

    all_predictions = []
    all_labels = []
    all_inputs = []

    logger.info(f"Running evaluation on {len(dataset)} samples...")

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Processing batches")):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"]

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits

            all_predictions.append(logits.cpu().numpy())
            all_labels.append(labels.numpy())
            all_inputs.append(input_ids.cpu().numpy())

    # Concatenate all batches
    predictions = np.concatenate(all_predictions, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    inputs = np.concatenate(all_inputs, axis=0)

    # Create EvalPrediction-like object
    class EvalPrediction:
        def __init__(self, predictions, label_ids, inputs):
            self.predictions = predictions
            self.label_ids = label_ids
            self.inputs = inputs

    eval_pred = EvalPrediction(predictions, labels, inputs)

    # Compute metrics
    logger.info("Computing metrics...")
    metrics = metrics_computer(eval_pred)

    return metrics


def main():
    config = pyrallis.parse(config_class=EvalConfig)

    # Setup logging
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    print("=" * 80)
    print("MLM Checkpoint Evaluation")
    print("=" * 80)
    print(f"Checkpoint: {config.checkpoint_path}")
    print(f"Dataset: {config.eval_dataset_path}")
    print("=" * 80)

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(config)

    # Prepare dataset
    dataset = prepare_eval_dataset(config, tokenizer)
    # Perform subsampling if needed
    if config.num_samples is not None:
        original_train_size = len(dataset)
        dataset = dataset.shuffle(seed=config.seed).select(range(config.num_samples))
        logger.info(f"Subsampled training data: {config.num_samples} samples (from {original_train_size})")

    # Run evaluation
    metrics = run_evaluation(model, tokenizer, dataset, config)

    # Format results
    results = {
        "checkpoint": str(config.checkpoint_path),
        "dataset": str(config.eval_dataset_path),
        "num_samples": len(dataset),
        "metrics": metrics,
    }

    # Output results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    print(f"\nDataset: {config.eval_dataset_path}")
    print(f"Samples evaluated: {len(dataset)}")

    print("\n--- Token-level Metrics (seqeval) ---")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")
    print(f"  F1:        {metrics['f1']:.4f}")
    print(f"  Accuracy:  {metrics['accuracy']:.4f}")

    if "span_iou_precision" in metrics:
        print("\n--- Character-level Span IoU Metrics ---")
        print(f"  Precision: {metrics['span_iou_precision']:.4f}")
        print(f"  Recall:    {metrics['span_iou_recall']:.4f}")
        print(f"  F1:        {metrics['span_iou_f1']:.4f}")

    if "token_f1_tm_precision" in metrics:
        print("\n--- Token-F1 Metrics (Token Matching) ---")
        print(f"  Precision: {metrics['token_f1_tm_precision']:.4f}")
        print(f"  Recall:    {metrics['token_f1_tm_recall']:.4f}")
        print(f"  F1:        {metrics['token_f1_tm_f1']:.4f}")

    if "token_f1_sm_precision" in metrics:
        print("\n--- Token-F1 Metrics (Span Matching) ---")
        print(f"  Precision: {metrics['token_f1_sm_precision']:.4f}")
        print(f"  Recall:    {metrics['token_f1_sm_recall']:.4f}")
        print(f"  F1:        {metrics['token_f1_sm_f1']:.4f}")

    if any(k.startswith("B_") or k.startswith("I_") or k.startswith("O_") for k in metrics):
        print("\n--- Per-label Metrics ---")
        for label in LABEL_LIST:
            if f"{label}_f1" in metrics:
                print(
                    f"  {label}: P={metrics[f'{label}_precision']:.4f}, R={metrics[f'{label}_recall']:.4f}, F1={metrics[f'{label}_f1']:.4f}")

    print("=" * 80)

    # Save to file if requested
    if config.output_file:
        output_path = Path(config.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
