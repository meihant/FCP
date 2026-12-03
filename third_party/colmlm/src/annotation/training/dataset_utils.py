import json
import re
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import datasets
import pandas as pd
from loguru import logger
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from annotation.common import extract_annotations, FACT_TAG_PATTERN

FACT_START_TOKEN = "<FACT>"
FACT_END_TOKEN = "</FACT>"
QUESTION_START_TOKEN = "<QUESTION>"
QUESTION_END_TOKEN = "</QUESTION>"
ANSWER_START_TOKEN = "<ANSWER>"
ANSWER_END_TOKEN = "</ANSWER>"

ALL_ANNOTATION_TOKENS = [
    FACT_START_TOKEN, FACT_END_TOKEN,
    QUESTION_START_TOKEN, QUESTION_END_TOKEN,
    ANSWER_START_TOKEN, ANSWER_END_TOKEN,
]


class TokenBIOLabels(IntEnum):
    O = 0
    B = 1
    I = 2


def load_generative_dataset(dataset_path: Path) -> pd.DataFrame:
    """
    Load annotations dataset from either single JSON file or sharded directory.
    
    Supports two formats:
    1. Single JSON file (legacy):
       ```json
       {
         "annotations": {
           "id1": {"text": "...", "annotated_text": "..."},
           ...
         }
       }
       ```
    
    2. Sharded directory (new):
       ```
       dataset_path/
       ├── llm_details.json (optional)
       ├── dataset_details.json (optional)
       └── annotations/
           ├── shard_0000.jsonl
           ├── shard_0001.jsonl
           └── ...
       ```
       Each JSONL line: {"id": "...", "text": "...", "annotated_text": "..."}
    
    Args:
        dataset_path: Path to either a JSON file or sharded annotations directory
        
    Returns:
        DataFrame with 'id', 'text', 'annotated_text' columns
    """
    if dataset_path.is_file():
        # Legacy single JSON file format
        return _load_from_json_file(dataset_path)
    elif dataset_path.is_dir():
        # New sharded directory format
        return _load_from_sharded_dir(dataset_path)
    else:
        raise FileNotFoundError(f"Dataset path not found: {dataset_path}")


def _load_from_json_file(json_path: Path) -> pd.DataFrame:
    """Load from legacy single JSON file format."""
    with json_path.open('r') as f:
        annotations = json.load(f)
    df = pd.DataFrame.from_records([{'id': k, **v} for k, v in annotations['annotations'].items()])
    return df


def _load_from_sharded_dir(dir_path: Path) -> pd.DataFrame:
    """
    Load from sharded directory format.
    
    Finds all JSONL shard files whose direct parent directory is 'annotations'
    anywhere under ``dir_path``.  This supports both the single-dir layout
    (``dir_path/annotations/shard_*.jsonl``) and multi-subdir layouts where
    each child of ``dir_path`` has its own ``annotations/`` subdirectory
    (e.g. ``dir_path/A/annotations/shard_*.jsonl``,
    ``dir_path/B/annotations/shard_*.jsonl``).
    """
    # Find all JSONL shard files with 'annotations' as their direct parent.
    shard_files = sorted(dir_path.rglob("annotations/shard_*.jsonl"))

    if not shard_files:
        raise FileNotFoundError(
            f"No shard files found under {dir_path}. "
            f"Expected files matching 'annotations/shard_*.jsonl' (optionally "
            f"nested under per-subset subdirectories)."
        )

    # Group shards by their parent 'annotations' directory for logging.
    annotations_dirs = sorted({shard.parent for shard in shard_files})

    # Load all shards
    records = []
    for shard_file in shard_files:
        with shard_file.open('r') as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

    logger.info(
        f"Loaded {len(records)} annotations from {len(shard_files)} shards "
        f"across {len(annotations_dirs)} annotations director"
        f"{'y' if len(annotations_dirs) == 1 else 'ies'} in {dir_path}"
    )

    df = pd.DataFrame.from_records(records)
    return df


def remove_non_faithful_samples(dataset_df: pd.DataFrame, annotated_text_column: str = "annotated_text",
                                original_text_column: str = "text") -> pd.DataFrame:
    # noinspection PyTypeChecker
    df: pd.DataFrame = dataset_df.copy()
    df[['annotations', 'annotated_stripped_text']] = df[annotated_text_column].apply(
        lambda x: pd.Series(extract_annotations(x), index=['annotations', 'annotated_stripped_text']))
    df['is_faithful'] = df[original_text_column] == df['annotated_stripped_text']
    df = df.loc[df['is_faithful']].copy()
    df.drop(columns=['is_faithful', 'annotated_stripped_text', 'annotations'], inplace=True)
    return df


def add_annotation_tokens_to_tokenizer(tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast) -> int:
    """
    Add all annotation special tokens to the tokenizer.
    
    Returns:
        Number of tokens added
    """
    special_tokens = {"additional_special_tokens": ALL_ANNOTATION_TOKENS}
    return tokenizer.add_special_tokens(special_tokens)


def add_fact_tokens_to_tokenizer(tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast) -> int:
    """Legacy function - only adds FACT tokens (for MLM task that doesn't use questions)."""
    special_tokens = {"additional_special_tokens": [FACT_START_TOKEN, FACT_END_TOKEN]}
    return tokenizer.add_special_tokens(special_tokens)


def to_llm_format(annotated_text: str, include_answers: bool = False) -> str:
    """
    Convert original annotation format to LLM-compatible format.
    
    Transforms: <FACT q="some question">content</FACT>
    To:         <FACT><QUESTION>some question</QUESTION>content</FACT>
    
    When include_answers=True, also adds <ANSWER>...</ANSWER> tags:
    To:         <FACT><QUESTION>some question</QUESTION><ANSWER>some answer</ANSWER>content</FACT>
    If no a= attribute is present, the fact span content is used as the answer.
    
    Args:
        annotated_text: Text with <FACT q="..." a="...">...</FACT> tags
        include_answers: Whether to include <ANSWER>...</ANSWER> tags in the output
        
    Returns:
        Text with <FACT><QUESTION>...</QUESTION>...</FACT> format (with optional answer tags)
    """
    def replace_match(match):
        question = match.group(1)  # Will be None if no q attribute
        answer = match.group(2)  # Will be None if no a attribute
        content = match.group(3)

        parts = [FACT_START_TOKEN]
        if question is not None:
            parts.append(f"{QUESTION_START_TOKEN}{question}{QUESTION_END_TOKEN}")
        if include_answers:
            # When no answer attribute, use the fact span content as the answer
            if answer is None:
                answer = content
            parts.append(f"{ANSWER_START_TOKEN}{answer}{ANSWER_END_TOKEN}")
        parts.append(f"{content}{FACT_END_TOKEN}")
        return "".join(parts)

    return FACT_TAG_PATTERN.sub(replace_match, annotated_text)


def from_llm_format(llm_text: str) -> str:
    """
    Convert LLM-compatible format back to original annotation format.
    
    Transforms: <FACT><QUESTION>some question</QUESTION><ANSWER>some answer</ANSWER>content</FACT>
    To:         <FACT q="some question" a="some answer">content</FACT>
    
    Also handles <FACT>content</FACT> (no question/answer) - leaves as is.
    
    Args:
        llm_text: Text with <FACT><QUESTION>...</QUESTION><ANSWER>...</ANSWER>...</FACT> format
        
    Returns:
        Text with <FACT q="..." a="...">...</FACT> format
    """
    # Pattern to match <FACT> optionally followed by <QUESTION>...</QUESTION>
    # optionally followed by <ANSWER>...</ANSWER>, then content, then </FACT>
    pattern = r'<FACT>(?:<QUESTION>([^<]*)</QUESTION>)?(?:<ANSWER>([^<]*)</ANSWER>)?([^<]*)</FACT>'

    def replace_match(match):
        question = match.group(1)  # Will be None if no QUESTION tags
        answer = match.group(2)  # Will be None if no ANSWER tags
        content = match.group(3)

        attrs = ""
        if question is not None:
            attrs += f' q="{question}"'
        if answer is not None:
            attrs += f' a="{answer}"'

        return f'<FACT{attrs}>{content}</FACT>'

    return re.sub(pattern, replace_match, llm_text)


def decode_preserving_annotation_tokens(tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast, token_ids: list[int]) -> str:
    """
    Decode token IDs while skipping special tokens EXCEPT annotation tokens.
    
    This ensures that <FACT>, </FACT>, <QUESTION>, </QUESTION> are preserved
    in the decoded output, while other special tokens (like BOS, EOS, PAD) are removed.
    
    Args:
        tokenizer: The tokenizer to use for decoding
        token_ids: List of token IDs to decode
        
    Returns:
        Decoded string with annotation tokens preserved
    """
    # Get all special tokens as a set for efficient lookup
    all_special_tokens_set = set(tokenizer.all_special_tokens)
    
    # Get annotation tokens that exist in the tokenizer
    annotation_tokens_set = {token for token in ALL_ANNOTATION_TOKENS if token in all_special_tokens_set}
    
    # Get annotation token IDs
    annotation_token_ids = set()
    for token in annotation_tokens_set:
        annotation_token_ids.add(tokenizer.convert_tokens_to_ids(token))
    
    # Filter out special tokens that are NOT annotation tokens
    filtered_ids = []
    for token_id in token_ids:
        # Keep the token if it's not a special token, or if it's an annotation token
        if token_id not in tokenizer.all_special_ids or token_id in annotation_token_ids:
            filtered_ids.append(token_id)
    
    # Decode without skipping any tokens (we already filtered)
    return tokenizer.decode(filtered_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def process_dataset_for_token_classification(
        dataset: datasets.Dataset,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        max_seq_length: Optional[int],
        original_text_column: str = "text",
        annotated_text_column: str = "annotated_text",
        num_proc: int = 4,
        batch_size: int = 1000,
        use_clean_text_only: bool = False,
) -> datasets.Dataset:
    """
    Process dataset for token classification with BIO tagging.
    
    Uses offset mapping to map annotation spans to tokens, ensuring identical
    tokenization whether the text has annotations (no tokenization bias).
    
    Args:
        dataset: Dataset with original text and annotated text columns
        tokenizer: The tokenizer to use (must support return_offsets_mapping)
        max_seq_length: Maximum sequence length (None for no truncation)
        original_text_column: Name of the column containing clean text
        annotated_text_column: Name of the column containing text with <FACT> tags
        num_proc: Number of processes for multiprocessing
        batch_size: Batch size for processing
        use_clean_text_only: If True, use the clean text extracted from annotated_text
            for tokenization instead of original_text. Useful when allowing non-faithful
            samples (edit distance > 0).
    
    Returns:
        Processed dataset with 'input_ids', 'labels', and 'attention_mask' columns
        Labels: 0=O (outside), 1=B (beginning), 2=I (inside)
    """
    processed_dataset = dataset.map(
        process_batch_for_token_classification,
        batched=True,
        batch_size=batch_size,
        num_proc=num_proc,
        desc="Tokenizing and labeling for token classification",
        fn_kwargs=dict(
            tokenizer=tokenizer,
            annotated_text_column=annotated_text_column,
            original_text_column=original_text_column,
            max_seq_length=max_seq_length,
            use_clean_text_only=use_clean_text_only,
        )
    )

    return processed_dataset


def extract_annotation_spans(annotated_text: str) -> Tuple[str, list[Tuple[int, int]]]:
    """
    Extract character spans of FACT annotations relative to the clean (stripped) text.
    
    Args:
        annotated_text: Text with <FACT>...</FACT> tags
        
    Returns:
        Tuple of (clean_text, spans) where spans is a sorted list of (start, end) character indices
    """
    spans = []
    clean_text = ""
    i = 0
    
    while i < len(annotated_text):
        if annotated_text[i:].startswith(FACT_START_TOKEN):
            start = len(clean_text)
            i += len(FACT_START_TOKEN)
            end_tag_pos = annotated_text.find(FACT_END_TOKEN, i)
            if end_tag_pos == -1:
                raise ValueError(f"Unclosed FACT tag in: {annotated_text}")
            content = annotated_text[i:end_tag_pos]
            clean_text += content
            spans.append((start, len(clean_text)))
            i = end_tag_pos + len(FACT_END_TOKEN)
        else:
            clean_text += annotated_text[i]
            i += 1
    
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            raise ValueError(f"Overlapping spans detected: {spans}")
    
    return clean_text, spans


def assign_bio_labels(
        input_ids: list[int],
        offsets: list[Tuple[int, int]],
        spans: list[Tuple[int, int]]
) -> tuple[list[int], list[int]]:
    """
    Assign BIO labels to tokens based on character span overlap.
    
    Uses efficient cursor-based traversal since spans are non-overlapping and sorted.
    
    Args:
        offsets: List of (char_start, char_end) for each token from tokenizer
        spans: Sorted list of (start, end) annotation spans
        
    Returns:
        List of BIO labels (0=O, 1=B, 2=I) for each token
    """
    final_input_ids = []
    labels = []
    span_idx = 0
    num_spans = len(spans)
    last_char_position = max(x[1] for x in offsets)
    
    for input_id, (token_start, token_end) in zip(input_ids, offsets):
        final_input_ids.append(input_id)
        if token_start == token_end == 0:
            labels.append(TokenBIOLabels.O)
            continue
        
        while span_idx < num_spans and spans[span_idx][1] <= token_start:
            span_idx += 1
        
        if span_idx >= num_spans:
            labels.append(TokenBIOLabels.O)
            continue
        
        span_start, span_end = spans[span_idx]
        
        if token_end <= span_start:
            labels.append(TokenBIOLabels.O)
        elif span_end > last_char_position:
            # This span extends beyond the end of the input_ids.
            # We want to skip all of this span's tokens because we don't want a truncated span.
            final_input_ids.pop(-1)
        elif token_start >= span_start and token_end <= span_end:
            if token_start == span_start:
                labels.append(TokenBIOLabels.B)
            else:
                labels.append(TokenBIOLabels.I)
        elif token_start < span_end and token_end > span_start:
            if token_start <= span_start:
                labels.append(TokenBIOLabels.B)
            else:
                labels.append(TokenBIOLabels.I)
        else:
            labels.append(TokenBIOLabels.O)
    
    return final_input_ids, labels


def bio_labels_to_annotated_token_ids(
        input_ids: List[int],
        labels: List[int],
        fact_start_id: int,
        fact_end_id: int,
) -> List[int]:
    """
    Convert BIO labels back to token sequence with <FACT>...</FACT> tags inserted.
    
    This is the inverse of the BIO labeling process - it takes token IDs and their
    BIO labels and produces a new token sequence with FACT tokens inserted at
    the appropriate positions.
    
    Args:
        input_ids: List of token IDs from the tokenizer
        labels: List of BIO labels (0=O, 1=B, 2=I, -100=special token to ignore)
        fact_start_id: Token ID for <FACT> token
        fact_end_id: Token ID for </FACT> token
        
    Returns:
        New token sequence with FACT_START and FACT_END tokens inserted
    """
    result_ids = []
    n = len(input_ids)
    
    for i, (token_id, label) in enumerate(zip(input_ids, labels)):
        # Get next label (treating end of sequence and special tokens as O)
        next_label = labels[i + 1] if i + 1 < n else TokenBIOLabels.O
        if next_label == -100:
            next_label = TokenBIOLabels.O
        
        # Insert <FACT> before B tokens
        if label == TokenBIOLabels.B:
            result_ids.append(fact_start_id)
        
        # Add the current token
        result_ids.append(token_id)
        
        # Insert </FACT> after B or I when next token is O (or end of fact span)
        if label in (TokenBIOLabels.B, TokenBIOLabels.I):
            if next_label == TokenBIOLabels.O or next_label == TokenBIOLabels.B:
                result_ids.append(fact_end_id)
        # Insert <FACT> before I tokens if they come after O (the B label is missing)
        elif label == TokenBIOLabels.O and next_label == TokenBIOLabels.I:
            result_ids.append(fact_start_id)
    
    return result_ids


def bio_labels_to_char_spans(
        labels: List[int],
        offsets: List[Tuple[int, int]],
) -> List[Tuple[int, int]]:
    """
    Convert BIO labels to character-level spans using offset mapping.
    
    This function extracts character spans directly from BIO labels and token offsets,
    bypassing text decoding entirely. This ensures character positions match the
    original text exactly, avoiding tokenization spacing artifacts.
    
    Args:
        labels: List of BIO labels (0=O, 1=B, 2=I)
        offsets: List of (char_start, char_end) for each token from tokenizer
        
    Returns:
        List of (span_start, span_end) character positions
    """
    spans = []
    current_span_start = None
    current_span_end = None
    
    for i, (label, (char_start, char_end)) in enumerate(zip(labels, offsets)):
        # Skip special tokens (offset 0,0)
        if char_start == char_end == 0:
            continue
            
        if label == TokenBIOLabels.B:
            # Start of a new span - save previous span if exists
            if current_span_start is not None:
                spans.append((current_span_start, current_span_end))
            current_span_start = char_start
            current_span_end = char_end
        elif label == TokenBIOLabels.I:
            if current_span_start is not None:
                # Continue current span
                current_span_end = char_end
            else:
                # Orphan I label - treat as B
                current_span_start = char_start
                current_span_end = char_end
        else:  # O label
            # End current span if exists
            if current_span_start is not None:
                spans.append((current_span_start, current_span_end))
                current_span_start = None
                current_span_end = None
    
    # Don't forget the last span
    if current_span_start is not None:
        spans.append((current_span_start, current_span_end))
    
    return spans


def process_batch_for_token_classification(
        examples: Dict[str, list[Any]],
        *, tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        max_seq_length: Optional[int],
        annotated_text_column: str = "annotated_text",
        original_text_column: str = "text",
        use_clean_text_only: bool = False,
) -> Dict[str, list[list[Any]]]:
    """
    Process batch using offset mapping to avoid tokenization bias.
    
    Tokenizes the original text (without annotations) and maps annotation spans
    to tokens via character offsets. This ensures identical tokenization
    regardless of whether the text has annotations.
    
    Args:
        examples: Batch dict with original_text_column and annotated_text_column
        tokenizer: Tokenizer to use (no special FACT tokens needed)
        max_seq_length: Maximum sequence length (None for no truncation)
        annotated_text_column: Column name for text with <FACT> tags
        original_text_column: Column name for clean text
        use_clean_text_only: If True, use the clean text extracted from annotated_text
            for tokenization instead of original_text. This is useful when allowing
            non-faithful samples (edit distance > 0) where the annotated text may
            differ from the original. When False (default), requires clean_text == orig_text.
        
    Returns:
        Dict with 'input_ids', 'labels', 'attention_mask' lists
    """
    batch_input_ids = []
    batch_labels = []
    batch_attention_mask = []
    
    for orig_text, annot_text in zip(examples[original_text_column], examples[annotated_text_column]):
        clean_text, spans = extract_annotation_spans(annot_text)
        
        if use_clean_text_only:
            text_to_tokenize = clean_text
        else:
            if clean_text != orig_text:
                raise ValueError(
                    f"Annotated text (stripped) does not match original text.\n"
                    f"Original: {orig_text[:200]}...\n"
                    f"Stripped: {clean_text[:200]}..."
                )
            text_to_tokenize = orig_text
        
        encoding = tokenizer(
            text_to_tokenize,
            add_special_tokens=True,
            return_offsets_mapping=True,
            truncation=True if max_seq_length else False,
            max_length=max_seq_length,
        )
        input_ids = encoding['input_ids']
        offsets = encoding['offset_mapping']
        
        input_ids, labels = assign_bio_labels(input_ids, offsets, spans)
        
        batch_input_ids.append(input_ids)
        batch_labels.append(labels)
        batch_attention_mask.append([1] * len(labels))
    
    return {
        'input_ids': batch_input_ids,
        'labels': batch_labels,
        'attention_mask': batch_attention_mask,
    }


def display_sample(
        sample: Dict[str, Any],
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        max_tokens: int = None
) -> None:
    """
    Display a processed sample with clear token-label alignment.
    
    Args:
        sample: A single sample from the processed dataset with 'input_ids' and 'labels'
        tokenizer: The tokenizer used to process the data
        max_tokens: Maximum number of tokens to display (None for all)
    """
    input_ids = sample['input_ids']
    labels = sample['labels']

    if max_tokens is not None:
        input_ids = input_ids[:max_tokens]
        labels = labels[:max_tokens]

    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    # Calculate column widths for alignment
    max_token_len = max(len(token) for token in tokens) if tokens else 0
    max_token_len = max(max_token_len, len("Token"))

    # Print header
    print(f"{'Token':<{max_token_len}} | Label | Label Name")
    print("-" * (max_token_len + 25))

    # Print each token-label pair
    for token, label in zip(tokens, labels):
        label_name = TokenBIOLabels(label).name
        print(f"{token:<{max_token_len}} | {label:5} | {label_name}")

    print(f"\nTotal tokens: {len(tokens)}")

    # Print summary statistics
    label_counts = {
        'O': sum(1 for l in labels if l == TokenBIOLabels.O),
        'B': sum(1 for l in labels if l == TokenBIOLabels.B),
        'I': sum(1 for l in labels if l == TokenBIOLabels.I)
    }
    print(f"Label distribution: O={label_counts['O']}, B={label_counts['B']}, I={label_counts['I']}")


def log_dataloader_samples_to_wandb(
        dataloader,
        tokenizer: PreTrainedTokenizer | PreTrainedTokenizerFast,
        num_samples: int = 3,
        task_type: str = "generative",
        label_names: list[str] | None = None,
        extra_fields: list[str] | None = None,
) -> None:
    """
    Log the first few samples from a dataloader to wandb.
    
    Shows both raw tensor data and a readable token-level display.
    
    Args:
        dataloader: The PyTorch DataLoader to sample from
        tokenizer: Tokenizer for decoding tokens
        num_samples: Number of samples to log
        task_type: "generative" or "token_classification"
        label_names: List of label names for token classification (e.g., ["O", "B", "I"])
        extra_fields: Additional batch fields to include in the logged tables.
            Per-token fields (same length as input_ids) are added as columns in the
            token-level table. Scalar fields are added to the raw data table.
    """
    try:
        import wandb
        if wandb.run is None:
            return
    except ImportError:
        return

    first_batch = next(iter(dataloader))

    batch_size = first_batch["input_ids"].shape[0]
    samples_to_log = min(num_samples, batch_size)

    for sample_idx in range(samples_to_log):
        input_ids = first_batch["input_ids"][sample_idx].tolist()
        attention_mask = first_batch.get("attention_mask", [None])[sample_idx]
        if attention_mask is not None:
            attention_mask = attention_mask.tolist()

        tokens = tokenizer.convert_ids_to_tokens(input_ids)
        decoded_text = tokenizer.decode(input_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

        # Resolve extra fields into per-token and scalar buckets
        per_token_extras: dict[str, list] = {}
        scalar_extras: dict[str, Any] = {}
        for field in (extra_fields or []):
            val = first_batch.get(field)
            if val is None:
                continue
            sample_val = val[sample_idx]
            if hasattr(sample_val, "tolist"):
                sample_val = sample_val.tolist()
            if isinstance(sample_val, list) and len(sample_val) == len(input_ids):
                per_token_extras[field] = sample_val
            else:
                scalar_extras[field] = sample_val

        raw_data = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "decoded_text": decoded_text,
            **scalar_extras,
        }

        if task_type == "token_classification":
            labels = first_batch.get("labels", [None])[sample_idx]
            if labels is not None:
                labels = labels.tolist()
                raw_data["labels"] = labels

                extra_columns = list(per_token_extras.keys())
                table_data = []
                for i, (token, token_id, label) in enumerate(zip(tokens, input_ids, labels)):
                    label_name = label_names[label] if label_names and label >= 0 else str(label)
                    attn = attention_mask[i] if attention_mask else "N/A"
                    row = [i, token, token_id, label, label_name, attn]
                    row.extend(per_token_extras[c][i] for c in extra_columns)
                    table_data.append(row)

                readable_table = wandb.Table(
                    columns=["Position", "Token", "Token ID", "Label ID", "Label", "Attn Mask"] + extra_columns,
                    data=table_data
                )
                wandb.log({f"dataloader_samples/sample_{sample_idx}_tokens": readable_table}, commit=False)

        else:
            labels = first_batch.get("labels")
            if labels is not None:
                sample_labels = labels[sample_idx].tolist()
                raw_data["labels"] = sample_labels

                extra_columns = list(per_token_extras.keys())
                table_data = []
                for i, (token, token_id, label) in enumerate(zip(tokens, input_ids, sample_labels)):
                    label_token = tokenizer.decode([label]) if label >= 0 else "[IGNORE]"
                    attn = attention_mask[i] if attention_mask else "N/A"
                    row = [i, token, token_id, label, label_token, attn]
                    row.extend(per_token_extras[c][i] for c in extra_columns)
                    table_data.append(row)

                readable_table = wandb.Table(
                    columns=["Position", "Token", "Token ID", "Label ID", "Label Token", "Attn Mask"] + extra_columns,
                    data=table_data
                )
                wandb.log({f"dataloader_samples/sample_{sample_idx}_tokens": readable_table}, commit=False)
            else:
                extra_columns = list(per_token_extras.keys())
                table_data = []
                for i, (token, token_id) in enumerate(zip(tokens, input_ids)):
                    attn = attention_mask[i] if attention_mask else "N/A"
                    row = [i, token, token_id, attn]
                    row.extend(per_token_extras[c][i] for c in extra_columns)
                    table_data.append(row)

                readable_table = wandb.Table(
                    columns=["Position", "Token", "Token ID", "Attn Mask"] + extra_columns,
                    data=table_data
                )
                wandb.log({f"dataloader_samples/sample_{sample_idx}_tokens": readable_table}, commit=False)

        wandb.log({f"dataloader_samples/sample_{sample_idx}_raw": wandb.Table(
            columns=["Field", "Value"],
            data=[[k, str(v)] for k, v in raw_data.items()]
        )}, commit=False)
