"""
Data selection script for subsampling from allenai/dolmino-mix-1124 dataset.

Generates stratified train/val/test splits based on token length distribution.
Supports extending existing subsets while maintaining mutual exclusivity.
"""
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pyrallis
from datasets import load_dataset
from loguru import logger
from transformers import AutoTokenizer

from annotation.common import add_unique_ids_to_dataset
from consts import DATA_SELECTION_DIR

TRAIN_IDS_FILE = "train_ids.txt"
VAL_IDS_FILE = "val_ids.txt"
TEST_IDS_FILE = "test_ids.txt"
CONFIG_FILE = "config.yaml"


@dataclass(kw_only=True)
class DataSelectionConfig:
    """Configuration for data selection from dolmino-mix-1124."""

    tokenizer: str = "meta-llama/Llama-3.2-1B"
    train_size: int = 1000
    val_size: int = 100
    test_size: int = 100

    min_length: int = 100
    max_length: int = 512
    bin_width: int = 100

    seed: int = 18
    use_only_first_n_samples: Optional[int] = None

    output_dir: Path
    existing_dir: Optional[Path] = None

    dataset_name: str = "allenai/dolmino-mix-1124"
    dataset_subset: Optional[str] = "wiki"
    dataset_split: str = "train"
    text_column: str = "text"
    id_column: str = "id"

    num_proc: int = 8
    batch_size: int = 1000

    def __post_init__(self):
        if not self.output_dir.is_absolute():
            self.output_dir = DATA_SELECTION_DIR / self.output_dir
        if self.existing_dir is not None and not self.existing_dir.is_absolute():
            self.existing_dir = DATA_SELECTION_DIR / self.existing_dir

    def get_data_selection_hash(self) -> str:
        keys_to_pop = ['output_dir', 'num_proc', 'batch_size']
        config_dict = pyrallis.encode(self)
        for key in keys_to_pop:
            config_dict.pop(key)
        return hashlib.sha256(json.dumps(config_dict).encode()).hexdigest()


def compute_num_bins(min_length: int, max_length: int, bin_width: int) -> int:
    """Compute the number of bins for the given length range and bin width."""
    return (max_length - min_length) // bin_width


def get_bin_index(length: int, min_length: int, max_length: int, bin_width: int) -> Optional[int]:
    """Get the bin index for a given token length. Returns None if out of range."""
    if length < min_length or length > max_length:
        return None
    num_bins = compute_num_bins(min_length, max_length, bin_width)
    bin_idx = (length - min_length) // bin_width
    return min(bin_idx, num_bins - 1)


def load_existing_ids(directory: Path) -> tuple[set[str], set[str], set[str]]:
    """Load existing IDs from a directory."""
    train_ids = set()
    val_ids = set()
    test_ids = set()

    train_file = directory / TRAIN_IDS_FILE
    val_file = directory / VAL_IDS_FILE
    test_file = directory / TEST_IDS_FILE

    if train_file.exists():
        with open(train_file, "r") as f:
            train_ids = {line.strip() for line in f if line.strip()}
    if val_file.exists():
        with open(val_file, "r") as f:
            val_ids = {line.strip() for line in f if line.strip()}
    if test_file.exists():
        with open(test_file, "r") as f:
            test_ids = {line.strip() for line in f if line.strip()}

    return train_ids, val_ids, test_ids


def save_ids(directory: Path, train_ids: list[str], val_ids: list[str], test_ids: list[str]):
    """Save IDs to files in the directory."""
    directory.mkdir(parents=True, exist_ok=True)

    with open(directory / TRAIN_IDS_FILE, "w") as f:
        f.write("\n".join(train_ids))
        if train_ids:
            f.write("\n")

    with open(directory / VAL_IDS_FILE, "w") as f:
        f.write("\n".join(val_ids))
        if val_ids:
            f.write("\n")

    with open(directory / TEST_IDS_FILE, "w") as f:
        f.write("\n".join(test_ids))
        if test_ids:
            f.write("\n")


def compute_bin_distribution(
        ids: set[str],
        id_to_bin: dict[str, int],
) -> dict[int, int]:
    """Compute the distribution of IDs across bins."""
    distribution = defaultdict(int)
    for id_ in ids:
        if id_ in id_to_bin:
            distribution[id_to_bin[id_]] += 1
    return distribution


def compute_target_per_bin(total_size: int, num_bins: int) -> list[int]:
    """Compute target count per bin for even distribution."""
    base_count = total_size // num_bins
    remainder = total_size % num_bins

    targets = [base_count] * num_bins
    for i in range(remainder):
        targets[i] += 1

    return targets


def select_from_bins(
        bin_to_ids: dict[int, list[str]],
        targets_per_bin: list[int],
        existing_per_bin: dict[int, int],
        forbidden_ids: set[str],
        split_name: str
) -> list[str]:
    """
    Select IDs from bins to match target distribution.
    
    Args:
        bin_to_ids: Mapping from bin index to list of IDs (shuffled)
        targets_per_bin: Target count per bin
        existing_per_bin: Existing count per bin from previous subset
        forbidden_ids: Set of IDs that cannot be selected (already used by other splits)
        split_name: Name of the split for error messages
        
    Returns:
        List of selected IDs
        
    Raises:
        ValueError: If target distribution is not achievable
    """
    selected = []

    for bin_idx, target in enumerate(targets_per_bin):
        existing = existing_per_bin.get(bin_idx, 0)
        needed = target - existing

        if needed < 0:
            raise ValueError(
                f"Cannot achieve target distribution for {split_name}: "
                f"bin {bin_idx} already has {existing} samples but target is {target}. "
                f"Consider increasing bin_width or adjusting targets."
            )

        bin_ids = bin_to_ids.get(bin_idx, [])
        bin_selected = []
        for id_ in bin_ids:
            if id_ not in forbidden_ids:
                bin_selected.append(id_)
                if len(bin_selected) >= needed:
                    break

        if len(bin_selected) < needed:
            available_count = sum(1 for id_ in bin_ids if id_ not in forbidden_ids)
            raise ValueError(
                f"Cannot achieve target distribution for {split_name}: "
                f"bin {bin_idx} needs {needed} more samples but only {available_count} available. "
                f"Consider adjusting parameters or using a different seed."
            )

        selected.extend(bin_selected)

    return selected


def tokenize_and_bin_dataset(
        config: DataSelectionConfig,
        exclude_ids: set[str]
) -> tuple[dict[str, int], dict[int, list[str]]]:
    """
    Load dataset, shuffle, filter, tokenize texts, and organize by length bins.
    
    Uses datasets.map with batching and multiprocessing for efficiency.
    Shuffles first to ensure consistent ordering regardless of filtered IDs.
    
    Args:
        config: Data selection configuration
        exclude_ids: IDs to exclude (already used)
        
    Returns:
        - id_to_bin: Mapping from ID to bin index
        - bin_to_ids: Mapping from bin index to list of IDs (shuffled)
    """
    logger.info(f"Loading tokenizer: {config.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)

    logger.info(
        f"Loading dataset: {config.dataset_name} (subset: {config.dataset_subset}, split: {config.dataset_split})")
    dataset = load_dataset(config.dataset_name, config.dataset_subset, split=config.dataset_split)
    dataset = add_unique_ids_to_dataset(dataset, existing_id_col=config.id_column, new_id_col=config.id_column)
    logger.info(f"Shuffling dataset with seed {config.seed}...")
    dataset = dataset.shuffle(seed=config.seed)  # .flatten_indices()

    if config.use_only_first_n_samples:
        logger.info(f"Using only first {config.use_only_first_n_samples} samples...")
        dataset = dataset.select(range(min(config.use_only_first_n_samples, len(dataset))))

    if exclude_ids:
        logger.info(f"Filtering out {len(exclude_ids)} existing IDs...")
        dataset = dataset.filter(
            lambda batch: [str(id_) not in exclude_ids for id_ in batch[config.id_column]],
            batched=True,
            batch_size=config.batch_size,
            num_proc=config.num_proc,
            desc="Filtering existing IDs"
        )

    logger.info("Tokenizing samples...")

    def tokenize_batch(batch):
        tokens_list = tokenizer(
            batch[config.text_column],
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False
        )["input_ids"]
        return {"token_length": [len(tokens) for tokens in tokens_list]}

    dataset = dataset.map(
        tokenize_batch,
        batched=True,
        batch_size=config.batch_size,
        num_proc=config.num_proc,
        desc="Tokenizing"
    )

    logger.info(f"Filtering samples by length [{config.min_length}, {config.max_length}]...")
    dataset = dataset.filter(
        lambda batch: [
            config.min_length <= length <= config.max_length
            for length in batch["token_length"]
        ],
        batched=True,
        batch_size=config.batch_size,
        num_proc=config.num_proc,
        desc="Filtering by length"
    )

    logger.info("Binning samples...")
    dataset = dataset.select_columns([config.id_column, "token_length"]).map(
        lambda batch: {
            'bin': [get_bin_index(length, config.min_length, config.max_length, config.bin_width)
                    for length in batch['token_length']]
        },
        remove_columns=["token_length"],
        batched=True,
        batch_size=config.batch_size,
        num_proc=config.num_proc,
        desc="Binning"
    )

    dataset_df = dataset.to_pandas()
    id_to_bin = dict(zip(dataset_df[config.id_column], dataset_df['bin']))
    bin_to_ids = dataset_df.groupby('bin')[config.id_column].apply(list).to_dict()

    logger.info(f"Found {len(id_to_bin)} samples within length range [{config.min_length}, {config.max_length}]")
    for bin_idx in sorted(bin_to_ids.keys()):
        bin_start = config.min_length + bin_idx * config.bin_width
        bin_end = bin_start + config.bin_width
        logger.info(f"  Bin {bin_idx} [{bin_start}-{bin_end}): {len(bin_to_ids[bin_idx])} samples")

    return id_to_bin, bin_to_ids


def select_data(config: DataSelectionConfig):
    """
    Main data selection function.
    
    Selects stratified train/val/test splits based on token length distribution.
    Supports extending existing subsets.
    """
    config_path = config.output_dir / CONFIG_FILE

    if config.output_dir.exists() and config_path.exists():
        raise FileExistsError(f"Output directory already exists with a config file: {config.output_dir}")

    existing_train_ids: set[str] = set()
    existing_val_ids: set[str] = set()
    existing_test_ids: set[str] = set()

    if config.existing_dir is not None:
        if not config.existing_dir.exists():
            raise FileNotFoundError(f"Existing directory does not exist: {config.existing_dir}")
        logger.info(f"Loading existing IDs from: {config.existing_dir}")
        existing_train_ids, existing_val_ids, existing_test_ids = load_existing_ids(config.existing_dir)
        logger.info(
            f"  Existing train: {len(existing_train_ids)}, val: {len(existing_val_ids)}, test: {len(existing_test_ids)}")

    all_existing_ids = existing_train_ids | existing_val_ids | existing_test_ids

    id_to_bin, bin_to_ids = tokenize_and_bin_dataset(config, all_existing_ids)

    num_bins = compute_num_bins(config.min_length, config.max_length, config.bin_width)
    logger.info(f"Number of bins: {num_bins}")

    existing_train_per_bin = compute_bin_distribution(existing_train_ids, id_to_bin)
    existing_val_per_bin = compute_bin_distribution(existing_val_ids, id_to_bin)
    existing_test_per_bin = compute_bin_distribution(existing_test_ids, id_to_bin)

    train_targets = compute_target_per_bin(config.train_size, num_bins)
    val_targets = compute_target_per_bin(config.val_size, num_bins)
    test_targets = compute_target_per_bin(config.test_size, num_bins)

    forbidden_ids: set[str] = set()

    logger.info("Selecting test samples...")
    new_test_ids = select_from_bins(bin_to_ids, test_targets, existing_test_per_bin, forbidden_ids, "test")
    forbidden_ids.update(new_test_ids)

    logger.info("Selecting validation samples...")
    new_val_ids = select_from_bins(bin_to_ids, val_targets, existing_val_per_bin, forbidden_ids, "validation")
    forbidden_ids.update(new_val_ids)

    logger.info("Selecting train samples...")
    new_train_ids = select_from_bins(bin_to_ids, train_targets, existing_train_per_bin, forbidden_ids, "train")

    final_train_ids = sorted(existing_train_ids) + new_train_ids
    final_val_ids = sorted(existing_val_ids) + new_val_ids
    final_test_ids = sorted(existing_test_ids) + new_test_ids

    logger.info(f"Final counts - Train: {len(final_train_ids)}, Val: {len(final_val_ids)}, Test: {len(final_test_ids)}")

    config.output_dir.mkdir(parents=True, exist_ok=True)
    save_ids(config.output_dir, final_train_ids, final_val_ids, final_test_ids)

    with open(config_path, "w") as f:
        pyrallis.dump(config, f)

    logger.info(f"Saved IDs and config to: {config.output_dir}")

    return final_train_ids, final_val_ids, final_test_ids


@pyrallis.wrap()
def main(config: DataSelectionConfig):
    """Main entry point."""
    logger.info("Starting data selection...")

    train_ids, val_ids, test_ids = select_data(config)

    logger.info("Data selection complete!")
    logger.info(f"  Train samples: {len(train_ids)}")
    logger.info(f"  Val samples: {len(val_ids)}")
    logger.info(f"  Test samples: {len(test_ids)}")


if __name__ == "__main__":
    main()
