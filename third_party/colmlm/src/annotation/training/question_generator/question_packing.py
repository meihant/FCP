"""
Question packing for efficient training and evaluation.

Instead of treating each fact-question pair as a separate sample (which duplicates
the document prefix computation), this module packs multiple questions from the same
document into a single sample:

    [X] [Y_1 padded] [Y_2 padded] ... [Y_n padded]

Where X = document prefix, Y_i = prompt_i + question_i for fact i.

Attention constraints (all still causal):
- X → X: causal
- Y_i → X: fully allowed
- Y_i → Y_i: causal within block
- Y_i → Y_j (i ≠ j): blocked

Position IDs are reset for each Y block so that all blocks share
positions prefix_len..prefix_len+max_y-1, ensuring permutation invariance.

Uses FlexAttention for efficient block-isolated attention masks.
"""

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
from torch.nn.attention.flex_attention import create_block_mask as _create_block_mask
from tqdm import tqdm
from transformers import AttentionInterface
from transformers.integrations.flex_attention import flex_attention_forward

# Compile create_block_mask once (mirrors HF's WrappedFlexAttention singleton
# pattern for the flex_attention kernel itself).
_compiled_create_block_mask = torch.compile(_create_block_mask)


# ---------------------------------------------------------------------------
# Position IDs builder (permutation-invariant over Y blocks)
# ---------------------------------------------------------------------------

def build_position_ids(
        prefix_len: int,
        total_len: int,
        y_block_size: int,
        device: torch.device,
) -> torch.Tensor:
    """Build position IDs with Y-block position reuse for permutation invariance.

    X tokens get positions 0..prefix_len-1.
    Each Y block gets positions prefix_len..prefix_len+y_block_size-1,
    so all Y blocks share the same position range.

    Args:
        prefix_len: Length of the X (document prefix) region.
        total_len: Total sequence length (prefix + all Y blocks).
        y_block_size: Fixed size of each Y block (padded).
        device: Device to place the tensor on.

    Returns:
        Position IDs tensor of shape (total_len,).
    """
    pos = torch.empty(total_len, dtype=torch.long, device=device)
    pos[:prefix_len] = torch.arange(prefix_len, device=device)

    y_len = total_len - prefix_len
    if y_len > 0:
        within_block = torch.arange(y_len, device=device) % y_block_size
        pos[prefix_len:] = prefix_len + within_block

    return pos


# ---------------------------------------------------------------------------
# FlexAttention backend: block-isolated Y attention
# ---------------------------------------------------------------------------

def _x_shared_y_block_flex_attention(
        module: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        prefix_lengths: Optional[torch.Tensor] = None,
        y_block_sizes: Optional[torch.Tensor] = None,
        **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """FlexAttention backend with block-isolated Y attention.

    Enforces:
      - X → X: causal
      - Y_i → X: fully allowed
      - Y_i → Y_i: causal within block
      - Y_i → Y_j (i ≠ j): blocked
      - Padding positions: blocked via packed_attention_mask kwarg

    Note: The model's masking pipeline transforms the original ``attention_mask``
    into a ``BlockMask`` before it reaches the attention backend, so the raw 2D
    padding mask must be passed separately as ``packed_attention_mask`` in kwargs.

    Args:
        module: The attention module.
        query: Query tensor (B, H, Q, D).
        key: Key tensor (B, H_kv, K, D).
        value: Value tensor (B, H_kv, K, D).
        attention_mask: Mask from the model (BlockMask or 4D tensor). Ignored in packed path.
        prefix_lengths: (B,) tensor of prefix lengths per sample.
        y_block_sizes: (B,) tensor of per-sample Y block sizes.
        **kwargs: Must include ``packed_attention_mask`` (B, KV_LEN) with 1=real, 0=pad.

    Returns:
        Tuple of (attn_output, attn_weights).
    """
    if prefix_lengths is None or y_block_sizes is None:
        raise ValueError(
            "prefix_lengths and y_block_sizes must be provided when using the "
            "x_shared_y_block attention backend. Pass them as kwargs to model.forward()."
        )

    B = query.shape[0]
    Q_LEN = query.shape[2]
    KV_LEN = key.shape[2]
    device = query.device

    # When KV cache is used, Q_LEN < KV_LEN.
    # q_idx is in [0, Q_LEN), kv_idx is in [0, KV_LEN).
    # To get absolute positions: abs_q = q_idx + cache_offset, abs_kv = kv_idx.
    cache_offset = KV_LEN - Q_LEN

    # The model's masking pipeline transforms attention_mask into a BlockMask
    # before it reaches us, so we read the raw 2D padding mask from a separate kwarg.
    packed_attn_mask = kwargs.pop("packed_attention_mask", None)
    if packed_attn_mask is not None:
        pad_mask = packed_attn_mask.to(device=device, dtype=torch.bool)
    else:
        pad_mask = None

    # Move to device
    prefix_lengths = prefix_lengths.to(device=device)
    y_block_sizes = y_block_sizes.to(device=device)

    def mask_mod(b, h, q_idx, kv_idx):
        p = prefix_lengths[b]
        y_bs = y_block_sizes[b]

        # Convert to absolute positions in the full (virtual) sequence
        abs_q = q_idx + cache_offset
        abs_kv = kv_idx

        q_in_x = abs_q < p
        kv_in_x = abs_kv < p

        # X → X: causal (kv_idx <= q_idx)
        xx_ok = abs_kv <= abs_q

        # Y → Y: same block + causal within block
        q_off = abs_q - p
        kv_off = abs_kv - p
        same_block = (q_off // y_bs) == (kv_off // y_bs)
        yy_ok = same_block & (kv_off <= q_off)

        # Combine region rules (X→Y is always blocked, so omitted):
        #   X→X: causal | Y→X: allowed | Y→Y: block-isolated causal
        result = (
                (q_in_x & kv_in_x & xx_ok) |
                (~q_in_x & kv_in_x) |
                (~q_in_x & ~kv_in_x & yy_ok)
        )

        # Apply padding mask (block padded keys and padded queries)
        if pad_mask is not None:
            result = result & pad_mask[b, abs_kv] & pad_mask[b, abs_q]

        return result

    block_mask = _compiled_create_block_mask(
        mask_mod=mask_mod,
        B=B,
        H=None,
        Q_LEN=Q_LEN,
        KV_LEN=KV_LEN,
        device=device,
    )

    return flex_attention_forward(
        module=module,
        query=query,
        key=key,
        value=value,
        attention_mask=block_mask,
        **kwargs,
    )


# Register the custom attention backend
PACKED_ATTN_IMPLEMENTATION = "x_shared_y_block_flex"
AttentionInterface.register(PACKED_ATTN_IMPLEMENTATION, _x_shared_y_block_flex_attention)


# ---------------------------------------------------------------------------
# Packed Dataset: groups questions by document and packs into Y blocks
# ---------------------------------------------------------------------------

class PackedQGDataset(torch.utils.data.Dataset):
    """Dataset that packs multiple questions from the same document into single samples.

    For a document with N questions and max_y_blocks_per_sample=K, produces
    ceil(N/K) packed samples. Questions are shuffled before packing.

    Each sample yields:
        - prefix_ids: document prefix token IDs (X)
        - y_blocks: list of (suffix_ids, completion_start_offset) tuples
        - doc_idx: index into the underlying PreTokenizedQGDataset's docs_dataset
    """

    def __init__(
            self,
            qg_dataset: "PreTokenizedQGDataset",
            max_seq_length: int,
            shuffle_seed: int = 42,
    ):
        from annotation.training.question_generator.train import PreTokenizedQGDataset
        self.qg_dataset: PreTokenizedQGDataset = qg_dataset
        self.max_seq_length = max_seq_length

        # 1. Group sample indices by document via pandas groupby
        df = qg_dataset.samples_dataset.select_columns(["doc_idx", "suffix_len"]).to_pandas()
        df["sample_idx"] = np.arange(len(df))
        df_grouped_by_doc_idx = df.groupby("doc_idx")
        doc_to_samples: dict[int, list[int]] = (
            df_grouped_by_doc_idx["sample_idx"].agg(list).to_dict()
        )
        doc_to_max_suffix_len: dict[int, int] = (
            df_grouped_by_doc_idx["suffix_len"].agg('max').to_dict()
        )

        # Shuffle questions within each document and pack into groups
        rng = random.Random(shuffle_seed)
        # (doc_idx, [sample_indices], y_block_size)
        self.packed_specs: list[tuple[int, list[int], int]] = []

        for doc_idx in tqdm(sorted(doc_to_samples.keys()), desc="Packing documents"):
            sample_indices = doc_to_samples[doc_idx]
            rng.shuffle(sample_indices)

            if not sample_indices:
                continue

            prefix_len = len(qg_dataset.get_prefix_ids(doc_idx))
            doc_y_block_size = doc_to_max_suffix_len[doc_idx]

            # How many Y blocks fit in the remaining context budget?
            remaining = max_seq_length - prefix_len
            if remaining < doc_y_block_size:
                # Can't fit even one question — skip this document
                continue

            max_y_blocks = remaining // doc_y_block_size

            # Pack into groups of max_y_blocks
            for i in range(0, len(sample_indices), max_y_blocks):
                chunk = sample_indices[i:i + max_y_blocks]
                if chunk:
                    self.packed_specs.append((doc_idx, chunk, doc_y_block_size))

    def __len__(self) -> int:
        return len(self.packed_specs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Return a packed sample with prefix + padded Y blocks.

        Returns dict with:
            - input_ids: list[int] — [prefix] + [Y_1 padded] + ... + [Y_n padded]
            - completion_mask: list[bool] — True only for question tokens
            - position_ids: list[int] — position IDs with Y-block reuse
            - prefix_length: int — length of the prefix region
            - y_block_size: int — per-document Y block size
        """
        doc_idx, sample_indices, y_block_size = self.packed_specs[idx]

        prefix_ids = self.qg_dataset.get_prefix_ids(doc_idx)
        prefix_len = len(prefix_ids)

        # Build Y blocks, each padded to y_block_size
        all_y_ids: List[int] = []
        all_y_completion_mask: List[bool] = []
        pad_id = self.qg_dataset.eos_id or 0

        for si in sample_indices:
            suffix_ids, completion_start_offset = self.qg_dataset.get_suffix_ids(si)
            suffix_len = len(suffix_ids)
            pad_len = y_block_size - suffix_len

            # Token IDs for this Y block
            all_y_ids.extend(suffix_ids)
            all_y_ids.extend([pad_id] * pad_len)

            # Completion mask: True only for question/completion tokens, not prompt or padding
            block_mask = [False] * completion_start_offset + [True] * (suffix_len - completion_start_offset)
            block_mask.extend([False] * pad_len)
            all_y_completion_mask.extend(block_mask)

        input_ids = prefix_ids + all_y_ids
        completion_mask = [False] * prefix_len + all_y_completion_mask

        total_len = len(input_ids)
        position_ids = build_position_ids(
            prefix_len, total_len, y_block_size, device=torch.device("cpu")
        ).tolist()

        return {
            "input_ids": input_ids,
            "completion_mask": completion_mask,
            "position_ids": position_ids,
            "prefix_length": prefix_len,
            "y_block_size": y_block_size,
        }

    def as_hf_iterable_dataset(
            self,
            num_shards: int = 128,
            seed: int = 42,
            shuffle: bool = True,
            split=None,
            world_size: int = 1,
    ):
        """Return a HuggingFace IterableDataset for use with SFTTrainer.

        Args:
            world_size: Number of distributed processes. Used to ensure shards are
                balanced across ranks so that every process yields the same number
                of items (prevents multi-GPU eval hangs).
        """
        import numpy as np
        from datasets import IterableDataset, Split

        if split is None:
            split = Split.TRAIN

        num_samples = len(self)
        rng = np.random.default_rng(seed)
        all_indices = rng.permutation(num_samples) if shuffle else np.arange(num_samples)

        # Ensure num_shards is divisible by world_size so each rank gets the
        # same number of shards, and trim indices so every shard has equal size.
        # This prevents multi-GPU hangs caused by uneven iteration counts.
        effective_shards = max((min(num_shards, num_samples) // world_size) * world_size, world_size)
        items_per_shard = num_samples // effective_shards
        usable = items_per_shard * effective_shards
        all_indices = all_indices[:usable]

        shard_indices = [all_indices[i * items_per_shard:(i + 1) * items_per_shard].tolist()
                         for i in range(effective_shards)]

        def gen(shards: list[list[int]]):
            for shard in shards:
                for idx in shard:
                    yield self[idx]

        dataset = IterableDataset.from_generator(
            gen,
            gen_kwargs={"shards": shard_indices},
            split=split,
        )
        return dataset, usable


# ---------------------------------------------------------------------------
# Packed Collator: handles batching of packed samples
# ---------------------------------------------------------------------------

@dataclass
class PackedQGCollator:
    """Collator for packed question generator samples.

    Creates batched tensors with proper padding, attention masks, position IDs,
    and labels for packed training. Also passes prefix_lengths and y_block_size
    to the model forward for use by the FlexAttention backend.
    """
    pad_token_id: int
    pad_to_multiple_of: Optional[int] = None

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        batch_size = len(features)
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of is not None:
            max_len = ((max_len + self.pad_to_multiple_of - 1) // self.pad_to_multiple_of) * self.pad_to_multiple_of

        input_ids = torch.full((batch_size, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        completion_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
        position_ids = torch.zeros((batch_size, max_len), dtype=torch.long)
        prefix_lengths = torch.zeros(batch_size, dtype=torch.long)
        y_block_sizes = torch.zeros(batch_size, dtype=torch.long)

        for i, f in enumerate(features):
            seq_len = len(f["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(f["input_ids"], dtype=torch.long)
            completion_mask[i, :seq_len] = torch.tensor(f["completion_mask"], dtype=torch.bool)
            position_ids[i, :seq_len] = torch.tensor(f["position_ids"], dtype=torch.long)
            prefix_lengths[i] = f["prefix_length"]
            y_block_sizes[i] = f["y_block_size"]

            # Attention mask: 1 for prefix (all real), then per-token in Y region
            pl = f["prefix_length"]
            attention_mask[i, :pl] = 1
            # In the Y region, mark real tokens as 1 and padding as 0.
            # Real tokens are those that are not pad_token_id within each Y block.
            for pos in range(pl, seq_len):
                if f["input_ids"][pos] != self.pad_token_id:
                    attention_mask[i, pos] = 1

            # Fill position_ids for batch padding region
            # These positions won't be attended to, but need valid values
            if seq_len < max_len:
                position_ids[i, seq_len:] = 0

        # Labels: same shape as input_ids; the model handles the shift internally
        # (logits[:, :-1] vs labels[:, 1:])
        labels = input_ids.clone()
        labels[~completion_mask] = -100
        labels[input_ids == self.pad_token_id] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "labels": labels,
            "prefix_lengths": prefix_lengths,
            "y_block_sizes": y_block_sizes,
            "packed_attention_mask": attention_mask,
        }
