"""Build a retrieval index from a background corpus for dynamic perplexity evaluation.

Supports two modes (determined by which sub-config is set):
- asker:              Extracts questions and fact spans from annotations, encodes
                      questions with a sentence-transformer, and builds an
                      AskerIndex.
- retriever:          Loads a trained LMLM-retriever model, runs a forward pass on
                      the annotated dataset to extract <FACT> hidden states, and
                      builds a RetrieverIndex (context-keyed).

Usage:
    uv run python -m lmlm.index.build_index --config_path path/to/config.yaml
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import pyrallis
import torch
from loguru import logger

from annotation.training.dataset_utils import load_generative_dataset
from common import register_pyrallis_encoders
from lmlm.index.asker_index import AskerIndex
from lmlm.index.core import IndexBuildSettings, IndexType
from lmlm.index.embed import (
    extract_asker_embeddings,
    extract_retriever_embeddings,
)
from lmlm.index.retriever_index import RetrieverIndex, RetrieverIndexEntry
from lmlm.colmlm.checkpoint import RetrieverCheckpoint, load_retriever_checkpoint
from lmlm.colmlm.config import ModelConfig, ModelingConfig

register_pyrallis_encoders()
pyrallis.encode.register(IndexType, lambda x: x.name)


# ---------------------------------------------------------------------------
# Sub-configs
# ---------------------------------------------------------------------------

@dataclass
class AskerBuildConfig:
    """Asker-specific settings for index building."""
    encoder_model_name: str
    encoder_device: Optional[str] = None
    encoder_batch_size: int = 256
    encoder_model_kwargs: dict[str, str] = field(default_factory=dict)
    encoder_config_kwargs: dict[str, str] = field(default_factory=dict)
    encoder_truncate_dim: Optional[int] = None
    """Passed to SentenceTransformer as ``truncate_dim`` for matryoshka
    sub-dimension selection."""


@dataclass
class RetrieverBuildConfig:
    """Retriever (context-keyed) settings for index building."""
    model_path: str
    torch_dtype: str = "bfloat16"
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = "flash_attention_2"
    max_seq_length: int = 2048
    device: str = "cuda"
    batch_size: int = 32


@dataclass
class IndexBuildConfig:
    """Top-level config. Exactly one of ``asker`` / ``retriever`` must be set."""
    dataset_path: Path
    output_path: Path
    annotated_text_column: str = "annotated_text"
    num_workers: int = 4

    index: IndexBuildSettings = field(default_factory=IndexBuildSettings)

    asker: Optional[AskerBuildConfig] = None
    retriever: Optional[RetrieverBuildConfig] = None

    def __post_init__(self):
        num_set = sum(x is not None for x in [self.asker, self.retriever])
        if num_set != 1:
            raise ValueError(
                f"Exactly one of asker or retriever must be set (got {num_set})."
            )


def _build_asker_index(config: IndexBuildConfig) -> None:
    """Build an AskerIndex from annotated dataset questions and fact spans."""
    asker = config.asker

    logger.info(f"Loading dataset from {config.dataset_path}")
    df = load_generative_dataset(config.dataset_path)
    logger.info(f"Loaded {len(df)} samples")

    ids = df["id"].astype(str).tolist() if "id" in df.columns else [str(i) for i in df.index]
    texts = df[config.annotated_text_column].tolist()

    # Load encoder once and reuse for both extraction and index
    from lmlm.sentence_transformer_utils import load_sentence_transformer
    logger.info(f"Loading sentence-transformer: {asker.encoder_model_name}")
    encoder = load_sentence_transformer(
        asker.encoder_model_name,
        device=asker.encoder_device,
        model_kwargs=asker.encoder_model_kwargs,
        config_kwargs=asker.encoder_config_kwargs,
        truncate_dim=asker.encoder_truncate_dim,
    )

    vectors, all_entries = extract_asker_embeddings(
        sample_ids=ids,
        annotated_texts=texts,
        encoder=encoder,
        encoder_batch_size=asker.encoder_batch_size,
        num_workers=config.num_workers,
    )

    if not all_entries:
        logger.warning("No entries to index!")
        return

    # Build index with pre-computed vectors
    dim = vectors.shape[1]
    index_config = config.index.to_index_config(dim)

    index = AskerIndex.create(
        encoder_model_name=asker.encoder_model_name,
        index_config=index_config,
        encoder=encoder,
        model_kwargs=asker.encoder_model_kwargs,
        config_kwargs=asker.encoder_config_kwargs,
        truncate_dim=asker.encoder_truncate_dim,
    )
    index.build(all_entries, vectors=vectors)
    logger.info(f"Index built with {index.size} entries (dim={index.dim})")

    # Save
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(config.output_path)
    logger.info(f"Index saved to {config.output_path}")


# ---------------------------------------------------------------------------
# Retriever index building
# ---------------------------------------------------------------------------

def _load_or_build_modeling_config(
        model_path: str,
) -> ModelingConfig:
    """Load ``modeling_config.yaml`` from ``model_path`` or synthesize a minimal one.

    Synthesized fallback matches the checkpoint's tokenizer/finetune path so the
    resulting ``RetrieverIndex`` can be reloaded without the original modeling
    config on disk.
    """
    modeling_config_path = Path(model_path) / "modeling_config.yaml"
    if modeling_config_path.exists():
        with open(modeling_config_path, "r") as f:
            return pyrallis.load(ModelingConfig, f)

    return ModelingConfig(
        model=ModelConfig(
            tokenizer_name_or_path=model_path,
            finetune_checkpoint=model_path,
        ),
    )


_DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def _load_retriever_ckpt_and_dataset(
        config: IndexBuildConfig,
        sub_cfg: RetrieverBuildConfig,
) -> tuple[RetrieverCheckpoint, list[str], list[str]]:
    """Load the retriever checkpoint and annotated dataset shared by the
    retriever index builder."""
    device = torch.device(sub_cfg.device if torch.cuda.is_available() else "cpu")

    logger.info(f"Loading retriever checkpoint from {sub_cfg.model_path}")
    ckpt = load_retriever_checkpoint(
        checkpoint_path=sub_cfg.model_path,
        torch_dtype=_DTYPE_MAP[sub_cfg.torch_dtype],
        trust_remote_code=sub_cfg.trust_remote_code,
        attn_implementation=sub_cfg.attn_implementation,
        device=device,
    )
    logger.info(f"Model loaded. Parameters: {ckpt.model.num_parameters():,}")

    logger.info(f"Loading dataset from {config.dataset_path}")
    df = load_generative_dataset(config.dataset_path)
    logger.info(f"Loaded {len(df)} samples")

    ids = df["id"].astype(str).tolist() if "id" in df.columns else [str(i) for i in df.index]
    raw_texts = df[config.annotated_text_column].tolist()

    return ckpt, ids, raw_texts


def _finalize_retriever_index(
        entries: list[RetrieverIndexEntry],
        config: IndexBuildConfig,
        model_path: str,
) -> None:
    """Build and save a RetrieverIndex from extracted entries."""
    dim = entries[0].vector.shape[0]
    index_config = config.index.to_index_config(dim)

    modeling_config = _load_or_build_modeling_config(model_path=model_path)

    index = RetrieverIndex.create(
        modeling_config=modeling_config,
        checkpoint_path=model_path,
        index_config=index_config,
    )
    index.build(entries)
    logger.info(f"Index built with {index.size} entries (dim={index.dim})")

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    index.save(config.output_path)
    logger.info(f"Index saved to {config.output_path}")


def _build_retriever_index(config: IndexBuildConfig) -> None:
    """Build a context-keyed RetrieverIndex by running the LMLM-retriever model on the dataset."""
    ret = config.retriever
    ckpt, ids, raw_texts = _load_retriever_ckpt_and_dataset(config, ret)

    entries = extract_retriever_embeddings(
        sample_ids=ids,
        annotated_texts=raw_texts,
        ckpt=ckpt,
        max_seq_length=ret.max_seq_length,
        batch_size=ret.batch_size,
        num_workers=config.num_workers,
    )
    if not entries:
        logger.warning("No entries to index!")
        return

    _finalize_retriever_index(
        entries=entries,
        config=config,
        model_path=ret.model_path,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

@pyrallis.wrap()
def main(config: IndexBuildConfig) -> None:
    if config.asker is not None:
        logger.info("Building AskerIndex")
        _build_asker_index(config)
    else:
        logger.info("Building RetrieverIndex (context-keyed)")
        _build_retriever_index(config)


if __name__ == "__main__":
    main()
