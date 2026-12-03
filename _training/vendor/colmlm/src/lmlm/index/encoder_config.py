"""Asker-side sentence-transformer encoder spec.

Shared by the large-scale embedding workers (build time) and downstream
consumers that need to encode questions against a built index (e.g.
``lmlm.eval.vllm_asker_generate``).  Placed here -- in ``lmlm.index`` --
so eval code does not have to reach into ``large_scale_index.embedding_workers``.

Persisted with the built index as ``ENCODER_CONFIG_FILENAME`` via
``pyrallis.dump`` / ``pyrallis.load``.
"""

from dataclasses import dataclass, field
from typing import Optional


# Filename used to persist this config alongside a built index, so the
# loader can recover the encoder spec without it being re-specified.
ENCODER_CONFIG_FILENAME = "asker_encoder.yaml"


@dataclass(kw_only=True)
class AskerEmbeddingConfig:
    """Asker-specific settings: encode questions with a sentence-transformer."""
    encoder_model_name: str
    encoder_device: Optional[str] = None
    encoder_batch_size: int = 256
    encoder_model_kwargs: dict[str, str] = field(default_factory=dict)
    encoder_config_kwargs: dict[str, str] = field(default_factory=dict)
    encoder_truncate_dim: Optional[int] = None
    """Passed to SentenceTransformer as ``truncate_dim`` for matryoshka
    sub-dimension selection."""
