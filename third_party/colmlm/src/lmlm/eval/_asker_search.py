"""Shared helper for question-by-text search across SearchableIndex types.

When the index is an ``AskerIndex``, its built-in sentence-transformer is
used to encode questions. For any other ``SearchableIndex`` (e.g.
``LargeScaleIndex``), an external sentence-transformer is loaded from
either an explicit encoder spec or the spec persisted alongside the index
(``asker_encoder.yaml``).
"""

import dataclasses
import time
from typing import Callable, Optional

from loguru import logger

from lmlm.index.asker_index import AskerIndex
from lmlm.index.core import SearchResult
from lmlm.index.encoder_config import AskerEmbeddingConfig
from lmlm.index.searchable import SearchableIndex
from lmlm.sentence_transformer_utils import load_sentence_transformer


SearchQuestionFn = Callable[[str, int, Optional[float]], list[SearchResult]]


def resolve_encoder_config(
        index: SearchableIndex,
        explicit: Optional[AskerEmbeddingConfig],
        encoder_device: Optional[str],
) -> AskerEmbeddingConfig:
    """Pick the encoder spec to use for a non-``AskerIndex``.

    Precedence: explicit config > encoder spec persisted with the index.
    Raises ``ValueError`` if neither is available.
    """
    if explicit is not None:
        return explicit

    persisted = getattr(index, "encoder_config", None)
    if persisted is not None:
        if encoder_device is not None:
            persisted = dataclasses.replace(persisted, encoder_device=encoder_device)
        logger.info(
            f"Using encoder spec persisted with the index "
            f"(model={persisted.encoder_model_name})"
        )
        return persisted

    raise ValueError(
        f"Index type {type(index).__name__} does not include a built-in "
        f"encoder, and no encoder spec was found alongside the index. "
        f"Set ``encoder.encoder_model_name`` in the config."
    )


def build_search_question_fn(
        index: SearchableIndex,
        encoder_config: Optional[AskerEmbeddingConfig],
        encoder_device: Optional[str],
) -> SearchQuestionFn:
    """Return a ``(question, top_k, threshold) -> [SearchResult]`` callable.

    For an ``AskerIndex``, dispatches to its built-in question encoder.
    For any other ``SearchableIndex`` (e.g. ``LargeScaleIndex``), uses
    *encoder_config* (when provided) or the encoder spec persisted with the
    index, loading a sentence-transformer to embed the question before
    searching.
    """
    if isinstance(index, AskerIndex):
        def search(question: str, top_k: int, threshold: Optional[float]):
            # Efficiency instrumentation: the built-in encoder bundles encode +
            # search, so the split is not separable here — attribute all to search.
            t0 = time.perf_counter()
            out = index.search_by_question(
                question, top_k=top_k, similarity_threshold=threshold,
            )
            search.last_encode_s = 0.0
            search.last_search_s = time.perf_counter() - t0
            return out
        search.last_encode_s = 0.0
        search.last_search_s = 0.0
        return search

    resolved = resolve_encoder_config(index, encoder_config, encoder_device)

    encoder = load_sentence_transformer(
        resolved.encoder_model_name,
        device=resolved.encoder_device,
        model_kwargs=resolved.encoder_model_kwargs,
        config_kwargs=resolved.encoder_config_kwargs,
        truncate_dim=resolved.encoder_truncate_dim,
    )
    logger.info(
        f"Loaded sentence-transformer encoder '{resolved.encoder_model_name}' "
        f"on device={resolved.encoder_device}"
    )

    def search(question: str, top_k: int, threshold: Optional[float]):
        # ``DenseIndex`` handles L2 normalization internally when its
        # config has ``normalize=True``; encode without normalizing here.
        # Efficiency instrumentation: time the encode (external sentence-
        # transformer) and the faiss search separately (see .last_*_s below).
        t0 = time.perf_counter()
        vector = encoder.encode(
            [question], show_progress_bar=False, normalize_embeddings=False,
        )[0]
        t1 = time.perf_counter()
        results = index.search(
            vector, top_k=top_k, similarity_threshold=threshold,
        )
        search.last_encode_s = t1 - t0
        search.last_search_s = time.perf_counter() - t1
        return results[0]

    search.last_encode_s = 0.0
    search.last_search_s = 0.0
    return search
