"""LMLM-asker retrieval index.

Wraps the core DenseIndex with a sentence-transformer encoder for encoding
questions into query vectors. The index stores fact spans as text values
and their associated questions as text keys.

Usage:
    # Build index
    encoder_model = "sentence-transformers/all-MiniLM-L6-v2"
    index = AskerIndex.build_from_entries(entries, encoder_model=encoder_model)

    # Search with a generated question
    results = index.search_by_question("When was Stefan Gierowski born?", top_k=5)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from lmlm.index.core import DenseIndex, IndexConfig, IndexEntry, SearchResult
from lmlm.index.searchable import SearchableIndex
from lmlm.sentence_transformer_utils import load_sentence_transformer


@dataclass
class AskerIndexEntry:
    """An entry for the LMLM-asker index.

    The text_value is the fact span (answer), and the text_key is the question.
    The vector is computed from the question using the sentence-transformer encoder.
    """
    id: str
    question: str
    fact_span: str
    metadata: dict[str, Any] = field(default_factory=dict)


class AskerIndex(SearchableIndex):
    """LMLM-asker retrieval index with built-in question encoding.

    Combines a DenseIndex with a sentence-transformer encoder so that
    queries can be posed as natural-language questions. The encoder model
    name is persisted alongside the index for reproducibility.
    """

    def __init__(
            self,
            dense_index: DenseIndex,
            encoder_model_name: str,
            encoder: SentenceTransformer,
            model_kwargs: Optional[dict[str, str]] = None,
            config_kwargs: Optional[dict[str, str]] = None,
            truncate_dim: Optional[int] = None,
    ):
        self._index = dense_index
        self.encoder_model_name = encoder_model_name
        self._encoder = encoder
        self._model_kwargs: dict[str, str] = model_kwargs or {}
        self._config_kwargs: dict[str, str] = config_kwargs or {}
        self._truncate_dim: Optional[int] = truncate_dim

    @classmethod
    def create(
            cls,
            encoder_model_name: str,
            index_config: Optional[IndexConfig] = None,
            encoder_device: Optional[str] = None,
            encoder: Optional[SentenceTransformer] = None,
            model_kwargs: Optional[dict[str, str]] = None,
            config_kwargs: Optional[dict[str, str]] = None,
            truncate_dim: Optional[int] = None,
    ) -> "AskerIndex":
        """Create a new empty AskerIndex.

        If index_config is not provided, a default Flat index is created with
        the encoder's output dimension.

        Args:
            encoder_model_name: HuggingFace sentence-transformer model name or path.
            index_config: Optional custom index configuration.
            encoder_device: Device for the encoder (e.g. "cuda:0"). None = auto.
            encoder: Optional pre-loaded SentenceTransformer. If None, one is loaded
                from encoder_model_name using load_sentence_transformer.
            model_kwargs: Extra model-loading kwargs (e.g. {"dtype": "bfloat16"}).
                Stored in metadata so they are restored on load.
            config_kwargs: Extra model-config kwargs (e.g. {"_attn_implementation": "flash_attention_2"}).
                Stored in metadata so they are restored on load.
            truncate_dim: Passed to :func:`load_sentence_transformer` for matryoshka
                sub-dimension selection.  Stored in metadata for reproducibility.
        """
        if encoder is None:
            encoder = load_sentence_transformer(
                encoder_model_name,
                device=encoder_device,
                model_kwargs=model_kwargs,
                config_kwargs=config_kwargs,
                truncate_dim=truncate_dim,
            )
        dim = encoder.get_sentence_embedding_dimension()

        if index_config is None:
            index_config = IndexConfig(dim=dim)
        elif index_config.dim != dim:
            raise ValueError(
                f"index_config.dim={index_config.dim} does not match "
                f"encoder output dim={dim}"
            )

        dense_index = DenseIndex(index_config)
        return cls(
            dense_index, encoder_model_name, encoder,
            model_kwargs=model_kwargs, config_kwargs=config_kwargs,
            truncate_dim=truncate_dim,
        )

    def _encode_questions(self, questions: list[str], batch_size: int = 256) -> np.ndarray:
        """Encode questions into vectors using the sentence-transformer."""
        return self._encoder.encode(
            questions,
            batch_size=batch_size,
            show_progress_bar=len(questions) > 1000,
            normalize_embeddings=False,  # DenseIndex handles normalization
        )

    def add(self, entries: list[AskerIndexEntry], batch_size: int = 256) -> None:
        """Encode questions and add entries to the index.

        Args:
            entries: Entries to add (questions will be encoded automatically).
            batch_size: Batch size for sentence-transformer encoding.
        """
        if not entries:
            return

        questions = [e.question for e in entries]
        vectors = self._encode_questions(questions, batch_size=batch_size)

        index_entries = [
            IndexEntry(
                id=e.id,
                vector=vectors[i],
                text_value=e.fact_span,
                text_key=e.question,
                metadata=e.metadata,
            )
            for i, e in enumerate(entries)
        ]
        self._index.add(index_entries)

    def build(
            self,
            entries: list[AskerIndexEntry],
            batch_size: int = 256,
            train_vectors: Optional[np.ndarray] = None,
            vectors: Optional[np.ndarray] = None,
    ) -> None:
        """Build the index from a full set of entries.

        Args:
            entries: All entries to index.
            batch_size: Batch size for encoding.
            train_vectors: Optional training vectors for IVF (otherwise uses entry vectors).
            vectors: Optional pre-computed question vectors. If None, questions
                are encoded using the built-in sentence-transformer.
        """
        if not entries:
            return

        if vectors is None:
            questions = [e.question for e in entries]
            vectors = self._encode_questions(questions, batch_size=batch_size)

        index_entries = [
            IndexEntry(
                id=e.id,
                vector=vectors[i],
                text_value=e.fact_span,
                text_key=e.question,
                metadata=e.metadata,
            )
            for i, e in enumerate(entries)
        ]
        self._index.build(index_entries, train_vectors=train_vectors)

    def search_by_question(
            self,
            question: str,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search by encoding a question string.

        Args:
            question: Natural language question to search with.
            top_k: Number of results.
            similarity_threshold: Minimum similarity score.

        Returns:
            List of SearchResult objects.
        """
        vector = self._encode_questions([question])[0]
        results = self._index.search(
            vector,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        return results[0]

    def search_by_questions(
            self,
            questions: list[str],
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        """Batch search by encoding multiple question strings in one pass.

        Args:
            questions: Natural language questions to search with.
            top_k: Number of results per query.
            similarity_threshold: Minimum similarity score.

        Returns:
            List of lists of SearchResult, one per question.
        """
        if not questions:
            return []
        vectors = self._encode_questions(questions)
        return self._index.search(
            vectors,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    def search(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[list[SearchResult]]:
        """Search using pre-computed query vectors.

        Conforms to the ``SearchableIndex`` protocol.

        Args:
            query_vectors: Query vectors, shape [N, dim] or [dim].
            top_k: Number of results per query.
            similarity_threshold: Minimum similarity score.

        Returns:
            List of lists of SearchResult, one per query.
        """
        return self._index.search(
            query_vectors,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

    def search_by_vector(
            self,
            query_vector: np.ndarray,
            top_k: int = 10,
            similarity_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """Search using a pre-computed query vector.

        Args:
            query_vector: Query vector, shape [dim].
            top_k: Number of results.
            similarity_threshold: Minimum similarity score.

        Returns:
            List of SearchResult objects.
        """
        results = self._index.search(
            query_vector,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        return results[0]

    def encode_query(self, question: str) -> np.ndarray:
        """Encode a single question into a query vector.

        Args:
            question: The question text.

        Returns:
            Vector of shape [dim].
        """
        return self._encode_questions([question])[0]

    @property
    def size(self) -> int:
        return self._index.size

    @property
    def total_vectors(self) -> int:
        return self._index.total_vectors

    @property
    def dim(self) -> int:
        return self._index.dim

    def search_vectors(
            self,
            query_vectors: np.ndarray,
            top_k: int = 10,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Search and return raw FAISS scores and integer IDs.

        Args:
            query_vectors: Pre-computed query vectors, shape [N, dim] or [dim].
            top_k: Number of results per query.

        Returns:
            Tuple of (scores, indices) arrays, each shape [N, top_k].
        """
        return self._index.search_vectors(query_vectors, top_k)

    def save(self, path: Path) -> None:
        """Save the index and encoder metadata to disk."""
        path = Path(path)
        self._index.save(path)

        asker_meta = {
            "encoder_model_name": self.encoder_model_name,
            "model_kwargs": self._model_kwargs,
            "config_kwargs": self._config_kwargs,
            "truncate_dim": self._truncate_dim,
        }
        with open(path / "asker_metadata.json", "w") as f:
            json.dump(asker_meta, f)

        logger.info(f"Saved AskerIndex to {path}")

    @classmethod
    def load(
            cls,
            path: Path,
            encoder_device: Optional[str] = None,
            use_gpu: bool = False,
            gpu_ids: Optional[list[int]] = None,
    ) -> "AskerIndex":
        """Load an AskerIndex from disk.

        Args:
            path: Directory containing saved index files.
            encoder_device: Device for the sentence-transformer encoder.
            use_gpu: Whether to place FAISS index on GPU.
            gpu_ids: Specific GPU IDs for FAISS.
        """
        path = Path(path)

        with open(path / "asker_metadata.json", "r") as f:
            asker_meta = json.load(f)

        encoder_model_name = asker_meta["encoder_model_name"]
        model_kwargs = asker_meta.get("model_kwargs", {})
        config_kwargs = asker_meta.get("config_kwargs", {})
        truncate_dim = asker_meta.get("truncate_dim", None)

        encoder = load_sentence_transformer(
            encoder_model_name,
            device=encoder_device,
            model_kwargs=model_kwargs,
            config_kwargs=config_kwargs,
            truncate_dim=truncate_dim,
        )
        dense_index = DenseIndex.load(path, use_gpu=use_gpu, gpu_ids=gpu_ids)

        logger.info(f"Loaded AskerIndex from {path} (encoder: {encoder_model_name})")
        return cls(
            dense_index, encoder_model_name, encoder,
            model_kwargs=model_kwargs, config_kwargs=config_kwargs,
            truncate_dim=truncate_dim,
        )
