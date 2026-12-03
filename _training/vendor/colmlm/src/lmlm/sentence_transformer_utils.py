"""Registry-based SentenceTransformer loading for unified model handling.

Models that require special initialization or encode arguments (e.g. Jina)
are registered here. All callers use load_sentence_transformer() to get the
correct model with model-specific behavior applied transparently.

An adapter pattern is used instead of subclassing so that the underlying
object is always a plain :class:`SentenceTransformer`.  This avoids breakage
in the sentence-transformers library, which checks class names internally.

Usage::

    from lmlm.sentence_transformer_utils import load_sentence_transformer

    encoder = load_sentence_transformer(
        model_name="jinaai/jina-embeddings-v5-text-nano",
        device="cuda",
        model_kwargs={"dtype": "bfloat16"},
        config_kwargs={"_attn_implementation": "flash_attention_2"},
    )

    # Always call encode with the same kwargs — the adapter injects
    # model-specific arguments (task, prompt_name, …) automatically.
    vectors = encoder.encode(sentences, batch_size=256, normalize_embeddings=True)
"""

from typing import Callable, Optional

import torch
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# dtype helpers
# ---------------------------------------------------------------------------

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
}


def _resolve_model_kwargs(model_kwargs: dict[str, str]) -> dict:
    """Convert string dtype values to torch.dtype objects.

    All other values are passed through unchanged.
    """
    resolved = {}
    for k, v in model_kwargs.items():
        if k == "dtype" and isinstance(v, str):
            if v not in _DTYPE_MAP:
                raise ValueError(f"Unknown dtype '{v}'. Valid values: {list(_DTYPE_MAP)}")
            resolved[k] = _DTYPE_MAP[v]
        else:
            resolved[k] = v
    return resolved


# ---------------------------------------------------------------------------
# Jina v5 EuroBERT FA2 patch
# ---------------------------------------------------------------------------

# Jina's custom_code (`modeling_eurobert.py`) only sets the legacy
# ``_supports_flash_attn_2 = True`` attribute. transformers >= 5.0 renamed the
# flag to ``_supports_flash_attn``; without it, requesting
# ``flash_attention_2`` raises "EuroBertModel does not support Flash Attention
# 2 yet." This patches the dynamically-loaded ``EuroBertPreTrainedModel`` class
# to expose the new attribute as well. Idempotent and a no-op when FA2 isn't
# requested -- only the spurious raise is removed.

_JINA_V5_FA2_PATCH_APPLIED = False


def _patch_jina_v5_eurobert_fa2_support() -> None:
    """Make Jina v5 EuroBERT recognise transformers v5's ``_supports_flash_attn``."""
    global _JINA_V5_FA2_PATCH_APPLIED
    if _JINA_V5_FA2_PATCH_APPLIED:
        return
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    cls = get_class_from_dynamic_module(
        class_reference="modeling_eurobert.EuroBertPreTrainedModel",
        pretrained_model_name_or_path="jinaai/jina-embeddings-v5-text-nano",
    )
    cls._supports_flash_attn = True
    _JINA_V5_FA2_PATCH_APPLIED = True


# ---------------------------------------------------------------------------
# Jina adapter
# ---------------------------------------------------------------------------

class _JinaAdapter:
    """Transparent adapter around a :class:`SentenceTransformer` for Jina models.

    Delegates every attribute access to the wrapped instance so it is
    duck-type compatible with :class:`SentenceTransformer`.  The only
    behavioural change is that ``encode()`` injects ``task='retrieval'``
    and ``prompt_name='query'`` by default, as required by Jina's
    retrieval-oriented models.
    """

    def __init__(self, model: SentenceTransformer):
        # Store on the instance dict directly so __getattr__ is not triggered.
        self._model = model

    def encode(self, sentences, **kwargs):
        kwargs.setdefault("task", "retrieval")
        kwargs.setdefault("prompt_name", "query")
        return self._model.encode(sentences, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._model, name)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Maps model name -> (adapter class or None, required extra __init__ kwargs,
# optional pre-load patch callable). The adapter wraps the constructed
# SentenceTransformer; the patch (when present) runs before construction.
_MODEL_REGISTRY: dict[str, tuple[type | None, dict, Optional[Callable[[], None]]]] = {
    "jinaai/jina-embeddings-v5-text-nano": (
        _JinaAdapter,
        {"trust_remote_code": True},
        _patch_jina_v5_eurobert_fa2_support,
    ),
}


# ---------------------------------------------------------------------------
# Public factory
# ---------------------------------------------------------------------------

def load_sentence_transformer(
        model_name: str,
        device: Optional[str] = None,
        model_kwargs: Optional[dict[str, str]] = None,
        config_kwargs: Optional[dict[str, str]] = None,
        truncate_dim: Optional[int] = None, **kwargs
) -> SentenceTransformer:
    """Load a SentenceTransformer, optionally wrapped with an encode adapter.

    Looks up *model_name* in the registry to find any required initialisation
    overrides (e.g. ``trust_remote_code=True``) and default encode kwargs.
    For unknown models a plain :class:`SentenceTransformer` is returned.

    The ``dtype`` key in *model_kwargs* is converted from a string such as
    ``"bfloat16"`` to the corresponding :class:`torch.dtype` before being
    forwarded to :class:`~sentence_transformers.SentenceTransformer`.

    Args:
        model_name: HuggingFace model identifier or local path.
        device: Device string (e.g. ``"cuda:0"``, ``"cpu"``). ``None`` = auto.
        model_kwargs: Extra model-loading kwargs passed as the ``model_kwargs``
            argument to SentenceTransformer, e.g. ``{"dtype": "bfloat16"}``.
        config_kwargs: Extra model-config kwargs passed as the ``config_kwargs``
            argument to SentenceTransformer, e.g.
            ``{"_attn_implementation": "flash_attention_2"}``.
        truncate_dim: The dimension to truncate sentence embeddings to.  Passed
            directly to :class:`~sentence_transformers.SentenceTransformer`.
            Use this for matryoshka sub-dimension selection.

    Returns:
        A :class:`~sentence_transformers.SentenceTransformer` instance,
        possibly wrapped by a model-specific adapter.
    """
    model_kwargs = model_kwargs or {}
    config_kwargs = config_kwargs or {}

    adapter_cls, registry_init_kwargs, pre_load_patch = _MODEL_REGISTRY.get(
        model_name, (None, {}, None),
    )
    if pre_load_patch is not None:
        pre_load_patch()

    init_kwargs: dict = {"device": device, **registry_init_kwargs}

    if truncate_dim is not None:
        init_kwargs["truncate_dim"] = truncate_dim
    if model_kwargs:
        init_kwargs["model_kwargs"] = _resolve_model_kwargs(model_kwargs)
    if config_kwargs:
        init_kwargs["config_kwargs"] = dict(config_kwargs)

    try:
        model = SentenceTransformer(model_name, **init_kwargs, **kwargs)
    except (ValueError, ImportError) as e:
        # A persisted encoder spec may request flash_attention_2, which newer
        # transformers reject for models that don't support it (e.g. EuroBert).
        # Retry with sdpa rather than failing.
        if "flash" in str(e).lower() and "attention" in str(e).lower():
            import warnings
            warnings.warn(
                f"{model_name}: flash_attention_2 unsupported ({type(e).__name__}); "
                "falling back to sdpa"
            )
            fallback_config = dict(config_kwargs)
            fallback_config["_attn_implementation"] = "sdpa"
            init_kwargs["config_kwargs"] = fallback_config
            model = SentenceTransformer(model_name, **init_kwargs, **kwargs)
        else:
            raise

    if adapter_cls is not None:
        return adapter_cls(model)
    return model
