"""FlashAttention-4 (CuTeDSL, Hopper/Blackwell) integration for LMLM-retriever training.

FA4 wins on the long-sequence context forward (~2x faster than FA2 on B200 for the packed
~4096-token context attention), but is *much slower* than FA2 on the question
forward, which packs thousands of very short sub-sequences (~80+ questions/sample, each a
few dozen tokens): FA4's varlen cost grows super-linearly with the number of sub-sequences
(it is tuned for long sequences / large Blackwell tiles), so all-FA4 is a net regression.

So this installs a HYBRID varlen dispatcher (active only when
``attn_implementation == "flash_attention_4"``): route each varlen attention call by its
average sub-sequence length to the faster backend:

* long sub-sequences  (context)            -> FA4
* short sub-sequences (questions / HN)      -> FA2

Two extra wrinkles handled here:

1. FA4 JIT-compiles per a key derived from ``max_seqlen``; transformers' FA4 dispatch
   passes ``max_seqlen=None`` for the padding-free path, so FA4 falls back to
   ``max_seqlen = total_q`` (the whole packed-row length), which varies every batch and
   triggers a recompile every step. On the FA4 path we therefore pin ``max_seqlen`` to a
   stable upper bound (``max_seq_length``) -> one compile, then warm. (Correct: cu_seqlens
   bounds the real work; the pin only needs to be >= the longest context sub-sequence,
   which packing guarantees.) FA4's on-disk compile cache is enabled so the one-time
   compile is reused across runs.
2. FA2 is ~2x slower if given an oversized ``max_seqlen``, so on the FA2 path we pass the
   tight per-batch max (one cheap device read; the short-sequence GPU work is small so the
   sync is negligible). transformers normalizes either backend's return value.
"""
import os
import warnings

_PATCHED = "_lmlm_fa4_hybrid"


def fa4_supported() -> bool:
    """True iff FA4 can actually run here: the wheel is importable AND the GPU is
    Hopper (sm_90) or Blackwell (sm_100+). FA4's CuTeDSL kernels do not target
    pre-Hopper archs (A100 sm_80, A6000 sm_86, ...)."""
    try:
        import torch
        from transformers.utils import is_flash_attn_4_available
        if not torch.cuda.is_available():
            return False
        major, _ = torch.cuda.get_device_capability()
        return major >= 9 and is_flash_attn_4_available()
    except Exception:
        return False


def resolve_attn_implementation(requested: str | None) -> str | None:
    """Resolve a requested attn_implementation for the current GPU.

    ``flash_attention_4`` is downgraded to ``flash_attention_2`` (or ``sdpa`` if FA2 is
    also unavailable) on GPUs that don't support FA4, so the same config trains on any
    GPU (A100/A6000/H100/B200). Other values pass through unchanged.
    """
    if requested != "flash_attention_4" or fa4_supported():
        return requested
    try:
        from transformers.utils import is_flash_attn_2_available
        fallback = "flash_attention_2" if is_flash_attn_2_available() else "sdpa"
    except Exception:
        fallback = "sdpa"
    warnings.warn(
        f"attn_implementation='flash_attention_4' is not supported on this GPU/install; "
        f"falling back to '{fallback}'. (FA4 needs Hopper/Blackwell + the flash-attn-4 wheel.)"
    )
    return fallback


def setup_flash_attention_4(max_seq_length: int, max_question_length: int = 0,
                            enable_disk_cache: bool = True) -> None:
    """Install the hybrid FA4/FA2 varlen dispatcher. Call once, before the first forward.

    Args:
        max_seq_length: context packing length; FA4 ``max_seqlen`` is pinned to this.
        max_question_length: question/HN cap; sets the long-vs-short routing threshold.
        enable_disk_cache: enable FA4's on-disk compile cache (respects an env override).
    """
    if enable_disk_cache:
        os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")

    import flash_attn.cute as fa_cute
    from flash_attn import flash_attn_varlen_func as fa2_varlen_func

    fa4_varlen_func = fa_cute.flash_attn_varlen_func
    if getattr(fa4_varlen_func, _PATCHED, False):
        return  # idempotent

    # Any varlen call whose mean sub-sequence length is below this goes to FA2. Questions
    # are capped at max_question_length, so anything averaging more than ~2x that is the
    # long context forward (observed: context ~1300, questions ~13).
    route_threshold = max(256, 2 * max_question_length)

    # Benchmark/debug knob: LMLM_FA4_ALL_FA4=1 forces every varlen call onto FA4 (pinned),
    # bypassing the FA2 short-sequence route. For comparing all-FA4 vs the hybrid.
    force_all_fa4 = os.getenv("LMLM_FA4_ALL_FA4", "0") == "1"

    def hybrid_varlen_func(*args, **kwargs):
        q = args[0] if args else kwargs.get("q")
        cu_q = kwargs.get("cu_seqlens_q")
        if force_all_fa4:
            if kwargs.get("max_seqlen_q") is None:
                kwargs["max_seqlen_q"] = max_seq_length
            if kwargs.get("max_seqlen_k") is None:
                kwargs["max_seqlen_k"] = max_seq_length
            return fa4_varlen_func(*args, **kwargs)
        if q is None or cu_q is None:
            # Not the padding-free varlen path we special-case: keep FA4, pin max_seqlen.
            if kwargs.get("max_seqlen_q") is None:
                kwargs["max_seqlen_q"] = max_seq_length
            if kwargs.get("max_seqlen_k") is None:
                kwargs["max_seqlen_k"] = max_seq_length
            return fa4_varlen_func(*args, **kwargs)

        nseq = cu_q.shape[0] - 1
        avg_seqlen = (q.shape[0] / nseq) if nseq > 0 else q.shape[0]

        if avg_seqlen >= route_threshold:
            # Long sequences (context): FA4, with a stable pinned max_seqlen.
            kwargs["max_seqlen_q"] = max_seq_length
            kwargs["max_seqlen_k"] = max_seq_length
            return fa4_varlen_func(*args, **kwargs)

        # Short sequences (questions): FA2 with a tight max_seqlen.
        k = args[1] if len(args) > 1 else kwargs.get("k")
        v = args[2] if len(args) > 2 else kwargs.get("v")
        cu_k = kwargs.get("cu_seqlens_k", cu_q)
        max_q = int((cu_q[1:] - cu_q[:-1]).max())
        max_k = max_q if cu_k is cu_q else int((cu_k[1:] - cu_k[:-1]).max())
        return fa2_varlen_func(
            q, k, v, cu_q, cu_k, max_q, max_k,
            dropout_p=0.0,
            softmax_scale=kwargs.get("softmax_scale"),
            causal=bool(kwargs.get("causal", False)),
        )

    setattr(hybrid_varlen_func, _PATCHED, True)
    fa_cute.flash_attn_varlen_func = hybrid_varlen_func

    # If transformers already bound the FA4 function, repoint it and force a clean re-import.
    try:
        import transformers.modeling_flash_attention_utils as tfa
        if getattr(tfa, "_flash_varlen_fn", None) is not None:
            tfa._flash_varlen_fn = hybrid_varlen_func
            tfa._loaded_implementation = None
    except Exception:
        pass
