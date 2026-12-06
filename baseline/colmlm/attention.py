"""Bound FA2 backward scratch indexing for dense Co-LMLM MHA question batches."""
import functools
import inspect
import logging


def create_bounded_mha_attention(original, index_limit=2**31 - 1):
    """Partition independent MHA heads when the FA2 dq accumulator exceeds int32.

    Inputs: upstream varlen attention callable and its scratch element limit.
    Outputs: callable preserving all tokens, sequences and attention heads. Safe
    calls and GQA use upstream unchanged; oversized MHA requires zero dropout.
    The bound follows FA2's (total_q + 128 * sequences) * heads * rounded_dim
    allocation. See Dao-AILab/flash-attention PR 2260. Upstream stays unmodified.
    """
    import torch
    signature = inspect.signature(original)
    reported = False

    @functools.wraps(original)
    def attend_with_bounded_heads(*args, **kwargs):
        """Dispatch unchanged or partitioned attention.

        Inputs: the upstream varlen attention arguments.
        Outputs: upstream tensor with the original head order and autograd graph.
        """
        nonlocal reported
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        q, k, v = (values[name] for name in ('q', 'k', 'v'))
        if not q.shape[1] == k.shape[1] == v.shape[1]:
            return original(*args, **kwargs)
        sequences = values['cu_seqlens_q'].numel() - 1
        padded_rows = q.shape[0] + 128 * sequences
        rounded_dim = (q.shape[-1] + 31) // 32 * 32
        elements = padded_rows * q.shape[1] * rounded_dim
        if elements <= index_limit:
            return original(*args, **kwargs)
        if (values.get('dropout_p', 0.0) != 0.0
                or values.get('alibi_slopes') is not None
                or values.get('return_attn_probs', False)
                or values.get('block_table') is not None):
            raise ValueError('Oversized MHA partition requires zero dropout, no ALiBi, '
                             'no attention-probability return and no paged KV cache')
        width = min(q.shape[1], index_limit // (padded_rows * rounded_dim))
        if width < 1:
            raise ValueError('One attention head exceeds the FA2 scratch indexing bound')
        if not reported:
            logging.getLogger(__name__).warning(
                'Partitioning FA2 MHA heads: tokens=%d sequences=%d heads=%d '
                'head_dim=%d scratch_elements=%d heads_per_call=%d',
                q.shape[0], sequences, q.shape[1], q.shape[-1], elements, width)
            reported = True
        outputs = []
        for start in range(0, q.shape[1], width):
            call = dict(values)
            for name in ('q', 'k', 'v'):
                call[name] = values[name][:, start:start + width, :].contiguous()
            outputs.append(original(**call))
        return torch.cat(outputs, dim=1)

    attend_with_bounded_heads._colmlm_bounded_mha = True
    return attend_with_bounded_heads


def install_bounded_mha_attention():
    """Install the process-local Co-LMLM adapter before model attention is loaded.

    Inputs: installed flash-attn dependency; no explicit arguments.
    Outputs: no return value; idempotently wrap its public varlen MHA entrypoint.
    """
    import torch  # Load libtorch before importing the FlashAttention extension.
    import flash_attn
    original = flash_attn.flash_attn_varlen_func
    if not getattr(original, '_colmlm_bounded_mha', False):
        flash_attn.flash_attn_varlen_func = create_bounded_mha_attention(original)
