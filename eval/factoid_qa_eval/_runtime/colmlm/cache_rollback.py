"""Keep sliding attention windows aligned with valid tokens after rollback.

Retain full KV storage so a lookup cannot evict states needed if it is rolled
back. The model's local attention masks still enforce its configured window.
After a failed lookup, compact each row's valid states and left-pad the batch;
no internal masked slot may count against a local attention window.
"""
import torch


def uses_sliding_attention(model):
    config = getattr(model, 'config', None)
    if config is None:
        return False
    if hasattr(config, 'get_text_config'):
        config = config.get_text_config()
    return bool(getattr(config, 'sliding_window', None))


def initial_cache_kwargs(model):
    if not uses_sliding_attention(model):
        return {}
    from transformers.cache_utils import DynamicCache
    # No config: storage is not evicted. This does not change attention masks.
    return {'past_key_values': DynamicCache()}


def compact_cache(cache, mask):
    """Remove internal masked positions without changing logical token order.

    All layers must use non-evicting DynamicLayer storage. Each row can have a
    different valid length and different rollback position; keys already carry
    their logical rotary positions, so moving their storage needs no rotation.
    """
    assert mask.ndim == 2
    valid = mask.bool()
    width = int(valid.sum(-1).max())
    assert width > 0
    locations = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    locations = locations.masked_fill(~valid, -1).sort(dim=-1).values[:, -width:]
    new_mask = (locations >= 0).to(mask.dtype)
    indices = locations.clamp_min(0)
    for layer in cache.layers:
        assert not layer.is_sliding, 'Rollback requires non-evicting KV storage'
        assert layer.keys.shape[-2] == mask.shape[1], 'Cache/mask width mismatch'
        for name in ['keys', 'values']:
            tensor = getattr(layer, name)
            gather = indices[:, None, :, None].expand(-1, tensor.shape[1], -1, tensor.shape[-1])
            packed = tensor.gather(-2, gather)
            packed = packed.masked_fill(~new_mask[:, None, :, None].bool(), 0)
            setattr(layer, name, packed)
    assert cache.get_seq_length() == width
    return new_mask
