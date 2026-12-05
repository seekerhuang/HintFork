from contextlib import contextmanager
from contextvars import ContextVar
import torch
from torch.nn import functional as F

_ACTIVE = ContextVar("hintfork_folded_decode_attention", default=False)
_NAME = "hintfork_qualified_folded_decode_v1"


def eligible(query, key, value, mask, dropout=0.0, is_causal=False):
    if not all((t.ndim == 4 for t in (query, key, value))):
        return False
    batch, heads, length, dim = query.shape
    if (
        length != 1
        or key.shape[0] != batch
        or value.shape[:3] != key.shape[:3]
        or (dim != key.shape[-1])
        or (heads <= key.shape[1])
        or heads % key.shape[1]
        or (dropout != 0.0)
        or is_causal
        or (mask is None)
        or (mask.ndim != 4)
    ):
        return False
    return (
        mask.shape[0] in (1, batch)
        and mask.shape[1:3] == (1, 1)
        and (mask.shape[-1] == key.shape[-2])
    )


def folded_decode(query, key, value, mask, *, scale=None):
    batch, heads, _, dim = query.shape
    kv_heads, length = key.shape[1:3]
    groups = heads // kv_heads
    q = query.reshape(batch * kv_heads, groups, 1, dim)
    k = key.reshape(batch * kv_heads, 1, length, dim).expand(batch * kv_heads, groups, length, dim)
    v = value.reshape(batch * kv_heads, 1, length, value.shape[-1]).expand(
        batch * kv_heads, groups, length, value.shape[-1]
    )
    m = mask.expand(batch, kv_heads, 1, length).reshape(batch * kv_heads, 1, 1, length)
    result = F.scaled_dot_product_attention(
        q, k, v, attn_mask=m, dropout_p=0.0, is_causal=False, scale=scale
    )
    return result.reshape(batch, heads, 1, value.shape[-1])


def _dispatch(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs
):
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if (
        _ACTIVE.get()
        and (not torch.is_grad_enabled())
        and eligible(
            query, key, value, attention_mask, dropout, bool(is_causal) and query.shape[-2] > 1
        )
    ):
        result = folded_decode(query, key, value, attention_mask, scale=scaling)
        return (result.transpose(1, 2).contiguous(), None)
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )


@contextmanager
def folded_attention(language, enabled):
    original = language.config._attn_implementation
    if not enabled or original != "sdpa":
        yield
        return
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    if _NAME not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(_NAME, _dispatch)
    token = _ACTIVE.set(True)
    language.config._attn_implementation = _NAME
    try:
        yield
    finally:
        language.config._attn_implementation = original
        _ACTIVE.reset(token)
