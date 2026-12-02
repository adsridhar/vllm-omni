# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused K/V reordering from native GQA heads to per-query-head layouts.

Attention kernel selection and launching remain with the existing SOL dispatcher.
"""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _gather_kv(
    key,
    value,
    indices,
    key_out,
    value_out,
    tokens: tl.constexpr,
    heads: tl.constexpr,
    kv_heads: tl.constexpr,
    channels: tl.constexpr,
    prefix: tl.constexpr,
    key_batch_stride: tl.constexpr,
    key_token_stride: tl.constexpr,
    key_head_stride: tl.constexpr,
    key_channel_stride: tl.constexpr,
    value_batch_stride: tl.constexpr,
    value_token_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    value_channel_stride: tl.constexpr,
    index_token_stride: tl.constexpr,
    index_head_stride: tl.constexpr,
    block_tokens: tl.constexpr,
    block_channels: tl.constexpr,
):
    """Gather K/V together from native heads, retaining prefix row positions."""
    token = tl.program_id(0) * block_tokens + tl.arange(0, block_tokens)
    head = tl.program_id(1)
    batch = tl.program_id(2)
    channel = tl.arange(0, block_channels)
    index = tl.load(
        indices + tl.maximum(token - prefix, 0) * index_token_stride + head * index_head_stride,
        (token >= prefix) & (token < tokens),
        0,
    )
    source = tl.where(token < prefix, token, index + prefix)
    source_head = head // (heads // kv_heads)
    mask = (token[:, None] < tokens) & (channel[None, :] < channels)
    kval = tl.load(
        key
        + batch * key_batch_stride
        + source[:, None] * key_token_stride
        + source_head * key_head_stride
        + channel[None, :] * key_channel_stride,
        mask,
        0,
    )
    vval = tl.load(
        value
        + batch * value_batch_stride
        + source[:, None] * value_token_stride
        + source_head * value_head_stride
        + channel[None, :] * value_channel_stride,
        mask,
        0,
    )
    offset = ((batch * tokens + token[:, None]) * heads + head) * channels + channel[None, :]
    tl.store(key_out + offset, kval, mask)
    tl.store(value_out + offset, vval, mask)


def gather_kv(
    key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor, prefix: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """One pass from native KV heads to independently reordered query heads.

    Prefix rows keep their positions. Indices address video rows only. Output
    matches repeat_interleave -> gather -> cat bitwise, without intermediates.
    """
    b, tokens, kv_heads, d = key.shape
    heads = indices.shape[1]
    if (
        key.shape != value.shape
        or key.dtype != value.dtype
        or key.device != value.device
        or indices.device != key.device
        or indices.shape[0] + prefix != tokens
        or prefix < 0
        or heads % kv_heads
    ):
        raise ValueError("Invalid K/V permutation geometry")
    k = torch.empty((b, tokens, heads, d), device=key.device, dtype=key.dtype)
    v = torch.empty_like(k)
    _gather_kv[(triton.cdiv(tokens, 16), heads, b)](
        key,
        value,
        indices,
        k,
        v,
        tokens,
        heads,
        kv_heads,
        d,
        prefix,
        *key.stride(),
        *value.stride(),
        *indices.stride(),
        16,
        triton.next_power_of_2(d),
        num_warps=4,
    )
    return k, v
