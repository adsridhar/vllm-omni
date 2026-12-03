# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Hunyuan joint-context preservation and expanded SOL layout contract."""

import itertools
import json

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends import sol_attn as sol
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.ops import sol_policy_kernels as kernels
from vllm_omni.diffusion.attention.ops.sol_token_order import hunyuan_video_inputs, layout_indices
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("name", ["".join(p) for p in itertools.permutations("THW")])
def test_axis_layout_matches_native_axis_order(name):
    grid = (3, 9, 17)
    expected = torch.arange(459).reshape(grid).permute(tuple("THW".index(c) for c in name)).reshape(-1)
    torch.testing.assert_close(layout_indices(grid, name, 17), expected)


def test_hunyuan_mask_normalization_rejects_masked_video():
    q = torch.randn(1, 12, 2, 128)
    mask = torch.ones(1, 12, dtype=torch.bool)
    mask[0, 0] = False
    with pytest.raises(ValueError, match="unmasked video"):
        hunyuan_video_inputs(q, q, q, AttentionMetadata(attn_mask=mask), (1, 2, 4))


def test_hunyuan_policy_keeps_context_queries_dense(tmp_path, monkeypatch):
    policy = dict(
        complete=True,
        policy_branch="shared",
        production_routing=True,
        tau=1.0,
        num_ranges=1,
        num_steps=2,
        step_ranges=[[0, 1]],
        entries=[
            dict(
                policy="joint",
                layer=0,
                head=h,
                range=0,
                step_start=0,
                step_end=1,
                q_order="WHT",
                kv_order="tile_1x4x16",
                pair="WHT/tile_1x4x16",
            )
            for h in range(2)
        ],
    )
    path = tmp_path / "shared.json"
    path.write_text(json.dumps(policy))

    def gather(k, v, idx, prefix):
        result = []
        for x in (k, v):
            index = idx[None, :, :, None].expand(1, idx.shape[0], x.shape[2], x.shape[3]) + prefix
            result.append(torch.cat((x[:, :prefix], x.gather(1, index)), 1))
        return tuple(result)

    monkeypatch.setattr(kernels, "gather_kv", gather)
    calls = []

    def operation(q, k, v, scale, tau, threshold, prefix):
        calls.append((q.shape[1], k.shape[1], prefix))
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        ).transpose(1, 2)

    def dense(self, q, k, v, metadata=None):
        mask = metadata.attn_mask[:, None, None, :] if metadata is not None and metadata.attn_mask is not None else None
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, scale=0.1
        ).transpose(1, 2)

    monkeypatch.setattr(sol, "_sol_attention_op", operation)
    monkeypatch.setattr(sol.CuDNNAttentionImpl, "forward_cuda", dense)
    impl = sol.SolAttentionImpl(
        2, 128, 0.1, role="transformer_blocks.0.attn", backend_kwargs={"policy_path": str(path)}
    )
    torch.manual_seed(123)
    q, k, v = [torch.randn(1, 69, 2, 128, dtype=torch.bfloat16) for _ in range(3)]
    mask = torch.ones(1, 69, dtype=torch.bool)
    mask[0, -2:] = False
    metadata = AttentionMetadata(attn_mask=mask)
    # Exercise the outer layer's mask guard as well as the joint adapter.
    from types import SimpleNamespace

    from vllm_omni.diffusion.attention.layer import Attention

    Attention._assert_metadata_compatible(
        SimpleNamespace(attn_backend=sol.SolAttentionBackend, attn_spec=None), metadata
    )
    expected = dense(None, q, k, v, metadata)
    with set_forward_context(denoise_step_idx=0):
        ctx = get_forward_context()
        ctx.sol_video_grid = (2, 4, 8)
        ctx.total_denoise_steps = 2
        output = impl.forward_cuda(q, k, v, metadata)
    torch.testing.assert_close(output, expected, rtol=0.02, atol=0.004)
    assert calls == [(64, 67, 3)]
