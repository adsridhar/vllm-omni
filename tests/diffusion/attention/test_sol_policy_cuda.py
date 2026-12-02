# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA checks for fused policy gathers and unchanged patched-op dispatch."""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from tests.diffusion.attention.test_sol_token_order import _reference_gather
from tests.diffusion.attention.test_sol_token_order import policy_data as policy_data
from tests.diffusion.attention.test_sol_token_order import policy_path as policy_path
from tests.diffusion.attention.test_sol_wan_policy import wan_policy_path as wan_policy_path
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends import sol_attn as sol
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.ops.sol_policy_kernels import gather_kv
from vllm_omni.diffusion.attention.ops.sol_token_order import layout_indices
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"cuda": ["H100", "H200", "B200", "RTX5090"]}, num_cards=1),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((9, 0), (10, 0), (12, 0)),
        reason="requires a supported SOL CUDA device",
    ),
]


@pytest.mark.parametrize("prefix", [0, 17, 63])
def test_fused_policy_gather_matches_native_gqa_reference(prefix: int) -> None:
    grid = (3, 9, 17)
    indices = (
        torch.stack(
            [layout_indices(grid, name, prefix) for name in ("tile_1x8x8", "tile_2x4x8", "tile_4x4x4", "tile_8x2x4")],
            dim=0,
        )
        .cuda()
        .T
    )
    # Noncontiguous native KV inputs exercise all source strides.
    k, v = (torch.randn(2, 2, 459 + prefix, 128, device="cuda", dtype=torch.bfloat16).transpose(1, 2) for _ in range(2))
    actual = gather_kv(k, v, indices, prefix)
    expected = _reference_gather(k, v, indices, prefix)
    for result, reference in zip(actual, expected):
        torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize("step,prefix", [(17, 0), (18, 17)])
def test_policy_cuda_uses_patched_operator(
    policy_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: int,
    prefix: int,
) -> None:
    _check_policy_dispatch(
        policy_path,
        monkeypatch,
        "gen_layers.0.cross_attention.attn",
        step,
        35,
        prefix,
        AttentionMetadata(extra={"sol_kv_prefix_length": prefix}),
    )


@pytest.mark.parametrize("step", [24, 25])
def test_wan_policy_cuda_uses_patched_operator(
    wan_policy_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: int,
) -> None:
    _check_policy_dispatch(
        wan_policy_path,
        monkeypatch,
        "blocks.1.attn1",
        step,
        50,
        0,
        AttentionMetadata(extra={"vsa_dit_seq_shape": (3, 9, 17)}),
    )


def _check_policy_dispatch(
    policy_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    role: str,
    step: int,
    total_steps: int,
    prefix: int,
    metadata: AttentionMetadata,
) -> None:
    calls = []

    def patched_op(q, k, v, scale, tau, thresh_type, kv_prefix_length):
        calls.append((q.shape[2], k.shape[2], scale, tau, thresh_type, kv_prefix_length))
        return F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=scale,
        ).transpose(1, 2)

    impl = sol.SolAttentionImpl(
        4,
        128,
        0.1,
        num_kv_heads=2,
        role=role,
        backend_kwargs={"policy_path": str(policy_path)},
    )
    monkeypatch.setattr(sol, "_sol_attention_op", patched_op)
    torch.manual_seed(42)
    q = torch.randn(1, 459, 4, 128, device="cuda", dtype=torch.bfloat16)
    k, v = (torch.randn(1, 459 + prefix, 2, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    with set_forward_context(denoise_step_idx=step):
        ctx = get_forward_context()
        ctx.sol_video_grid, ctx.total_denoise_steps = (3, 9, 17), total_steps
        output = impl.forward_cuda(q, k, v, metadata)
    expected = F.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.repeat_interleave(2, 2).transpose(1, 2),
        v.repeat_interleave(2, 2).transpose(1, 2),
        scale=0.1,
    ).transpose(1, 2)
    torch.testing.assert_close(output, expected, atol=0.004, rtol=0.02)
    assert calls == [(4, 4, 0.1, 1.0, "diag", prefix)]
