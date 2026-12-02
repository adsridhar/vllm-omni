# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Wan policy roles, fitted ranges, dense exclusions and patched-op dispatch."""

import json
from pathlib import Path

import pytest
import torch

from tests.diffusion.attention.test_sol_token_order import _reference_gather
from tests.diffusion.attention.test_sol_token_order import policy_data as policy_data
from vllm_omni.diffusion.attention import selector
from vllm_omni.diffusion.attention.backends import sol_attn as sol
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, VideoTokenLayout
from vllm_omni.diffusion.attention.backends.cudnn_attn import CuDNNAttentionBackend
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.attention.ops import sol_policy_kernels as kernels
from vllm_omni.diffusion.attention.ops.sol_token_order import layout_indices, load_policy
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import AttentionConfig, OmniDiffusionConfig, parse_attention_config
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def _no_distributed_port_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(OmniDiffusionConfig, "_resolve_master_port", lambda self: 29500)


@pytest.fixture
def wan_policy_path(tmp_path: Path, policy_data: dict) -> Path:
    # Synthetic choices in the shared public schema; no private fitted values.
    policy_data.update(num_steps=50, step_ranges=[[0, 24], [25, 49]], dense_steps=10, dense_layers=[0])
    for row in policy_data["entries"]:
        row["layer"] = 1
        row["step_start"], row["step_end"] = policy_data["step_ranges"][row["range"]]
    path = tmp_path / "wan.shared.json"
    path.write_text(json.dumps(policy_data))
    return path


def _config(path: Path) -> AttentionConfig:
    return AttentionConfig(
        default="CUDNN_ATTN",
        per_role={"self": {"backend": "SOL_ATTN", "sol": {"policy_path": str(path)}}, "cross": "CUDNN_ATTN"},
    )


@pytest.mark.usefixtures("single_threaded_cpu")
def test_wan_policy_per_head_orders_ranges_and_dense_exclusions(
    wan_policy_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attention_config = _config(wan_policy_path)
    config = OmniDiffusionConfig(
        model="",
        model_class_name="WanPipeline",
        enforce_eager=True,
        diffusion_attention_config=attention_config,
    )
    # Keep real role resolution and Attention construction; bypass device probes only.
    backends = {"SOL_ATTN": sol.SolAttentionBackend, "CUDNN_ATTN": CuDNNAttentionBackend}
    monkeypatch.setattr(selector, "_cached_get_backend_cls", lambda name, *_args: backends[name])
    with set_current_diffusion_config(config):
        block0 = Attention(4, 128, False, 0.1, role="blocks.0.attn1", role_category="self")
        block1 = Attention(4, 128, False, 0.1, role="blocks.1.attn1", role_category="self")
        text = Attention(4, 128, False, 0.1, role="cross", role_category="cross")
    assert text.attn_backend is CuDNNAttentionBackend
    assert isinstance(block0.attention, sol.SolAttentionImpl) and block0.attention._policy_dense_layer
    assert isinstance(block1.attention, sol.SolAttentionImpl) and block1.attention.start_step == 10

    policy = load_policy(str(wan_policy_path))
    assert [policy.range_index(s, 50) for s in (0, 9, 10, 24, 25, 49)] == [0, 0, 0, 0, 1, 1]
    choices = policy.choices(1, 4)
    grid = (3, 9, 17)
    q, k, v = (torch.randn(1, 459, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    text_kv = torch.zeros(1, 7, 4, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata(
        extra={"vsa_dit_seq_shape": grid},
        video_layout=VideoTokenLayout(prefix_len=0, latent_grid=grid, used_len=459),
    )
    dense_calls = []
    sparse_steps = []

    def dense(self, query, key, value, attn_metadata=None):
        assert query is q
        dense_calls.append(get_forward_context().denoise_step_idx)
        return query + 2

    def patched_op(query, key, value, scale, tau, thresh_type, prefix):
        step = get_forward_context().denoise_step_idx
        sparse_steps.append(step)
        interval = 0 if step <= 24 else 1
        qo = torch.stack([layout_indices(grid, pair[0]) for pair in choices[interval]], dim=1)
        ko = torch.stack([layout_indices(grid, pair[1]) for pair in choices[interval]], dim=1)
        torch.testing.assert_close(query, q.gather(1, qo[None, :, :, None].expand_as(q)))
        expected_k, expected_v = _reference_gather(k, v, ko, 0)
        torch.testing.assert_close(key, expected_k)
        torch.testing.assert_close(value, expected_v)
        assert (scale, tau, thresh_type, prefix) == (0.1, 1.0, "diag", 0)
        return query + 1

    monkeypatch.setattr(sol.CuDNNAttentionImpl, "forward_cuda", dense)
    monkeypatch.setattr(sol, "_sol_attention_op", patched_op)
    monkeypatch.setattr(kernels, "gather_kv", _reference_gather)
    for step in range(50):
        with set_forward_context(denoise_step_idx=step):
            ctx = get_forward_context()
            ctx.sol_video_grid, ctx.total_denoise_steps = grid, 50
            torch.testing.assert_close(block0.attention.forward_cuda(q, k, v, metadata), q + 2)
            torch.testing.assert_close(text.attention.forward_cuda(q, text_kv, text_kv), q + 2)
            output = block1.attention.forward_cuda(q, k, v, metadata)
            torch.testing.assert_close(output, q + (2 if step < 10 else 1), atol=0, rtol=0)
    assert sparse_steps == list(range(10, 50))
    assert len(dense_calls) == 110


@pytest.mark.parametrize("role", ["blocks.1.attn2", "cross", "blocks.1.attn1.attn"])
def test_wan_policy_rejects_non_self_roles(wan_policy_path: Path, role: str) -> None:
    with pytest.raises(ValueError, match="text cross-attention is excluded"):
        sol.SolAttentionImpl(4, 128, 0.1, role=role, backend_kwargs={"policy_path": str(wan_policy_path)})


@pytest.mark.parametrize("location", ["default", "self", "blocks.1.attn1"])
def test_wan_policy_rejects_morton(wan_policy_path: Path, location: str) -> None:
    spec = {"backend": "SOL_ATTN", "sol": {"policy_path": str(wan_policy_path)}}
    options = {"default": spec} if location == "default" else {"per_role": {location: spec}}
    with pytest.raises(ValueError, match="mutually exclusive"):
        AttentionConfig(wan_token_order="morton3d", **options)
    config = _config(wan_policy_path)
    assert parse_attention_config(config).wan_token_order == "native"


@pytest.mark.parametrize(
    "field,value",
    [
        ("enforce_eager", False),
        ("num_gpus", 2),
        ("cache_backend", "tea_cache"),
        ("max_num_seqs", 2),
    ],
)
def test_wan_policy_retains_runtime_limits(wan_policy_path: Path, field: str, value: object) -> None:
    config = OmniDiffusionConfig(model="", model_class_name="WanPipeline", enforce_eager=True)
    setattr(config, field, value)
    with set_current_diffusion_config(config), pytest.raises(ValueError, match="eager single-GPU"):
        sol.SolAttentionImpl(4, 128, 0.1, role="blocks.1.attn1", backend_kwargs={"policy_path": str(wan_policy_path)})


@pytest.mark.parametrize(
    "field,value",
    [
        ("world_size", 2),
        ("use_hsdp", True),
        ("enable_expert_parallel", True),
        ("vae_patch_parallel_size", 2),
        ("text_encoder_tp_size", 2),
    ],
)
def test_wan_policy_rejects_parallelism(wan_policy_path: Path, field: str, value: object) -> None:
    config = OmniDiffusionConfig(model="", model_class_name="WanPipeline", enforce_eager=True)
    setattr(config.parallel_config, field, value)
    with set_current_diffusion_config(config), pytest.raises(ValueError, match="all parallelism"):
        sol.SolAttentionImpl(4, 128, 0.1, role="blocks.1.attn1", backend_kwargs={"policy_path": str(wan_policy_path)})


def test_wan_policy_rejects_mismatched_grid(wan_policy_path: Path) -> None:
    impl = sol.SolAttentionImpl(
        4, 128, 0.1, role="blocks.1.attn1", backend_kwargs={"policy_path": str(wan_policy_path)}
    )
    q = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    with set_forward_context(denoise_step_idx=10):
        ctx = get_forward_context()
        ctx.sol_video_grid, ctx.total_denoise_steps = (1, 8, 8), 50
        with pytest.raises(ValueError, match="actual patch-token grid"):
            impl.forward_cuda(q, q, q, AttentionMetadata(extra={"vsa_dit_seq_shape": (1, 4, 16)}))
