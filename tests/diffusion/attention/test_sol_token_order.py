# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU coverage for frozen SOL artifacts and the production ordering path."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.attention.backends import sol_attn as sol
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.ops import sol_policy_kernels as kernels
from vllm_omni.diffusion.attention.ops.sol_token_order import SHAPES, SolTokenOrder, layout_indices, load_policy
from vllm_omni.diffusion.data import AttentionSpec
from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def policy_data() -> dict:
    names = list(SHAPES)[1:]
    return {
        "complete": True,
        "policy_branch": "shared",
        "production_routing": True,
        "fitting_kernel": "int8_qk_fp8_pv",
        "q_mean_block_size": 0,
        "k_mean": "global",
        "hadamard": False,
        "tau": 1.0,
        "num_ranges": 2,
        "step_ranges": [[0, 17], [18, 34]],
        "entries": [
            {
                "policy": "joint",
                "layer": 0,
                "head": head,
                "range": interval,
                "step_start": start,
                "step_end": end,
                "q_order": names[(head + interval) % 4],
                "kv_order": names[(head + interval + 1) % 4],
                "pair": f"{names[(head + interval) % 4]}/{names[(head + interval + 1) % 4]}",
            }
            for interval, (start, end) in enumerate(((0, 17), (18, 34)))
            for head in range(4)
        ],
    }


@pytest.fixture
def policy_path(tmp_path: Path, policy_data: dict) -> Path:
    path = tmp_path / "policy.shared.json"
    path.write_text(json.dumps(policy_data))
    return path


def test_policy_config_round_trip(policy_path: Path) -> None:
    spec = AttentionSpec(backend="SOL_ATTN", sol={"policy_path": str(policy_path)})
    assert spec.backend_kwargs() == {"tau": 1.0, "thresh_type": "diag", "policy_path": str(policy_path)}
    for invalid in ("", " ", 3, False):
        with pytest.raises(ValueError, match="policy_path"):
            AttentionSpec(backend="SOL_ATTN", sol={"policy_path": invalid})


@pytest.mark.parametrize(
    "field,value",
    [
        ("complete", False),
        ("policy_branch", "cond"),
        ("production_routing", False),
        ("tau", float("nan")),
        ("num_ranges", 3),
        ("num_steps", 50),
        ("dense_steps", -1),
        ("dense_steps", 36),
        ("dense_layers", [0, 0]),
        ("dense_layers", [True]),
        ("step_ranges", [[0, 17], [19, 34]]),
        ("entries", []),
    ],
)
def test_policy_rejects_incompatible_artifact(tmp_path: Path, policy_data: dict, field: str, value: object) -> None:
    policy_data[field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(policy_data))
    with pytest.raises(ValueError):
        load_policy(str(path))


@pytest.mark.parametrize("change", ["duplicate", "missing", "layout", "pair", "boundary", "head"])
def test_policy_rejects_invalid_entries(tmp_path: Path, policy_data: dict, change: str) -> None:
    rows = policy_data["entries"]
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "head":
        rows[0]["head"] = 4
    else:
        key = {"layout": "q_order", "pair": "pair", "boundary": "step_end"}[change]
        rows[0][key] = "invalid"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(policy_data))
    with pytest.raises(ValueError):
        load_policy(str(path)).choices(0, 4)


def test_policy_schedule_and_layer_coverage(policy_path: Path) -> None:
    policy = load_policy(str(policy_path))
    assert len(policy.sha256) == 64
    assert load_policy(str(policy_path)) is policy
    assert [policy.range_index(s, 35) for s in (0, 17, 18, 34)] == [0, 0, 1, 1]
    for step, total in ((0, 34), (0, 36), (None, 35), (-1, 35), (35, 35)):
        with pytest.raises(ValueError):
            policy.range_index(step, total)
    with pytest.raises(ValueError, match="Missing"):
        policy.choices(1, 4)


@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("grid,prefix", [((1, 8, 8), 0), ((3, 9, 17), 17), ((1, 1, 3), 63)])
def test_layout_preserves_every_token(name: str, grid: tuple[int, int, int], prefix: int) -> None:
    indices = layout_indices(grid, name, prefix)
    torch.testing.assert_close(indices.sort().values, torch.arange(indices.numel()))
    if SHAPES[name] is not None:
        reserve = min((-prefix) % 64, indices.numel())
        torch.testing.assert_close(indices[:reserve], torch.arange(reserve))


def test_full_cells_precede_fringe() -> None:
    indices = layout_indices((1, 8, 17), "tile_1x8x8")
    assert indices[:8].tolist() == list(range(8))
    assert indices[8:16].tolist() == list(range(17, 25))
    assert indices[64:72].tolist() == list(range(8, 16))
    assert indices[-8:].tolist() == list(range(16, 136, 17))


def test_cached_inverse_and_geometry_changes(policy_path: Path) -> None:
    order = SolTokenOrder(load_policy(str(policy_path)), 0, 4)
    for grid, prefix in (((3, 9, 17), 17), ((1, 8, 8), 0), ((3, 9, 17), 19)):
        for interval in (0, 1):
            q, k, inverse = order.indices(grid, prefix, torch.device("cpu"), interval)
            expected = torch.arange(q.shape[0])[:, None].expand_as(q)
            torch.testing.assert_close(q.gather(0, inverse), expected)
            torch.testing.assert_close(order.indices(grid, prefix, torch.device("cpu"), interval)[0], q)
            assert not torch.equal(q, k)
        assert sum(codes.numel() for pair in order._codes.values() for codes in pair) == 16


def _reference_gather(
    key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor, prefix: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent repeat-then-gather oracle for the fused GPU operation."""
    heads = indices.shape[1]
    result = []
    for tensor in (key, value):
        expanded = tensor.repeat_interleave(heads // tensor.shape[2], dim=2)
        index = indices[None, :, :, None].expand(expanded.shape[0], -1, heads, expanded.shape[3])
        result.append(torch.cat((expanded[:, :prefix], expanded[:, prefix:].gather(1, index)), dim=1))
    return result[0], result[1]


def test_policy_forward_restores_dense_attention_and_gqa(policy_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernels, "gather_kv", _reference_gather)
    calls = []

    def dense_kernel(q, k, v, scale, tau, thresh_type, prefix):
        assert k.shape[2] == q.shape[2] == 4
        assert thresh_type == "diag"
        assert scale == 0.1 and tau == 1.0
        assert all(t.is_contiguous() for t in (q, k, v))
        calls.append(prefix)
        return F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
        ).transpose(1, 2)

    monkeypatch.setattr(sol, "_sol_attention_op", dense_kernel)
    impl = sol.SolAttentionImpl(
        4,
        128,
        0.1,
        num_kv_heads=2,
        role="gen_layers.0.cross_attention.attn",
        backend_kwargs={"policy_path": str(policy_path)},
    )
    torch.manual_seed(10)
    for step, grid, prefix in ((17, (3, 9, 17), 17), (18, (1, 8, 8), 19)):
        n = grid[0] * grid[1] * grid[2]
        q = torch.randn(1, n, 4, 128, dtype=torch.bfloat16)
        k, v = (torch.randn(1, n + prefix, 2, 128, dtype=torch.bfloat16) for _ in range(2))
        expected = dense_kernel(q, k.repeat_interleave(2, 2), v.repeat_interleave(2, 2), 0.1, 1.0, "diag", prefix)
        with set_forward_context(denoise_step_idx=step):
            ctx = get_forward_context()
            ctx.sol_video_grid, ctx.total_denoise_steps = grid, 35
            output = impl.forward_cuda(q, k, v, AttentionMetadata(extra={"sol_kv_prefix_length": prefix}))
        torch.testing.assert_close(output, expected, atol=0.004, rtol=0.02)
    assert calls == [17, 17, 19, 19]


@pytest.mark.parametrize("fitting_kernel", ["bf16", "int8_qk_fp8_pv", "nvfp4_qk_pv"])
def test_policy_preserves_patched_dispatcher(
    tmp_path: Path,
    policy_data: dict,
    fitting_kernel: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy_data["fitting_kernel"] = fitting_kernel
    # Fitting metadata belongs to the supplied kernel/wrapper, not the orderer.
    for name in ("q_mean_block_size", "k_mean", "hadamard"):
        policy_data.pop(name)
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy_data))
    impl = sol.SolAttentionImpl(
        4,
        128,
        0.1,
        num_kv_heads=2,
        role="gen_layers.0.cross_attention.attn",
        backend_kwargs={"policy_path": str(path)},
    )
    monkeypatch.setattr(kernels, "gather_kv", _reference_gather)
    observed = []

    def patched_op(q, k, v, scale, tau, thresh_type, prefix):
        observed.append((q.shape, k.shape, v.shape, scale, tau, thresh_type, prefix))
        return q + 1

    def unexpected_loader():
        raise AssertionError("The policy wrapper must call the supplied operator, not load an attention kernel.")

    # Patch after construction to ensure no kernel function was captured earlier.
    monkeypatch.setattr(sol, "_sol_attention_op", patched_op)
    monkeypatch.setattr(sol, "_load_sol_attn", unexpected_loader)
    q = torch.arange(136, dtype=torch.bfloat16).view(1, 136, 1, 1).expand(1, 136, 4, 128)
    kv = torch.zeros(1, 153, 2, 128, dtype=torch.bfloat16)
    with set_forward_context(denoise_step_idx=18):
        ctx = get_forward_context()
        ctx.sol_video_grid, ctx.total_denoise_steps = (1, 8, 17), 35
        output = impl.forward_cuda(q, kv, kv, AttentionMetadata(extra={"sol_kv_prefix_length": 17}))
    torch.testing.assert_close(output, q + 1, atol=0, rtol=0)
    assert observed == [
        (torch.Size([1, 136, 4, 128]), torch.Size([1, 153, 4, 128]), torch.Size([1, 153, 4, 128]), 0.1, 1.0, "diag", 17)
    ]


def test_dummy_and_dense_steps_bypass_policy(policy_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sol.CuDNNAttentionImpl, "forward_cuda", lambda self, q, k, v, meta: q)
    impl = sol.SolAttentionImpl(
        4,
        128,
        0.1,
        role="gen_layers.0.cross_attention.attn",
        backend_kwargs={"policy_path": str(policy_path), "start_step": 5},
    )
    q = torch.zeros(1, 1, 4, 128)
    with set_forward_context(is_dummy_run=True):
        assert impl.forward_cuda(q, q, q) is q
    with set_forward_context(denoise_step_idx=0):
        assert impl.forward_cuda(q, q, q) is q
    with pytest.raises(RuntimeError, match="forward context"):
        impl.forward_cuda(q, q, q)


@pytest.mark.parametrize(
    "role,options",
    [
        ("self", {}),
        ("gen_layers.0.cross_attention.attn", {"tau": 0.5}),
        ("gen_layers.0.cross_attention.attn", {"thresh_type": "exact"}),
    ],
)
def test_policy_rejects_role_or_routing_mismatch(policy_path: Path, role: str, options: dict) -> None:
    with pytest.raises(ValueError):
        sol.SolAttentionImpl(4, 128, 0.1, role=role, backend_kwargs={"policy_path": str(policy_path), **options})


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_class_name", "UnsupportedPipeline"),
        ("enforce_eager", False),
        ("num_gpus", 2),
        ("cache_backend", "tea_cache"),
        ("max_num_seqs", 2),
    ],
)
def test_policy_rejects_unsupported_deployment(policy_path: Path, field: str, value: object) -> None:
    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    # Validate startup constraints without loading any model or resolving Hub metadata.
    config = object.__new__(OmniDiffusionConfig)
    config.model_class_name = "Cosmos3OmniDiffusersPipeline"
    config.enforce_eager = True
    config.num_gpus = 1
    setattr(config, field, value)
    with set_current_diffusion_config(config), pytest.raises(ValueError, match="eager single-GPU Cosmos3"):
        sol.SolAttentionImpl(
            4, 128, 0.1, role="gen_layers.0.cross_attention.attn", backend_kwargs={"policy_path": str(policy_path)}
        )


@pytest.mark.parametrize("kind", ["missing_grid", "wrong_grid", "wrong_schedule", "joint", "mask", "extra"])
def test_policy_rejects_unsupported_real_requests(policy_path: Path, kind: str) -> None:
    impl = sol.SolAttentionImpl(
        4, 128, 0.1, role="gen_layers.0.cross_attention.attn", backend_kwargs={"policy_path": str(policy_path)}
    )
    q = torch.zeros(1, 64, 4, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata()
    if kind == "joint":
        metadata.joint_key = q
    elif kind == "mask":
        metadata.attn_mask = torch.ones(1, 64, dtype=torch.bool)
    elif kind == "extra":
        metadata.extra["kv_cache_dtype"] = "fp8"
    with set_forward_context(denoise_step_idx=0):
        ctx = get_forward_context()
        ctx.sol_video_grid = None if kind == "missing_grid" else (1, 8, 7) if kind == "wrong_grid" else (1, 8, 8)
        ctx.total_denoise_steps = 34 if kind == "wrong_schedule" else 35
        with pytest.raises(ValueError):
            impl.forward_cuda(q, q, q, metadata)
