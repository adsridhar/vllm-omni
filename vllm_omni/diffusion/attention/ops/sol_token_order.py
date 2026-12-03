# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load frozen Cosmos3/Wan SOL policies and build geometric token layouts.

Shared production policies supply token orderings, never kernel selection. This
module contains no calibration or fitting code. Artifacts are immutable for a worker's
lifetime; replacing a policy requires restarting the worker.
"""

import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)
SHAPES = {
    "THW": None,
    "tile_1x8x8": (1, 8, 8),
    "tile_1x4x16": (1, 4, 16),
    "tile_2x4x8": (2, 4, 8),
    "tile_4x4x4": (4, 4, 4),
    "tile_8x2x4": (8, 2, 4),
    "tile_16x2x2": (16, 2, 2),
}

AXES = tuple("".join(order) for order in itertools.permutations("THW"))
SHAPES.update({name: None for name in AXES})


def layout_indices(grid: tuple[int, int, int], name: str, prefix: int = 0) -> torch.Tensor:
    """Return a CPU permutation; full 64-token cells precede compacted fringes.

    Reserve video rows that finish the text-prefix block before placing full
    cells. This matches the fitter even when the prefix or grid is unaligned.
    """
    if len(grid) != 3 or any(type(x) is not int or x <= 0 for x in grid) or prefix < 0:
        raise ValueError("SOL policy requires a positive patch-token grid and nonnegative prefix.")
    if name not in SHAPES:
        raise ValueError(f"Unknown SOL policy layout: {name}")
    n = math.prod(grid)
    shape = SHAPES[name]
    if shape is None:
        return torch.arange(n).reshape(grid).permute(tuple("THW".index(c) for c in name)).reshape(-1)
    reserve = min((-prefix) % 64, n)
    full: list[int] = []
    fringe: list[int] = []
    for t in range(0, grid[0], shape[0]):
        for h in range(0, grid[1], shape[1]):
            for w in range(0, grid[2], shape[2]):
                ids = [
                    (tt * grid[1] + hh) * grid[2] + ww
                    for tt in range(t, min(t + shape[0], grid[0]))
                    for hh in range(h, min(h + shape[1], grid[1]))
                    for ww in range(w, min(w + shape[2], grid[2]))
                    if (tt * grid[1] + hh) * grid[2] + ww >= reserve
                ]
                (full if len(ids) == 64 else fringe).extend(ids)
    return torch.tensor(list(range(reserve)) + full + fringe, dtype=torch.long)


@dataclass(frozen=True)
class SolTokenOrderPolicy:
    """Validated artifact with immutable layer/head/range layout choices."""

    sha256: str
    tau: float
    step_ranges: tuple[tuple[int, int], ...]
    entries: tuple[tuple[int, int, int, str, str], ...]
    dense_steps: int = 0
    dense_layers: tuple[int, ...] = ()

    def choices(self, layer: int, heads: int) -> tuple[tuple[tuple[str, str], ...], ...]:
        """Require complete head coverage for each range of a selected layer."""
        table = {(layer_id, h, r): (q, k) for layer_id, h, r, q, k in self.entries}
        if any(layer_id == layer and h >= heads for layer_id, h, _, _, _ in self.entries):
            raise ValueError(f"SOL policy head count differs for layer {layer}.")
        try:
            return tuple(tuple(table[layer, h, r] for h in range(heads)) for r in range(len(self.step_ranges)))
        except KeyError as exc:
            raise ValueError(f"Missing SOL policy layer/head/range: {exc.args[0]}") from exc

    def range_index(self, step: int | None, total: int | None) -> int:
        """Use the fitted schedule exactly; reject unvalidated step counts."""
        if total != self.step_ranges[-1][1] + 1 or type(step) is not int:
            raise ValueError("SOL policy requires its fitted denoising step count and a current step.")
        for index, (start, end) in enumerate(self.step_ranges):
            if start <= step <= end:
                return index
        raise ValueError("SOL policy denoising step is outside the fitted schedule.")


@lru_cache(maxsize=4)
def load_policy(path: str) -> SolTokenOrderPolicy:
    """Read a shared production ordering artifact once, leaving dispatch unchanged."""
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    expected = {
        "complete": True,
        "policy_branch": "shared",
        "production_routing": True,
    }
    if not isinstance(data, dict) or any(
        type(data.get(k)) is not type(v) or data.get(k) != v for k, v in expected.items()
    ):
        raise ValueError("SOL policy requires a complete shared production artifact.")
    tau = data.get("tau")
    if not isinstance(tau, (int, float)) or isinstance(tau, bool) or not math.isfinite(tau):
        raise ValueError("SOL policy tau must be finite.")
    ranges = data.get("step_ranges")
    if not isinstance(ranges, list) or not ranges or data.get("num_ranges") != len(ranges):
        raise ValueError("SOL policy has invalid step_ranges.")
    next_step = 0
    for interval in ranges:
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or any(type(x) is not int for x in interval)
            or interval[0] != next_step
            or interval[1] < interval[0]
        ):
            raise ValueError("SOL policy step_ranges must be contiguous inclusive ranges starting at zero.")
        next_step = interval[1] + 1
    if data.get("num_steps", next_step) != next_step:
        raise ValueError("SOL policy num_steps must match step_ranges.")
    dense_steps = data.get("dense_steps", 0)
    dense_layers = data.get("dense_layers", [])
    if type(dense_steps) is not int or not 0 <= dense_steps <= next_step:
        raise ValueError("SOL policy dense_steps must be within the fitted schedule.")
    if (
        not isinstance(dense_layers, list)
        or any(type(layer) is not int or layer < 0 for layer in dense_layers)
        or len(set(dense_layers)) != len(dense_layers)
    ):
        raise ValueError("SOL policy dense_layers must be unique nonnegative layer indices.")
    rows = data.get("entries")
    if not isinstance(rows, list) or not rows:
        raise ValueError("SOL policy entries must be nonempty.")
    entries: list[tuple[int, int, int, str, str]] = []
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("policy") != "joint":
            raise ValueError("SOL policy requires independent joint Q/KV entries.")
        layer, head, range_id = (row.get(name) for name in ("layer", "head", "range"))
        if (
            type(layer) is not int
            or layer < 0
            or type(head) is not int
            or head < 0
            or type(range_id) is not int
            or not 0 <= range_id < len(ranges)
        ):
            raise ValueError("Invalid SOL policy layer/head/range.")
        key = layer, head, range_id
        if key in seen:
            raise ValueError("Invalid or duplicate SOL policy layer/head/range.")
        q, k = row.get("q_order"), row.get("kv_order")
        if (
            not isinstance(q, str)
            or not isinstance(k, str)
            or q not in SHAPES
            or k not in SHAPES
            or row.get("pair") != f"{q}/{k}"
            or [row.get("step_start"), row.get("step_end")] != ranges[range_id]
        ):
            raise ValueError("SOL policy has inconsistent layouts or step boundaries.")
        seen.add(key)
        entries.append((*key, q, k))
    policy = SolTokenOrderPolicy(
        hashlib.sha256(raw).hexdigest(),
        float(tau),
        tuple(tuple(x) for x in ranges),
        tuple(entries),
        dense_steps,
        tuple(dense_layers),
    )
    logger.info("Loaded frozen SOL token-order policy %s (sha256=%s)", path, policy.sha256)
    return policy


@lru_cache(maxsize=8)
def _layout_bank(grid: tuple[int, int, int], prefix: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Share a bounded layout/inverse bank across all selected layers."""
    bank = torch.stack([layout_indices(grid, name, prefix) for name in SHAPES]).to(device)
    return bank, bank.argsort(dim=1)


class SolTokenOrder:
    """Cache small per-head layout codes, sharing full indices across layers."""

    def __init__(self, policy: SolTokenOrderPolicy, layer: int, heads: int) -> None:
        self.policy = policy
        self.choices = policy.choices(layer, heads)
        self._device: torch.device | None = None
        self._codes: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def indices(
        self, grid: tuple[int, int, int], prefix: int, device: torch.device, interval: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return [video tokens, heads] Q, KV, and inverse-Q indices."""
        if device != self._device:
            self._codes.clear()
            self._device = device
        if interval not in self._codes:
            names = tuple(SHAPES)
            qc, kc = zip(*self.choices[interval])
            self._codes[interval] = (
                torch.tensor([names.index(x) for x in qc], device=device),
                torch.tensor([names.index(x) for x in kc], device=device),
            )
        bank, inverse = _layout_bank(grid, prefix, device)
        qc, kc = self._codes[interval]
        # Expanded per-head indices are transient: retaining them per layer and
        # range would multiply index memory by the full transformer depth.
        return bank[qc].T, bank[kc].T, inverse[qc].T


def hunyuan_video_inputs(query, key, value, metadata, grid):
    """Normalize native [video|context] joint inputs to video Q and [text|video] KV.

    Shared by deployment and external calibration observers; padded context
    keys are excluded, while the caller retains native context query outputs.
    """
    if grid is None or len(grid) != 3 or any(x <= 0 for x in grid):
        raise ValueError("Hunyuan SOL requires the actual patch-token grid.")
    if query.ndim != 4 or query.shape != key.shape or key.shape != value.shape or query.shape[0] != 1:
        raise ValueError("Hunyuan SOL requires equal BTHD joint inputs and one request.")
    video = math.prod(grid)
    if video > query.shape[1]:
        raise ValueError("Hunyuan SOL grid exceeds the joint sequence.")
    mask = None
    if metadata is not None:
        if (
            any(
                getattr(metadata, name) is not None
                for name in (
                    "joint_attn_mask",
                    "joint_query",
                    "joint_key",
                    "joint_value",
                    "full_attn_spans",
                    "query_ranges",
                    "packed_padding",
                    "cross_query_mask",
                )
            )
            or metadata.extra
        ):
            raise ValueError("Unsupported masked/packed Hunyuan joint attention.")
        mask = metadata.attn_mask
    context = torch.arange(video, query.shape[1], device=query.device)
    if mask is not None:
        if mask.dtype != torch.bool or tuple(mask.shape) != (1, query.shape[1]) or not bool(mask[:, :video].all()):
            raise ValueError("Hunyuan SOL requires an unmasked video and a boolean context key mask.")
        context = context[mask[0, video:]]
    indices = torch.cat((context, torch.arange(video, device=query.device)))
    return query[:, :video], key.index_select(1, indices), value.index_select(1, indices), context.numel()
