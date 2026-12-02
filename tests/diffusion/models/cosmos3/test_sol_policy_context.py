# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the model-owned geometry and scheduler-owned SOL policy metadata."""

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.forward_context import get_forward_context, set_forward_context

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("modality", ["video", "control", "action", "sound"])
@pytest.mark.parametrize("raises", [False, True])
def test_gen_grid_scope_restores_context(modality: str, raises: bool) -> None:
    from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3VFMTransformer, _GenPrepared

    model = object.__new__(Cosmos3VFMTransformer)
    nn.Module.__init__(model)
    model.latent_patch_size = 2
    tensor = torch.zeros(1)
    prep = _GenPrepared(
        hidden_gen=tensor,
        time_embed=tensor,
        t=3,
        h=17,
        w=33,
        s_video=459,
        s_control=0,
        s_action=0,
        s_sound=0,
        has_control=modality == "control",
        has_action=modality == "action",
        has_sound=modality == "sound",
        action_domain_ids=None,
        ulysses_size=1,
        use_multi_control_attention=False,
        multi_control_token_sizes=None,
        multi_control_weights=None,
        freqs_gen=(tensor, tensor),
    )

    def run_layers(hidden, **kwargs):
        assert get_forward_context().sol_video_grid == ((3, 9, 17) if modality == "video" else None)
        if raises:
            raise RuntimeError("synthetic stack failure")
        return hidden

    model._run_gen_layers = run_layers
    with set_forward_context():
        ctx = get_forward_context()
        ctx.sol_video_grid = (1, 1, 1)
        if raises:
            with pytest.raises(RuntimeError, match="synthetic stack failure"):
                model._run_gen_layers_from_prep(prep)
        else:
            assert model._run_gen_layers_from_prep(prep) is tensor
        assert ctx.sol_video_grid == (1, 1, 1)


def test_pipeline_publishes_and_clears_total_steps() -> None:
    from diffusers import FlowMatchEulerDiscreteScheduler

    from vllm_omni.diffusion.models.cosmos3.pipeline_cosmos3 import Cosmos3OmniDiffusersPipeline

    pipeline = object.__new__(Cosmos3OmniDiffusersPipeline)
    scheduler = FlowMatchEulerDiscreteScheduler()
    scheduler.set_timesteps(35)
    with set_forward_context():
        pipeline._set_denoise_step_metadata(18, scheduler.timesteps, scheduler)
        ctx = get_forward_context()
        assert ctx.denoise_step_idx == 18 and ctx.total_denoise_steps == 35
        pipeline._clear_denoise_step_metadata()
        assert ctx.denoise_step_idx is None and ctx.total_denoise_steps is None
