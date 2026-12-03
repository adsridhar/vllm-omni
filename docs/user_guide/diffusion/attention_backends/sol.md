# SOL Attention (CuTe DSL)

`SOL_ATTN` is an opt-in adapter for the reference
[Sol-Attn](https://github.com/NVlabs/Sana/tree/sol-engine/techniques/sparse_backends)
CuTe DSL kernel. It computes selected blocks exactly and includes proxy
contributions from the other blocks. No retraining or offline calibration is
required; tune output quality against a dense baseline for your checkpoint.

## Installation

Use PyTorch 2.10 or newer and CUDA 12.8 or newer. Install the optional kernel
package and CuTe runtime in the worker environment:

```bash
python -m pip install 'nvidia-cutlass-dsl>=4.5' cuda-python apache-tvm-ffi
python -m pip install 'sol-attn @ git+https://github.com/NVlabs/Sana.git@92f2759f4b7754673a6edf2fab71a4f51568b664#subdirectory=techniques/sparse_backends'
```

The adapter uses the reference kernel directly; the TensorRT-LLM Python
package is not required. This adapter supports SM90 (H100/H200) and SM100 (B200/GB200),
BF16, head dimension 128, and noncausal self-attention. GQA is adapted by
expanding KV heads. Cosmos3 GEN attention supplies explicit text-prefix
metadata: the adapter pads unused text query rows, keeps text KV blocks exact,
and returns only video-query outputs. This preserves the conditioning context
but uses extra temporary memory and compute compared with a native GQA kernel.
Unequal Q/KV lengths require that explicit prefix contract.
Sequence parallelism, packed sequences, masks, quantized attention, and
general cross-attention are outside its supported path. Select a dense backend for
cross-attention. The adapter rejects the reference package's Triton fallback.

## Configuration

Select SOL only for the model's self-attention role:

```bash
vllm-omni serve <model> --diffusion-attention-config '{
  "default": {"backend": "TORCH_SDPA"},
  "per_role": {
    "self": {
      "backend": "SOL_ATTN",
      "sol": {"tau": 1.0, "thresh_type": "diag"}
    }
  }
}'
```

`tau` defaults to `1.0`; larger values route fewer blocks to exact attention.
`thresh_type` is `diag` (default) or `exact`, which uses full covariance for
the routing threshold. Neither option guarantees a fixed sparsity ratio.
Skip-Softmax thresholds and calibration coefficients do not apply to SOL.

By default, SOL applies at every denoising step on the selected roles. Set
`sol.start_step` to keep the first N steps dense, and optionally set
`sol.stop_step` to return to dense attention at that zero-based step. SOL is
active on `[start_step, stop_step)`; an omitted `stop_step` means through the
last step. For example, `"sol": {"tau": 0.85, "start_step": 5}` uses cuDNN
on steps 0–4 and SOL from step 5 onward. Step-gated SOL requires the pipeline
to publish its current denoising step; Cosmos3 does this in its denoising loop.
Exact per-role entries still select the eligible layers. The adapter wraps the
SOL kernel in a custom operator for `torch.compile`; warm up each input shape
before CUDA graph capture so JIT compilation finishes outside capture.

## Frozen Cosmos3 and Wan token-order policies

Set `sol.policy_path` on Cosmos3 `gen_layers.<index>.cross_attention.attn`
or Wan `blocks.<index>.attn1` roles to deploy a pre-fitted policy. Text
cross-attention is excluded. There is no fitting or calibration during
startup or generation. Omitting `policy_path` retains existing SOL behavior.

The policy wrapper calls the same `_sol_attention_op()` dispatcher as ordinary
SOL attention. It does not select a precision, load an attention kernel, or
maintain a separate launch/compilation cache. An existing patch to that operator
continues to supply the custom kernel and its wrapper. Reordered Q/K/V, scale,
tau, threshold type, and text-prefix length are passed through its usual
signature. The operator retains responsibility for preprocessing and prefix
query padding.

The policy wrapper supports eager single-GPU Cosmos3 or `WanPipeline`, one request,
BF16 Q/K/V inputs, head dimension 128, and a single video grid. Supported
hardware and attention arithmetic are determined by the selected SOL operator.
This path does not support masks, packing, action/sound/control tokens,
distributed execution, transformer caching, or compiled/CUDA graph execution.
Configure `enforce_eager=True`, `num_gpus=1`, `max_num_seqs=1`, and
`cache_backend="none"` in the diffusion config.

For example, this attention configuration selects only GEN layer zero:

```json
{
  "default": {"backend": "CUDNN_ATTN"},
  "per_role": {
    "gen_layers.0.cross_attention.attn": {
      "backend": "SOL_ATTN",
      "sol": {
        "tau": 1.0,
        "thresh_type": "diag",
        "policy_path": "/models/cosmos3/policy.shared.json"
      }
    }
  }
}
```

Add exact-role entries for the other layers you want to select. Other layers
retain their configured backend, including dense causal UND attention.

Workers validate `production_routing=true` and `policy_branch="shared"`, and require complete
layer/head/range coverage for every selected layer, consistent `pair`,
`q_order`, and `kv_order` fields, and inclusive `step_ranges` starting at zero.
The configured tau must match the artifact and `thresh_type` must be `diag`.
Fitting metadata such as `fitting_kernel` describes how the choices were
calibrated; it never changes dispatch. Deploy with the corresponding custom
kernel/wrapper installed at `_sol_attention_op()`. This wrapper does not inspect
or override that implementation. Branch-specific policies are unsupported.

The runtime requires the fitted schedule length: for
`step_ranges=[[0,17],[18,34]]`, use **35 inference steps**. Both CFG branches
use the same table. Startup dummy requests stay dense, as do steps excluded by
`start_step`/`stop_step`. Optional artifact fields `dense_steps` and `dense_layers`
enforce dense warmup steps and excluded blocks. `start_step` can extend the
warmup; it cannot shorten the artifact's warmup. `num_steps`, when present,
must agree with the inclusive `step_ranges`.
An invalid artifact or an unsupported real request
raises an error rather than silently disabling the policy.

Q and K/V layouts are applied independently per head after normalization and
RoPE. The fused K/V gather preserves the fixed text prefix and expands native
GQA heads once. The output is restored using Q's inverse before projection.
Geometric cells contain 64 tokens; prefix alignment and boundary fragments
match fitting. Reordering does not change position embeddings or promise a
fixed sparsity ratio.

Artifacts are loaded once per worker, and startup logs include their SHA256.
Layout caches are bounded and keyed by grid, prefix and device, with per-layer
range selections. Use an absolute policy path accessible to the worker and
restart workers after replacing the file. Tensor gathers still run each call;
validate generation quality and end-to-end latency for your workload before
claiming a speedup.

### Wan deployment

Wan policies use the same schema. For a 50-step policy with
`step_ranges=[[0,24],[25,49]]`, `dense_steps=10`, and `dense_layers=[0]`,
use **50 inference steps**. Steps 0–9, block 0, and text cross-attention remain
dense. The native T2V pipeline publishes the actual post-patch `(T,H,W)` grid,
current step index, and total schedule length. Learned Q/KV orderings run inside
SOL after Q/K normalization and RoPE; outputs return to native Q order before
projection.

```json
{
  "wan_token_order": "native",
  "default": {"backend": "CUDNN_ATTN"},
  "per_role": {
    "self": {
      "backend": "SOL_ATTN",
      "sol": {"policy_path": "/models/wan/policy.shared.json"}
    },
    "blocks.0.attn1": {"backend": "CUDNN_ATTN"},
    "cross": {"backend": "CUDNN_ATTN"}
  }
}
```

Explicit block entries can select a subset instead of the `self` category.
Artifact exclusions also keep block 0 dense when the `self` category includes it;
excluded blocks do not need learned entries. Keep caching and all parallelism
disabled. The separate image-to-video, VACE, S2V, and DMD pipelines are outside
this policy deployment path.

Learned ordering **replaces global Morton ordering**. Configurations combining
`policy_path` with `wan_token_order="morton3d"` are rejected both during
configuration and before the transformer stack executes. Wan retains native
tokens and native RoPE rows around that stack. Precision and custom kernels
continue to be selected by the existing `_sol_attention_op()` patch; this
integration includes no private attention kernel implementation.

## Cosmos3 PAI runner

From the repository root, run one cached prompt/image pair with seed zero:

```bash
CUDA_VISIBLE_DEVICES=0 ./run_sol.sh --smoke --sol-tau 1.0 --sol-thresh-type diag
```

Omit `--smoke` for the full 50-pair, three-seed benchmark. Add `--dry-run`
to validate cached inputs and write the manifest without loading the model.
The launcher also accepts `SOL_TAU` and `SOL_THRESH_TYPE` environment defaults;
explicit CLI values take precedence.

To use SOL only on the first 70% of GEN layers:

```bash
CUDA_VISIBLE_DEVICES=0 ./run_sol.sh --smoke --sol-first-fraction 0.7
```

The fraction rounds up: 36 layers selects layers 0–25 (26 layers); layers
26–35 use the dense backend. It defaults to `1.0` and can also be set through
`SOL_FIRST_FRACTION`. The reference kernel tracks route counts internally but
does not expose exact/approximate block counters through its public API.

The runner resolves the checkpoint's generation layer count and selects SOL
for the selected `gen_layers.<index>.cross_attention.attn` roles. Other roles use
`CUDNN_ATTN`, including the causal UND path. Workers read the SOL controls from
the saved manifest. No Skip-Softmax calibration file is needed.


## HunyuanVideo 1.5 and extended layouts

The eager single-GPU policy path also accepts
`transformer_blocks.<index>.attn` roles in `HunyuanVideo15Pipeline`. The pipeline
publishes the actual post-patch video grid and denoising schedule. SOL reorders
only video queries and video K/V, with valid context keys held as a fixed exact
prefix. Context queries retain native dense attention; masked context keys are
excluded from video attention. Video masks, packed inputs and sequence
parallelism remain unsupported. Both CFG branches use the same shared policy.

Supported ordering names are the six axis orders (`THW`, `TWH`, `HTW`, `HWT`,
`WTH`, `WHT`) and six 64-token geometric cells (`tile_1x8x8`, `tile_1x4x16`,
`tile_2x4x8`, `tile_4x4x4`, `tile_8x2x4`, `tile_16x2x2`). Axis orders permute
the complete video grid without reserving a geometric prefix fragment;
geometric orders retain the fitter's prefix alignment and fringe behavior.

Kernel dispatch remains the existing `_sol_attention_op()` seam. There is no
kernel selector in the engine configuration or policy artifact interpretation.
An external experiment may monkey-patch this operator in the worker; shared
policies continue to supply ordering alone. Calibration and generation should
use the same operator implementation and routing settings for a matched run.
