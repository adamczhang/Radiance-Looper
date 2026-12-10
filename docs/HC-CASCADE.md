# HC-Cascade v4 for Qwen4-35B-A3B

HC-Cascade v4 is 0xBakeer's phase-gated MoE adapter. It refines the router in layers 12–39 and runs
a second routed-only expert hop in layers 12–27. Layers are numbered from zero. The second hop writes
to hyper-connection streams 2 and 3. Each token runs the original attention and Gated DeltaNet
layers once, so their KV and recurrent-state allocations are the same as for the base model.
[Upstream model card and reference implementation](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4)

## Source preview

Check out `looper-2.8` and follow the [source build instructions](../.github/README.md#build-from-source).
This preview supports Qwen4-35B-A3B at TP1 on gfx12. It accepts either upstream safetensors file
and uses FP32 for adapter arithmetic. Keep the matching same-stem JSON beside the weights.

| Component | Verified input |
|---|---|
| Base model | [StillDeadcode Qwen4-35B-A3B IQ8R RTN with DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn/tree/7e3f4bfd8a), `qwen4-35b-a3b-iq8r-df2.rad` |
| Adapter | [0xBakeer HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4), `hc_cascade_v40_qwen4_35b_fp32.safetensors` or `hc_cascade_v40_qwen4_35b_bf16.safetensors` |
| Build and hardware | Radiance Looper on Radiance 2.8.0, ABI 50, ROCm 10.2, one Radeon AI PRO R9700 (gfx1201) |

## Launch

Save the example YAML as `qwen4.yaml` and set the paths to the downloaded model and adapter.

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/radiance --config qwen4.yaml
```

```yaml
cards: [0]
models:
  qwen4-35b:
    model: /path/to/qwen4-35b-a3b-iq8r-df2.rad
    tp: 1
    max-model-len: 4096
    max-num-seqs: 2
    max-num-batched-tokens: 256
    checkpoint-slots: 4
    host-pool-mib: 6144
    num-speculative-tokens: 7
    mm-max-patches: 0
    plugin-options:
      qwen4exp_fp8:
        looper-mode: hc-cascade
        looper-adapter: /path/to/hc_cascade_v40_qwen4_35b_fp32.safetensors
```

The adapter runs during a chat completion's recognized reasoning span. Prompt prefill, vision
encoding, and tokens after the closing marker follow the base graph. A speculative verification
uses the phase of each proposed token's own path. While the phase can still change, the host commits
the preceding step before issuing the next target forward pass. Raw completions without a
recognized reasoning span follow the base graph.

If your deployment explicitly lists kernel libraries, include `loopk`. The executable and all
plugins must come from the same ABI 50 build because the batch now carries the reasoning-row mask.

## Runtime settings

HC-Cascade uses a fixed execution schedule. `looper-passes` applies to Flash Next mode.
Set `looper-mode: off` in the same model entry for a matched stock run.

## Verification

With the FP32 adapter and DFlash2 depth 7, the server returned reasoning and parsed tool calls.
A concurrent chat with thinking disabled matched the response from the same model launched
with `looper-mode: off`.
