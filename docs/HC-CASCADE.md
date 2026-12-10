# HC-Cascade v4 for Qwen4-35B-A3B

HC-Cascade v4 is 0xBakeer's phase-gated MoE adapter. It refines the router in layers 12–39 and runs
a second routed-only expert hop in layers 12–27. Layers are numbered from zero. The second hop writes
to hyper-connection streams 2 and 3. Each token runs the original attention and Gated DeltaNet
layers once, so their KV and recurrent-state allocations are the same as for the base model.
[Upstream model card and reference implementation](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4)

Use a Radiance Looper build that includes this change, including its `qwen4exp_fp8` and `loopk`
plugins. This version supports Qwen4-35B-A3B at TP1 on gfx12. It accepts either of the upstream
BF16 and FP32 safetensors files and uses FP32 for the adapter arithmetic. Keep the matching
same-stem JSON beside the weights.

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_LOOP_ADAPTER=off
export RADIANCE_HC_CASCADE_ADAPTER="/path/to/hc_cascade_v40_qwen4_35b_fp32.safetensors"
build/bin/radiance --config qwen4.yaml
```

```yaml
models:
  qwen4-35b:
    model: /path/to/qwen4-35b-a3b.rad
    tp: 1
    max-model-len: 8192
```

The adapter runs during a chat completion's recognized reasoning span. Prompt prefill, vision
encoding, and tokens after the closing marker follow the base graph. A speculative verification
uses the phase of each proposed token's own path. While the phase can still change, the host commits
the preceding step before issuing the next target forward pass. Raw completions without a
recognized reasoning span follow the base graph.

If your deployment explicitly lists kernel libraries, include `loopk`. The executable and all
plugins must come from the same build because the batch ABI now carries the reasoning-row mask.
