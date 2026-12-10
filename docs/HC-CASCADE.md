# HC-Cascade v4 for Qwen4-35B-A3B

HC-Cascade v4 is 0xBakeer's phase-gated MoE adapter. It refines the router in layers 12–39 and runs
a second routed-only expert hop in layers 12–27. Layers are numbered from zero. The second hop writes
to hyper-connection streams 2 and 3. Each token runs the original attention and Gated DeltaNet
layers once, so their KV and recurrent-state allocations are the same as for the base model.
[Upstream model card and reference implementation](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4)

## Source preview

Check out `qwen4-hc-cascade` and follow the [source build instructions](../.github/README.md#3-configure-and-build).
This preview supports Qwen4-35B-A3B at TP1 on gfx12. It accepts either upstream safetensors file
and uses FP32 for adapter arithmetic. Keep the matching same-stem JSON beside the weights.

| Component | Verified input |
|---|---|
| Base model | [StillDeadcode Qwen4-35B-A3B IQ8R RTN with DFlash2](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn/tree/7e3f4bfd8a), `qwen4-35b-a3b-iq8r-df2.rad` |
| Adapter | [0xBakeer HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B/tree/445767e4), `hc_cascade_v40_qwen4_35b_fp32.safetensors` or `hc_cascade_v40_qwen4_35b_bf16.safetensors` |
| Build and hardware | Radiance Looper on Radiance 2.6.0, ABI 49, ROCm 10.2, one Radeon AI PRO R9700 (gfx1201) |

## Launch

Save the example YAML as `qwen4.yaml`. Set the model and adapter paths to the downloaded files.

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
export RADIANCE_LOOP_ADAPTER=off
export RADIANCE_HC_CASCADE_ADAPTER="/path/to/hc_cascade_v40_qwen4_35b_fp32.safetensors"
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
```

The adapter runs during a chat completion's recognized reasoning span. Prompt prefill, vision
encoding, and tokens after the closing marker follow the base graph. A speculative verification
uses the phase of each proposed token's own path. While the phase can still change, the host commits
the preceding step before issuing the next target forward pass. Raw completions without a
recognized reasoning span follow the base graph.

If your deployment explicitly lists kernel libraries, include `loopk`. The executable and all
plugins must come from the same ABI 49 build because the batch now carries the reasoning-row mask.

## Verification

- The FP32 adapter produced the same reasoning and final answer with DFlash2 enabled and disabled
  on the arithmetic smoke prompt. The BF16 adapter matched with DFlash2 enabled.
- No-thinking requests matched the stock response on the smoke prompt, including requests served
  concurrently with a thinking request.
- The BF16 DFlash2 run returned a parsed tool call with the expected integer argument after reasoning.
- The graph test confirmed stock operations when the reasoning mask was empty and the same number of
  KV bindings with the adapter loaded. The ABI layout test, stock graph fingerprints, and 66 GPU kernel
  checks passed.

These are functional checks at 4K context. Throughput, benchmark accuracy, long context, and vision
remain unmeasured for this preview.
