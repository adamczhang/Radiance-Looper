# Qwen3.8-Flash-Next looping

The `flash-next` mode loops the middle layers of Qwen3.8-Flash-Next using alesha-pro’s adapter.
The published checkpoint loops layers 16–31 and applies coda LoRAs on layers 32–39. Layers are
numbered from zero. Two passes are the default. Each additional pass keeps its own attention and
recurrent state.

| Component | Checkpoint |
|---|---|
| Model | [StillDeadcode Qwen3.8-Flash-Next IQR-V4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4/tree/679c943216e5a33da5f458b5da378586219e874b), `qwen3.8-next-flash-iqr-v4.rad` |
| Adapter | [alesha-pro Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next/tree/6dd1db3e9e66ae80e29cfc816f604cc0960e0cec), `ckpt_final.safetensors` and matching `ckpt_final.json` |

The loader recognizes the published adapter’s training stage and selects its original loop math.
Keep the JSON beside the safetensors.

## Example on four 32 GiB gfx12 cards

```yaml
cards: [0, 1, 2, 3]
models:
  flash-next:
    model: /path/to/qwen3.8-next-flash-iqr-v4.rad
    tp: 4
    ngram-placement: ram
    host-pool-mib: 4096
    kv-cache-dtype: i8
    max-num-seqs: 2
    max-model-len: 4096
    max-num-batched-tokens: 256
    checkpoint-slots: 4
    num-speculative-tokens: 3
    mm-max-patches: 0
    plugin-options:
      qwen4exp_fp8:
        looper-mode: flash-next
        looper-adapter: /path/to/ckpt_final.safetensors
        looper-passes: 2
```

```bash
export RADIANCE_HOME="$PWD/build/radiance_home"
build/bin/radiance --config flash-next.yaml
```

The startup log reports the adapter, pass count, and layer range for each rank. Use
`looper-mode: off` for the stock engine path. For the legacy environment interface, set
`RADIANCE_LOOP_ADAPTER` to the checkpoint path and `RADIANCE_LOOP_PASSES=2`.

The engine source is based on Radiance 2.9.0. Use the engine and plugins built together for ABI 51.
For Qwen4-35B-A3B, see [HC-Cascade v4](HC-CASCADE.md).

Verified on four Radeon AI PRO R9700 cards with the checkpoints above, two loop passes, I8 KV,
and MTP depth 3. The server activated the adapter on all four ranks and returned separate
reasoning and answer fields for a chat completion. The n-gram table used about 48 GiB of pinned
system memory in this configuration.
