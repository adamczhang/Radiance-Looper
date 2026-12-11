# Radiance Looper

Radiance Looper is a C++/HIP fork of [Radiance 2.9.0](https://codeberg.org/StillDeadcode/radiance/src/commit/acd90986892f8c6da16342989a24fc4850191d2a).
It adds two opt-in adapter modes. Each model entry chooses its own mode.

Use `main` for current development and the [release index](../docs/RELEASES.md) for tagged source.

| Mode | Base model | Adapter | Setup |
|---|---|---|---|
| `flash-next` | Qwen3.8-Flash-Next | alesha-pro’s recurrent adapter, two passes by default | [Flash Next guide](../docs/LOOP.md) |
| `hc-cascade` | Qwen4-35B-A3B | 0xBakeer’s HC-Cascade v4.0, a reasoning-only MoE cascade | [HC-Cascade guide](../docs/HC-CASCADE.md) |

The stock path is available with `looper-mode: off`. Mode selection checks model and adapter
geometry before execution. Build the engine and plugins together for the fork’s ABI 51.

The Radiance 2.8 source preview ran 16 simultaneous reasoning requests with Davetha’s Qwen4-35B-A3B
IQ4R-V4, DFlash2 and HC-Cascade v4 on one Radeon AI PRO R9700.
[One-card profile and verification](../docs/HC-CASCADE.md#verification).

On the earlier Radiance 2.8 build, Looping raised pass@1 from 42.6% to 46.8% on the matched
500-task BigCodeBench Instruct subset at a 4,096-token cap. The run used four Radeon AI PRO
R9700s at 128 concurrent requests.
[Four-card configuration and results](../docs/HC-CASCADE.md#bigcodebench-on-four-r9700s).

## Radiance 2.9 verification

The Linux gfx1201 build passed ABI layout, architecture, server, loop graph, and stock graph
fingerprint tests. HC-Cascade’s GPU kernels matched the host reference. One TP1 HC-Cascade
request accepted DFlash2 drafts, and a separate TP4 Flash Next request exercised the two-pass
adapter. Both live requests returned reasoning and the expected answer.

## Build from source

These commands use GCC 14, ROCm 10.2, CMake, and Ninja. Adjust `ROCM` to your installation.

```sh
export ROCM=/opt/rocm/core-10.2            # the folder holding bin/hipcc
ls $ROCM/bin/hipcc                         # must exist
export PATH=$ROCM/bin:$PATH ROCM_PATH=$ROCM

cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DRAD_WITH_HIP=ON \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 \
  -DCMAKE_HIP_COMPILER=$ROCM/lib/llvm/bin/clang++ \
  -DRAD_HIPCC=$ROCM/bin/hipcc \
  -DRAD_HIP_RUNTIME=$ROCM/lib/libamdhip64.so \
  -DRAD_HSA_RUNTIME=$ROCM/lib/libhsa-runtime64.so \
  -DRAD_GPU_TARGETS=gfx1201
cmake --build build
ctest --preset fast                       # optional
```

The engine is at `build/bin/radiance`, and its matching plugins are in `build/radiance_home`.
Set `RADIANCE_HOME` to that directory when starting the server.

## Upgrading to Radiance 2.9

Qwen4-35B-A3B uses HC-Cascade v4 in this branch. Update its model entry and replace its adapter
with the matching HC-Cascade checkpoint and JSON. Flash Next continues to use its published
recurrent checkpoint. Rebuild the executable and plugins together for ABI 51.

## Select a mode

Put the options under the model entry in `radiance.yaml`. The architecture plugin is named
`qwen4exp_fp8` for both models.

```yaml
models:
  qwen4-35b:
    model: /path/to/qwen4-35b-a3b-iq4r-v4-df2.rad
    tp: 1
    plugin-options:
      qwen4exp_fp8:
        looper-mode: hc-cascade
        looper-adapter: /path/to/hc_cascade_v40_qwen4_35b_fp32.safetensors
```

See each guide for its hardware settings and the matching adapter JSON. Existing scripts can
use `RADIANCE_LOOP_ADAPTER` and `RADIANCE_LOOP_PASSES` for Flash Next or
`RADIANCE_HC_CASCADE_ADAPTER` for Qwen4. The default `auto` reads one environment adapter,
and an explicit YAML mode takes precedence.

## Serve both modes from one configuration

Combine the two model entries from the guides. If they share cards, place the IDs in an
exclusive group so the fleet unloads one before loading the other. This example uses the IDs
from the guides.

```yaml
defaults:
  preload: false
  park: unload
groups:
  looper:
    exclusive: [qwen4-35b, flash-next]
```

On the Radiance 2.8 preview, Qwen4 → Flash Next → Qwen4 was verified on the same server
with TP1 for HC-Cascade and TP4 for Flash Next. Both adapters were selected from their
own model entries.

## Credits

- StillDeadcode and the Radiance contributors for the engine. [Radiance](https://codeberg.org/StillDeadcode/radiance)
- alesha-pro for Flash Next’s recurrent adapter. [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next)
- 0xBakeer for the HC-Cascade adapter and its reference implementation. [HC-Cascade v4.0](https://huggingface.co/0xBakeer/HC-Cascade-v4.0-Qwen4-35B-A3B)
- Qwen for both base models and RadixArk for the Qwen4 DFlash2 drafter.
