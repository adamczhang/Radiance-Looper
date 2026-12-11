# Radiance Looper releases

Use `main` for the current source and a tag for a reproducible build. Build the executable and its
architecture and kernel plugins together. The [build instructions](../.github/README.md#build-from-source)
cover the ROCm and gfx1201 configuration used for verification.

| Release | Upstream | Looper ABI | Included adapter modes |
|---|---|---:|---|
| [`v2.9.0-looper.1`](https://github.com/adamczhang/Radiance-Looper/releases/tag/v2.9.0-looper.1) | Radiance 2.9.0 | 51 | [Flash Next](LOOP.md), [HC-Cascade v4](HC-CASCADE.md) |
| [`v2.8.0-looper.1`](https://github.com/adamczhang/Radiance-Looper/releases/tag/v2.8.0-looper.1) | Radiance 2.8.0 | 50 | Flash Next, HC-Cascade v4 |
| [`baseline-1.0.1`](https://github.com/adamczhang/Radiance-Looper/releases/tag/baseline-1.0.1) | Radiance 2.4.1 | See tagged source | Flash Next, including the Clang build fix |
| [`baseline-1`](https://github.com/adamczhang/Radiance-Looper/releases/tag/baseline-1) | Radiance 2.4.1 | See tagged source | Flash Next |

## Radiance 2.9.0 source release

The release combines the two maintained modes on upstream Radiance 2.9.0. The Linux gfx1201 build
passed the ABI layout, server, architecture, loop graph, stock graph fingerprint, and HC-Cascade
GPU kernel checks. Live smoke tests exercised TP1 HC-Cascade with DFlash2 and two-pass TP4 Flash
Next. Both returned reasoning and the expected final answer.

Use the matching adapter and JSON described in each mode guide. The ABI version applies to
the engine and all plugins in the same build.

The [four-R9700 BigCodeBench comparison](HC-CASCADE.md#bigcodebench-on-four-r9700s) was measured
on the Radiance 2.8 source preview. It reports accuracy, output throughput, and request-run wall
time for 500 matched tasks with a 4,096-token cap.

## Earlier development branches

The Git history on `main` preserves the Flash Next baseline and the earlier Qwen4 and Radiance 2.8
development branches. Older tooling remains available in that history. Current 2.9 usage and
supported modes are documented in the guides above.
