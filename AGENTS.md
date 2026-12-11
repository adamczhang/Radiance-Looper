# Radiance Looper

This branch ports Radiance Looper to Radiance 2.9.0 (upstream commit `acd90986`). It uses ABI 51.
Keep the engine binary and plugins from the same build.

- See [build and mode selection](.github/README.md), [Flash Next](docs/LOOP.md), and
  [HC-Cascade v4](docs/HC-CASCADE.md).
- Flash Next uses the recurrent loop. Qwen4-35B-A3B uses HC-Cascade and obtains its reasoning rows
  from the scheduler.
- Keep adapter math and GPU kernels in `arch/qwen4exp_fp8/loop/` and `plugin/loopk/`. Verify stock
  graph parity, both adapter paths, and ABI layout when changing shared interfaces.
