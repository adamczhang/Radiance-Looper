# Radiance Looper: notes for coding agents

This tree is Radiance Looper, a fork of Radiance 2.6.0 (upstream commit `63965a4e`) that runs looped-layer
adapters on two models: alesha-pro's Looped-Qwen3.8-Flash-Next adapter on StillDeadcode's IQR-V4 container
(TP2/TP4), and Jason Titus's Looped-Qwen4-35B-A3B adapter (converted by `tools/loop-export/`, see `docs/LOOP.md`) on davetha's
Qwen4-35B-A3B IQ4R-V4-DFlash2 container (TP1).

- **Setup, configs and results**: [`.github/README.md`](.github/README.md). Follow it step by step.
- **The loop's settings, layout, tests and separation check**: [`docs/LOOP.md`](docs/LOOP.md).
- The root `README.md` is upstream Radiance's and stays stock. Do not use its Docker image or its Codeberg clone:
  they lack the loop, and a stock build ignores the `RADIANCE_LOOP_*` variables and silently serves the plain model.
- Build only with the README's step 3 (`-DRAD_WITH_HIP=ON`, `ROCM` = the folder holding ROCm 10.2's `bin/hipcc`).
- The loop is on only when the server log shows a `qwen4exp loop: rank N: adapter ...` line per card.
- Qwen3.8-Flash-Next needs `RADIANCE_LOOP_V4=0` (alesha's sidecar does not state its math, and the loader refuses it
  otherwise). Leave it unset for Qwen4-35B-A3B.
- Rebasing onto a new Radiance release: `docs/LOOP.md`, "Rebasing" (2.6.0's held hyper-connection write is flushed at
  the loop's junctions).
- Keep the loop separable: new loop code goes under `arch/qwen4exp_fp8/loop/` or `plugin/loopk/`, every line added to
  a stock file carries a `LOOP` marker, and `bash tools/loop-separation-check.sh --worktree` passes before a commit.
- `main` is the release branch (tags `baseline-N`).
