# Radiance Looper

Looped-layer adapters for the `qwen4exp` models on Radiance 2.6.0. An adapter runs a block of core layers of the
stock model T times, each extra pass on its own state, with a workspace entry, a cross-pass mixer in front of every
looped layer, per-pass LoRAs, and coda LoRAs on the layers behind. The container is never modified; the adapter
stays a separate F32 file the `qwen4exp_fp8` plugin reads when the model loads (at declare).

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Adapter | alesha-pro's [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) @ `6dd1db3e`, `ckpt_final.safetensors` (268 MB) | Jason Titus's [Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) @ `7b08957d`, `ckpt_best_alesha_v3.safetensors` exported to `looper-alesha_v3.safetensors` (190 MB) |
| Container | [StillDeadcode/qwen3.8-next-flash-iqr-v4](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-iqr-v4) @ `679c9432` | [davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2](https://huggingface.co/davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2) @ `7cec5d62` |
| Core, coda | layers 16..31, coda 32..39 | layers 12..27, coda 28..35 |
| Math | alesha (`RADIANCE_LOOP_V4=0`, required) | v4, RMS-matched (`delta_rms_match: true` in the sidecar) |
| Speculation | MTP head, depth 4 | DFlash2, depth 7 |
| Cards | TP2 or TP4 | TP1 |

The README ([`.github/README.md`](../.github/README.md)) has the full revisions, sizes and sha256 sums.

With no adapter, or one pass, nothing of it is declared or issued: the plugin's program is the stock one,
op for op (`loop_graph_fingerprint`).

[HC-Cascade v4 for Qwen4-35B-A3B](HC-CASCADE.md) uses a phase-gated MoE path.

## Build

One clone, one standard Radiance build. The loop is part of the `qwen4exp_fp8` plugin and its kernels are
the `loopk` kernel library, both built and placed in `build/radiance_home` like every other plugin
(`architectures/qwen4exp_fp8.so`, `kernels/loopk.so`).

Build exactly as in [`.github/README.md`](../.github/README.md) step 3 (the one build recipe): clone with full
history (the separation check needs Radiance 2.6.0, commit `63965a4e`), set `ROCM` to the folder that holds ROCm
10.2's `bin/hipcc` (for example `/opt/rocm/core-10.2`), and configure with `-DRAD_WITH_HIP=ON`, gcc-14,
`-DRAD_HIP_RUNTIME`, `-DRAD_HSA_RUNTIME`, `-DRAD_HIPCC` and `-DRAD_GPU_TARGETS=gfx1201`; the configure output must
show `radiance: HIP backend ON`. Do not use a bare `./build.sh` with `ROCM_PATH=/opt/rocm`: where `/opt/rocm` has no
`bin/hipcc` it builds the host backend only (a warning, no error) and the failure shows only when serving.

Releases: a major baseline (`baseline-1`, `baseline-2`) has a prebuilt build attached (gfx1201, ROCm 10.2; the
README's step 3 says how to use it). Patch releases are source only: check out the tag and build. Then:

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
```

## Model and adapter

Neither is in the repository; download them from their authors as in the README's step 4, which pins the revisions
(the paths below are the README's):

```sh
# Qwen3.8-Flash-Next
hf download StillDeadcode/qwen3.8-next-flash-iqr-v4 --local-dir ~/models/qwen3.8-next-flash-iqr-v4
hf download alesha-pro/Looped-Qwen3.8-Flash-Next ckpt_final.safetensors ckpt_final.json \
    --local-dir ~/models/Looped-Qwen3.8-Flash-Next
# Qwen4-35B-A3B
hf download davetha/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2 qwen4-35b-a3b-iq4r-v4-df2.rad \
    --local-dir ~/models/Qwen4-35B-A3B-Radiance-IQ4R-V4-DFlash2
hf download sliderforthewin/Looped-Qwen4-35B-A3B ckpt_best_alesha_v3.safetensors ckpt_best_alesha_v3.json \
    --local-dir ~/models/Looped-Qwen4-35B-A3B
```

Both containers stay as downloaded. alesha's adapter is loaded as downloaded. Jason's is exported first (next
section). The adapters are MIT; the Qwen3.8-Flash-Next container is under the Qwen Community License 1.0, the
Qwen4-35B-A3B container under Apache-2.0.

### Exporting Jason's adapter

The loader reads the `alesha_v3` checkpoint layout (`ckpt_best_alesha_v3.safetensors` + `.json`), but not exactly as
published. [`tools/loop-export/export_looper.py`](../tools/loop-export/README.md) (Python 3 + numpy) writes the
form it reads:

```sh
python3 tools/loop-export/export_looper.py \
    ~/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors \
    ~/models/Looped-Qwen4-35B-A3B/derived/looper-alesha_v3.safetensors
```

- Adds an identity mixer (gates and slot terms 0) in front of the 12 core layers that have none (the loop needs one in
  front of every core layer).
- Strips, by default, the LoRAs that add exactly nothing (B and per-pass deltas all 0): the 8-layer coda (then
  `coda_lora_layers: 0`), the 16 core router LoRAs (then `router_lora_rank: 0`, `lora_moe_router: false`) and the 48
  core shared-expert LoRAs, each group only when all of it is zero. Jason's published LoRAs are all zero (his mlx and
  sushi bundles strip them too), so the tokens are the same as the unstripped export (checked 10/10 at T = 2 and 3,
  2026-12-05) and a pass does fewer LoRA launches. The core attention and GDN LoRAs stay (zero too): the loader
  refuses a core layer without them. `--keep-zero-loras` writes the old 854-tensor form (sha256 `42e92ec5...`, with
  identity router LoRAs padded on the coda for G9).
- Writes `loop_config.t_max` from the trainer's trained passes (3), and states `delta_rms_match`, `mixer_source:
  core_exit` and `s_hat_mode: rms_match` explicitly; records itself and the source's sha256 in `looper_export`.
- Drops `dflash_bridges.*` (never read), writes every tensor as F32, then checks the result.
- Refuses what the loop cannot serve: `loop_cd_omega` other than 0 (LoopCD), another mixer source or `s_hat_mode`,
  LoRA ranks that differ, a `mode` other than `gated_workspace`, a `t_max` that disagrees with the trained passes.

The result (458 tensors) must match the README's sha256 (`54c2ba01...`): the export is deterministic, byte for byte. The
`baseline-2` release also attaches the converted adapter (`looper-alesha_v3.safetensors` + `.json`), MIT, credited
to Jason Titus, with the MIT licence text beside it.

The mlx, sushi and `loop/` bundles in Jason's repository are for other engines; the loader does not read them.

**Known difference (entry rounding).** the loop's pass entry rounds to bf16 twice (after the state term and after the delta), where Jason's reference sidecar rounds once. Checked against his code (`MlxLoopedQwen4Adapter`) on his own per-T bundle, on real Qwen4-35B-A3B activations (2026-12-05, T = 2 and 3), the entry differs by up to 0.19 of its own update and up to 2.1e-3 of its output (rms). The mixers agree to within one bf16 rounding (>= 99.78% of elements exact) and the identity pads are exact. The same holds with or without the zero LoRAs stripped: the entry reads none.

## Run

Settings are environment variables of the server process (no YAML key reaches a plugin). They apply to every
`qwen4exp` model that process loads, so serve a stock `qwen4exp` model from a separate process.

| Variable | Meaning |
|---|---|
| `RADIANCE_LOOP_ADAPTER` | Path of `ckpt_final.safetensors` (its `ckpt_final.json` beside it). `off` or `none`: the stock model. Unset: `<home>/loop/ckpt_final.safetensors` if that file exists (`<home>` is the plugin home the server loaded `qwen4exp_fp8.so` from, e.g. `build/radiance_home`), otherwise the stock model. |
| `RADIANCE_LOOP_PASSES` | T, 1..8, default 2 (an adapter with no `RADIANCE_LOOP_PASSES` runs T = 2). T = 1 loads nothing (the stock model), for any adapter. Only 1..3 are checked against the reference. A multi-block adapter (below) takes its passes from its sidecar and ignores other values. |
| `RADIANCE_LOOP_BLOCK_PASSES` | `3,2`: each block's passes (1..8, one a block, in the sidecar's order), over the sidecar's or `RADIANCE_LOOP_PASSES`. A list of the wrong length is refused. |
| `RADIANCE_LOOP_ONEPASS` | `1` with `RADIANCE_LOOP_PASSES=1`: every block's LoRAs once on the real layers, no entry, mixer or extra pass (the T = 1 control). |
| `RADIANCE_LOOP_V4` | The loop's math: `1` v4 (every between-pass update RMS-matched), `0` alesha's. Unset: the sidecar's `delta_rms_match`. A sidecar without a boolean `delta_rms_match` is refused unless this is set, so **Qwen3.8-Flash-Next needs `RADIANCE_LOOP_V4=0`** (alesha's `ckpt_final.json` has no such key). Qwen4-35B-A3B: leave it unset (the exported sidecar says `true`). |
| `RADIANCE_LOOP_TAPS` | `pass0`: the DFlash2 drafter's taps inside a looped block read pass 0's stream. Default: each block's last pass's. |
| `RADIANCE_LOOP_CVEC` | `all` (default): a control vector's projection follows every pass's feed-forward write, as Strata does. `pass0`: pass 0 only. |
| `RADIANCE_LOOP_TMAX` | The slot cap `t_max` (unset: none, vLLM's rule; 3: Strata's). Matters only for T >= 4. |
| `RADIANCE_LOOP_FUSED_ROWS` | The tallest step (in rows) whose LoRA sites and mixers take `loopk`'s one-launch forms (`loop_lora_site`, `loop_expand`). Default 64. `0`: libr4d's `lora_shrink` / `lora_expand` pair at every height (the form every wider step takes). The two forms agree within one bf16 unit in the last place. |
| `RADIANCE_LOOP_PREFILL` | The forms of a step of more than 64 rows (prefill). Default on: a stacked site's output is expanded one module at a time, each run of columns against its own 16 columns of `t` (the same bytes as the zero-padded expand, less work), and a mixer is one tiled `loop_expand` (one rounding, as on a decode step) instead of `loop_scale_cols` + `lora_expand`. `0` or `off`: the padded expands and the two-launch mixer. `sites` / `mixer`: only that one of the two. |
| `RADIANCE_LOOP_ABLATE` | Debugging, timing only (**the output is wrong**): a comma list of `lora` (the blocks' hooks issue nothing), `fuse` (with `lora`: pass and coda layers keep the fused router and shared gate_up), `mix` (no mixers). What a step loses with each is that part's cost. The server prints a warning line. |
| `RADIANCE_LOOP_DUMP`, `RADIANCE_LOOP_DUMP_STEPS` | Debugging: dump the loop's junctions and LoRA sites of the first steps (raw bf16) to a directory. Slow; off unless set. |

```sh
export RADIANCE_HOME=$PWD/build/radiance_home
# Qwen3.8-Flash-Next, TP2
RADIANCE_LOOP_ADAPTER=~/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors \
RADIANCE_LOOP_PASSES=2 RADIANCE_LOOP_V4=0 \
build/bin/radiance --config ~/models/qfn-looper/qfn-tp2.yaml
# Qwen4-35B-A3B, TP1 (T = 1, 2 or 3)
RADIANCE_LOOP_ADAPTER=~/models/Looped-Qwen4-35B-A3B/derived/looper-alesha_v3.safetensors \
RADIANCE_LOOP_PASSES=2 \
build/bin/radiance --config ~/models/qwen4-35b-tp1.yaml
```

Jason's adapter was trained for T = 2 and 3 (`t_max` 3). T = 1 is the stock model. T >= 4 loads but is outside
its training and not tested here. Recommended: T = 3, on modest evidence. At `xhigh` (AIME 2025 + LiveCodeBench, 3
seeds) neither T = 2 nor T = 3 differs measurably from T = 1 (148 and 144 vs 147 of 210). On a 250-question sample at
`high`, T = 3 gains 2.8 points (95% CI -0.9 to +6.5, sign test p 0.035) and T = 2 does not (-0.4). T = 3 costs about
40% of the throughput (decode 262 -> 161 tok/s, 8 users 678 -> 397) and half the prefill speed; T = 1 (stock) stays
the fastest. The README's Status section has the tables.

`qfn-tp2.yaml`, `qfn-tp4.yaml` and `qwen4-35b-tp1.yaml` are ordinary Radiance configs for the containers; the
README's step 6 has all three in full, as measured, with every key explained. `qwen4-35b-tp1.yaml` is one card,
`tp: 1`, `max-num-seqs: 8`, `num-speculative-tokens: 7` (DFlash2 at a fixed depth), `max-model-len: 32768`,
`kv-cache-dtype: i8`, `checkpoint-slots: 32`, `mm-max-patches: 0`. The QFN configs: Both set `scheduler: load-timeout: 900s` (Radiance's default
is 120 s). TP4 with every expert resident differs from TP2 in `cards` (four), `tp: 4`, `placement: all_vram`,
`max-model-len: 131072` (about 7.8 GiB of KV cache a card, 8 sequences at 128K) and `host-pool-mib: 4096`; it needs
four 32 GiB cards.

The server log shows one line a rank when the loop is on (no such line: the stock model is running; check
`RADIANCE_LOOP_ADAPTER` and `RADIANCE_LOOP_PASSES`):

```
radiance: qwen4exp loop: rank 0: adapter ckpt_final.safetensors, T=2 (alesha math), layers [16, 32) + coda [32, 40), 139.1 MiB on the card, ...
radiance: qwen4exp loop: rank 0: adapter looper-alesha_v3.safetensors, T=2 (v4 math), layers [12, 28) + coda [28, 36), 132.1 MiB on the card, ...
radiance: qwen4exp loop: rank 0: adapter looper-alesha_v3.safetensors, T=3 (v4 math), layers [12, 28) + coda [28, 36), 164.8 MiB on the card, ...
```

At T = 1 it says `T=1: the stock graph, adapter not loaded`. With alesha's adapter the log also reports 9 of its
863 tensors never read (`dflash_bridges.*`, for another engine's drafter); that is expected.

The loader refuses a sidecar it would otherwise serve wrong, with a message that ends in a guard code (G1..G10): no
stated math (G3), a mixer source other than `core_exit` (G1), an `s_hat_mode` that does not fit the math (G2), a
slot cap that disagrees across `t_max`, `T_max` and `max_trained_passes` (G4), a non-F32 tensor (G5), LoRA pieces
missing or misshapen (G6, G7), more than one LoRA rank (G8), a missing coda router LoRA where the sidecar says one was
trained (G9). G10 counts tensors never read.

YAML notes:

- Where the config names its kernel libraries (`kernels:`), add `loopk` to the list. With no list every library in
  the home loads, `loopk` included.
- Keep the trunk and the KV resident (no KV streaming): the passes read layers 16..31's weights again behind layer 31.
- Draft depth at T = 2: `num-speculative-tokens: 4` with `draft-window: adaptive` and `draft-coupling: on`. A looped
  step costs about half more than a stock one while a draft round costs the same, so one draft more than the
  drafter's own 3 pays: +5% for a single stream, eight streams unchanged (depths 3 to 6 are level there).
  Speculation itself is checked at T = 2: its disagreements with a speculation-off run are the stock model's own
  (1.5% of positions, all near ties).
- `deterministic` pins placement and is slow with `placement: expert_tiered`; leave it off.
- A looped step always runs serially (the pipelined prefill step is switched off while the loop is on; at TP2 it is
  off anyway).

Costs: the adapter takes about 139 MiB a card for Qwen3.8-Flash-Next at T = 2 (TP2), and 109 MiB (T = 2) or 138 MiB
(T = 3) for Qwen4-35B-A3B (TP1, the stripped export; 132 / 165 MiB with `--keep-zero-loras`), as the load line reports. Qwen3.8-Flash-Next also takes `max-num-batched-tokens x
70,400` bytes of loop buffers a card (138 MiB at 2,048). Each extra pass binds 16 more layers in the KV groups (each
sequence's KV and delta-net state for those layers is held once more). Qwen4-35B-A3B's loop buffers: about 180 MiB a card at T = 2 or 3 (the load log's activation arena, 599 MiB at
T = 1, 780 MiB at T = 2 and 3, with the measured TP1 config).

## LoopCD (documented, not implemented)

LoopCD (the sidecar's `loop_cd_*` keys; "LoopCD-Hidden" in the loader's message) is an optional setting of the
reference loop, weighted by `loop_cd_omega`. Jason's model card reports T = 3 with LoopCD at omega 0.15 beside plain
T = 3, and his published sidecar has omega 0. This tree does not implement it, for either model (the Qwen3.8-Flash-Next
path refuses it too): the loader refuses an adapter whose `loop_cd_omega` is not 0, and the
exporter refuses to write one. Every T here is the plain loop (omega 0). Adding it would be loop-owned work in
`arch/qwen4exp_fp8/loop/`.

## Multi-block

An adapter may loop several blocks instead of one core. Its sidecar lists them in layer order:

```json
{"loop_config": {"blocks": [
   {"name": "b0", "core_start": 8,  "core_end": 16, "passes": 2},
   {"name": "b1", "core_start": 24, "core_end": 32, "passes": 2}],
  "coda_start": 32, "coda_lora_layers": 8, ...}}
```

- Block k's tensors are `blocks.{k}.workspace_entry.*`, `blocks.{k}.core_steps.{i}.mixer.*` and
  `blocks.{k}.core_steps.{i}.layer.<module>.*`; the coda stays `coda.{j}.*`, from `coda_start` (default: the last
  block's end). Without a `blocks` key the file is today's single block (no prefix), loaded exactly as before.
- Each block runs the loop over its own core with its own T, its own anchor (the stream entering it, behind the
  previous block's last pass) and its own slot folds (with its own T). A block of `passes: 1` has no entry or
  mixers: its LoRAs, if any, run once on the real layers (the one-pass mode, per block).
- Block k's pass p binds layer l under the virtual id `64 + off_k + (p - 1) n_k + (l - start_k)`, `off_k` the
  extra layers of the blocks before it, so the blocks' ranges follow one another. Each looping block costs one
  more `[max_tok, D]` anchor buffer (16 MiB at 2,048 rows); the other loop buffers are shared, sized for the
  largest block.
- Refused: blocks out of order or overlapping, a block from layer 0 or past the trunk, a per-layer embedding inside
  a block, a coda before the last block's end or past the trunk, and (with a vision tower) more than `n_layer` extra
  layers in all (`sum (T_k - 1) n_k`).
- The load line is followed by one line a block (range, T, virtual ids). DFlash2 taps inside a block read that
  block's last pass (`RADIANCE_LOOP_TAPS=pass0`: pass 0's); the MTP head is unchanged.

`arch/qwen4exp_fp8/loop/tests/make_random_adapter.py OUT --blocks 8-16x2,24-32x2 --coda 8` writes one.

## Refusal control vector (part of the project, off by default)

The vector is Radiance's shipped `data/vectors/qwen4exp-control-vector.{gguf,json}` (also in a built home's
`vectors/`). To serve it with the looped model:

- Place it as a sidecar beside the model: `<model stem>.control-vector.gguf` and `.control-vector.json`. A symlinked
  container in a folder of its own keeps the downloaded folder untouched. Make that folder outside the clone (an
  untracked folder inside it fails `loop-separation-check.sh --worktree`):

  ```sh
  mkdir -p ~/models/qfn-looper && cd ~/models/qfn-looper
  ln -s ~/models/qwen3.8-next-flash-iqr-v4/qwen3.8-next-flash-iqr-v4.rad .
  cp <clone>/data/vectors/qwen4exp-control-vector.gguf qwen3.8-next-flash-iqr-v4.control-vector.gguf
  cp <clone>/data/vectors/qwen4exp-control-vector.json qwen3.8-next-flash-iqr-v4.control-vector.json
  cp <clone>/data/vectors/LICENSE.qwen-community-1.0.txt .
  ```

  The YAML's `model:` then names the symlink by its absolute path (`/home/YOU/models/qfn-looper/qwen3.8-next-flash-iqr-v4.rad`).
- License: the vector is under the Qwen Community License 1.0, not Apache-2.0 (Radiance's `NOTICE`); keep the
  license file with every copy.

- Server: `control-vector: off` (loads the vector, every request starts without it). With no key the server's
  default is `disabled`, which declares no projection and refuses a request that asks for the vector.
- Per request: `"control_vector": true` turns it on for that request.
- With the loop on, the projection follows every pass's feed-forward write (`RADIANCE_LOOP_CVEC=all`, the default,
  as Strata does) or pass 0's only (`RADIANCE_LOOP_CVEC=pass0`).

## Layout

| Path | What |
|---|---|
| `arch/qwen4exp_fp8/loop/` | The loop module: adapter reader and folds (`loop_adapter.*`), types (`loop_qwen4exp.h`), declare, hooks and the step's layer walk (`loop_qwen4exp.inc.h`) |
| `arch/qwen4exp_fp8/loop/tests/` | `loop_graph_test` (CPU, fakes), `loop_graph_fingerprint` (no adapter == stock v2.6.0), `loop_module_test` (card), registered by `loop_tests.cmake` |
| `plugin/loopk/` | The kernel library: `loop_entry_pre`, `loop_scale_cols`, `loop_lora_site`, `loop_expand` (gfx12 device rows, each with a chained form the engine launches without a barrier where chaining is on; host reference rows that give the same bytes) |
| `arch/common/rad_loop_hook.h` | The hook type the shared blocks carry |
| `tools/loop-export/` | The adapter export (`export_looper.py`) and checker (`check_adapter.py`), Python 3 + numpy |
| `tools/loop-separation-check.sh` | Keeps all of the above separable from stock Radiance (below) |
| `.github/README.md` | The GitHub front page (GitHub shows it ahead of Radiance's root `README.md`, which stays stock): install, configs, results |
| `AGENTS.md` | A pointer for coding agents to the two loop docs (the root `README.md` is upstream's) |

Baseline 2 uses call sites in stock files, each line marked `LOOP`: the hook member and its calls in
`rad_block_gdn_q.h`, `rad_block_attn_gated_q.h`, `rad_block_moe_q.h`; the call sites in `qwen4exp_fp8.cpp`; one
registration line each in `CMakeLists.txt`, `arch/qwen4exp_fp8/CMakeLists.txt` and `tests/CMakeLists.txt`.
The HC-Cascade branch also changes the scheduler and batch ABI to stage reasoning-phase rows.

## Tests

```sh
cmake -S . -B build -DLOOP_TEST_ADAPTER=<ckpt_final.safetensors> -DLOOP_TEST_GOLDEN=<golden dir>   # on top of the README's step 3 options
cmake --build build
ctest --preset fast -R loop_               # the graph tests (fast tier)
ctest --preset gpu -R 'loop_module_test|loopk_v4_test'   # the module test and the v4 kernel test on a card
```

`loop_module_test` checks Qwen3.8-Flash-Next goldens, so run it with alesha's adapter and `RADIANCE_LOOP_V4=0` in the
environment (the loader refuses that sidecar without it).

Without `LOOP_TEST_ADAPTER` the looped cases skip and the fingerprint test checks the no-adapter build only.
`-DLOOP_TEST_MB_ADAPTERS=<a.safetensors>:<b.safetensors>` names multi-block adapters for the multi-block case
(and the fingerprint's "multi-block adapter at one pass is stock" variant); without it that case skips. The
goldens are written by the Python reference implementation (`loop_ref.py`), which is not in this repository yet;
without them `loop_module_test` skips.

## Separation check

Run `tools/loop-separation-check.sh` from Baseline 2 to verify its standalone plugin layout:

1. `git diff <base>..HEAD` (base: Radiance 2.6.0, upstream commit `63965a4e`, tag `v2.6.0`) touches only the allowed
   paths; every line added to a stock file carries a `LOOP` marker; it prints each file's changed-line counts.
2. `--overlay --stock-home DIR --stock-bin FILE --config YAML` (or `RADIANCE_STOCK=<stock 2.6.0 checkout with a
   build>` in place of the first two): this build's `qwen4exp_fp8.so` and `loopk.so` placed into a copy of an
   unmodified Radiance 2.6.0 home, run by the unmodified 2.6.0 binary, load and serve a request. A stock checkout
   comes from this clone: `git worktree add ../radiance-2.6.0 63965a4e`, then build it there with the README's step 3
   commands.

```sh
tools/loop-separation-check.sh                # (1) on the commits, no card needed
tools/loop-separation-check.sh --worktree     # (1) on uncommitted changes and untracked files, before a commit
RADIANCE_STOCK=../radiance-2.6.0 tools/loop-separation-check.sh --overlay --config ~/models/qwen4-35b-tp1.yaml   # (1) + (2)
```

Any `RADIANCE_LOOP_*` variable in the environment reaches the overlay's server, so (2) can run looped. The exit
status is 0 only when every check run passes.

The edits to stock files come to 53 lines (41 added, 12 removed) against 2.6.0, in 7 files.

## Rebasing

The loop is merged onto each new Radiance release; the stock files carry only `LOOP`-marked hooks, so a merge
conflicts only where upstream changed those lines. Re-apply the hook on top of upstream's new code, keep the loop's
logic in loop-owned files, and run the separation check and `loop_graph_fingerprint` (T = 1 must equal the new stock
release) before committing. Update the base commit in `tools/loop-separation-check.sh` and `LOOP_TEST_STOCK_REF` in
`arch/qwen4exp_fp8/loop/tests/loop_tests.cmake`.

**The held hyper-connection write (Radiance 2.6.0).** 2.6.0 fuses a hyper-connection's write into the next
connection's read (`hc_write_read` in `rad_block_hc.h`): on a decode step (up to 16 rows, e4m3 HC mix, no all-reduce)
the step body in `qwen4exp_fp8.cpp` holds each write back and lets the next layer's read perform it, and its
`wflush` performs a held write on its own. The loop does its own stream work between layers (the anchor copy, a
pass's entry, the mixers, the junction dumps), outside any connection, so a held write must land first. In
`arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h`, the body's layer loop calls `LoopWalk::next(wflush)`, which calls
`wflush` when `junction()` is true:

- in every extra pass (a mixer sits in front of every core layer),
- at a looped block's last real layer (the next thing is pass 1's entry),
- at the layer in front of an anchor (the anchor copies the stream entering a block),
- before every layer while `RADIANCE_LOOP_DUMP` is on.

With the loop off (no adapter, or T = 1) `junction()` is always false and nothing extra is flushed: the stock 2.6.0
graph, and T = 1 stays token-identical to stock. Within the real layers between junctions the fusion is stock's. A
missed junction shows on decode only (prefill steps are above 16 rows and unfused): output splits from the correct
loop within a few tokens. The fused write and read is not bit-exact with a separate write and read, even in stock, so
2.6.0's tokens differ from earlier releases' at near-ties; compare across engine versions by score, not by token.

A future upstream change of the same kind (work deferred from one layer into the next) needs the same treatment:
find where the body defers, and flush at the loop's junctions.
