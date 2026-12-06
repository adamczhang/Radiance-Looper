# loop-export

Converts a loop adapter in the `alesha_v3` checkpoint layout (`ckpt_*_alesha_v3.safetensors` + its `.json`) into the
exact form the Radiance Looper loads, then checks the result against the loader's rules (guards G1-G10, see
[`docs/LOOP.md`](../../docs/LOOP.md)). Python 3 and numpy only; no torch, no GPU. It takes under a second.

```sh
python3 tools/loop-export/export_looper.py \
    ~/models/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors \
    ~/models/Looped-Qwen4-35B-A3B/derived/looper-alesha_v3.safetensors
```

For Jason Titus's Looped-Qwen4-35B-A3B at revision `7b08957d` this writes `looper-alesha_v3.safetensors` with sha256
`54c2ba011de23d60f5e1b0a492d0ee2e90ac0562d4aa6e96ee7891b138e91e61` (458 tensors) and its `looper-alesha_v3.json`
sidecar, and prints:

```
note: stripped the zero coda (124 tensors): coda_lora_layers 8 -> 0
note: stripped 16 zero core router LoRAs (64 tensors): router_lora_rank 16 -> 0
note: stripped 48 zero core shared-expert LoRAs (192 tensors)
note: zero mixers (identity) added at layers [12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25, 26]
WARN  lora.zero_router: 16 layer(s) have no router (mlp.gate) LoRA: zero LoRAs there  [LI:641-647, 1050-1054]
OK: .../looper-alesha_v3.safetensors (458 tensors)
```

What it does:

- **Writes** `loop_config.t_max` = `max_trained_passes` = `T_max` (the trained passes; one value everywhere, or null
  for no cap), and states `delta_rms_match`, `mixer_source: core_exit` and `s_hat_mode` explicitly.
- **Pads** an identity mixer (gates and slot terms 0) in front of every core layer that has none, and an identity
  (B = 0) router LoRA on every coda layer when the core router LoRA was trained but the coda's was not. The identity
  is checked in both maths at every export.
- **Strips** (default) LoRAs that add exactly nothing (B and per-pass deltas all 0): the whole coda (then
  `coda_lora_layers` 0), all core router LoRAs (then `router_lora_rank` 0, `lora_moe_router` false) and all core
  shared-expert LoRAs, each group only when all of it is zero. Same tokens, fewer LoRA launches a pass. Core attention
  and GDN LoRAs stay: the loader requires them. `--keep-zero-loras` keeps everything (the earlier 854-tensor export,
  sha256 `42e92ec5...`).
- **Drops** `dflash_bridges.*` (never read). With `--one-pass`, drops the entry and mixers (a T = 1 control adapter).
- **Refuses** a mode other than `gated_workspace`, a missing `delta_rms_match`, another mixer source or `s_hat_mode`,
  LoRA ranks that differ, `loop_cd_omega` other than 0 (LoopCD is not implemented; `--allow-drop-loop-cd` sets it 0),
  non-F32 tensors, and a `t_max` that disagrees with the trained passes.
- Writes both files under temporary names and renames them at the end, then runs `check_adapter.py` on the result.

Options: `--base-config CONFIG.json|MODEL_DIR` reads the model geometry from a Hugging Face config (default:
Qwen4-35B-A3B's built in); `--one-pass`; `--allow-drop-loop-cd`; `--keep-zero-loras`.

`check_adapter.py ADAPTER.safetensors [--base-config ...] [--core START END --coda N] [--passes T] [--onepass]
[--expect-math v4|alesha] [--json]` checks an adapter on its own: exit status 1 on any error. It is stricter than the
loader in a few places (it refuses unread tensors, which the loader only counts, and requires the sidecar to state the
math, which `RADIANCE_LOOP_V4` can supply at load).

Files: `export_looper.py` (the export), `check_adapter.py` (the checks), `geometry.py` (layer geometry and LoRA site
shapes), `st_io.py` (safetensors read and write, numpy), `looper_ref.py` (the loader's mixer math, for the identity
check).
