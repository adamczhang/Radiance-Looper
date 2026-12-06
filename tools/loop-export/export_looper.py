# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Adam Zhang
# Copyright (c) 2026 Jason Titus
# See LICENSE in this folder.
"""export_looper.py: an alesha-v3 loop checkpoint -> exactly what the Radiance Looper loads.

Input: `ckpt_*_alesha_v3.safetensors` + its `.json`, written by upstream
`LoopedQwen4Exp.save_alesha_v3_checkpoint` (jasontitus/loopedqwen-next, `src/looped_qwen_next/model.py`). Keys, LoRA layout ([r, in] / [out, r]), the 1 + w norm gains, flattened gates and alpha / r
already match the Looper. What this adds or refuses (the Looper's guards G1-G10, docs/LOOP.md):

  writes   loop_config.t_max = loop_config.max_trained_passes (= T_max wherever stated) = the trainer's
           max trained passes, or null everywhere for no cap: the guards build refuses any disagreement,
           a number against null included (G4, loop_adapter.cpp); and
           delta_rms_match / mixer_source core_exit / s_hat_mode explicitly on every export, the
           one-pass control included (G3, G1, G2: loop_adapter.cpp)
  pads     a zero mixer in front of every core layer the trainer had none (the Looper needs all of
           them); exactly the identity in alesha and v4 math (checked at every export,
           verify_zero_mixer_identity)
  drops    dflash_bridges.* (never read); the entry and mixers of a one-pass control (--one-pass)
  strips   by default, LoRAs that add exactly nothing (B and deltas all 0): the whole coda (then
           coda_lora_layers 0), all core router LoRAs (then router_lora_rank 0, lora_moe_router false) and all
           core shared-expert LoRAs, each group only when all of it is zero (strip_zero_loras;
           --keep-zero-loras keeps them). Attention / GDN core LoRAs stay: the Looper requires them
  sets     coda_lora_layers 0 when the trainer saved no coda LoRA (else the Looper refuses "missing")
  pads     a zero router LoRA (B = 0: the identity) on every coda layer when the core router was trained
           (router_lora_rank > 0) but the coda router was not (coda_router_lora_rank 0, upstream's default):
           the guards build then refuses a coda layer without mlp.gate (G9)
  refuses  mixer_source != core_exit; s_hat_mode not the Looper's for the math (v4: rms_match, alesha:
           mul_ref_rms); router / coda / coda-router LoRA rank != lora_rank; loop_cd_omega != 0;
           no delta_rms_match key; mode != gated_workspace; a t_max that disagrees with the trained passes
Then it runs check_adapter on the result and fails on any error.

Usage: python3 tools/loop-export/export_looper.py SRC_alesha_v3.safetensors OUT.safetensors
           [--base-config CFG] [--one-pass] [--allow-drop-loop-cd] [--keep-zero-loras]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import looper_ref  # noqa: E402
from check_adapter import LOOPER_REV, Report, check  # noqa: E402
from geometry import Geometry, Layout  # noqa: E402
from st_io import read_st, sidecar_path, write_st  # noqa: E402

TOOL = "qwen4loop.export_looper v1"
MIXER_KEYS = ("norm.weight", "mix_a", "mix_b", "gamma", "delta_kappa")
MIXER_SLOTS = ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem")


class ExportError(ValueError):
    pass


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _posnum(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0


def _order(name: str):
    """workspace_entry, then core steps (mixer before layer) by index, then the coda, then the rest."""
    parts = name.split(".")
    if parts[0] == "workspace_entry":
        return (0, 0, 0, name)
    if parts[0] == "core_steps":
        return (1, int(parts[1]), 0 if parts[2] == "mixer" else 1, name)
    if parts[0] == "coda":
        return (2, int(parts[1]), 0, name)
    return (3, 0, 0, name)


def zero_mixer(D: int, R: int, S: int) -> Dict[str, np.ndarray]:
    """A mixer that is the identity: gamma = delta_kappa = 0 (and every slot term 0), so
    alesha: x * (1 + 0) + 0 * d = x;  v4: x * (1 + tanh 0) + tanh(0) * rms_match(d, x) = x,
    with d = Mb Ma gn(m) = 0 (zero mix_a / mix_b), so rms_match(0, x) = 0 * rms(x) / sqrt(eps) = 0 (finite).
    norm.weight 1 is the plain gain of upstream's fresh zero-centred weight."""
    z = {"norm.weight": np.ones(D, np.float32), "mix_a": np.zeros((R, D), np.float32),
         "mix_b": np.zeros((D, R), np.float32), "gamma": np.zeros(D, np.float32),
         "delta_kappa": np.zeros(D, np.float32)}
    if S > 0:
        z.update({k: np.zeros((S, D), np.float32) for k in MIXER_SLOTS})
    return z


def verify_zero_mixer_identity(D: int, R: int, S: int, hc: int, seed: int = 0) -> None:
    """Both maths, every (T, p) up to T=3: the Looper reference returns x bit for bit."""
    rng = np.random.default_rng(seed)
    t = {f"core_steps.0.mixer.{k}": v for k, v in zero_mixer(D, R, S).items()}
    x = rng.standard_normal((5, D), dtype=np.float32) * np.float32(3.0)
    m = rng.standard_normal((5, D), dtype=np.float32)
    for v4 in (False, True):
        c = looper_ref.RefConfig(hc=hc, hidden=D // hc, v4=v4)
        for T, p in ((2, 1), (3, 1), (3, 2)):
            y = looper_ref.mixer(t, 0, x, m, c, T, p)
            if not np.array_equal(y, x):
                raise ExportError(f"zero mixer is not the identity (v4={v4}, T={T}, p={p})")


_LORA_PARTS = (".lora_a", ".lora_b", ".pass_delta", ".rem_delta")
_CORE_OPTIONAL = re.compile(r"^core_steps\.\d+\.layer\.mlp\.(gate|shared_expert\.(gate|up|down)_proj)$")


def _all_zero(t: Dict[str, np.ndarray], pre: str) -> bool:
    """The module adds exactly nothing: lora_b and any per-pass deltas are all exactly 0."""
    return all(not np.any(t[pre + s]) for s in (".lora_b", ".pass_delta", ".rem_delta") if pre + s in t)


def strip_zero_loras(t: Dict[str, np.ndarray], lc: dict, notes: List[str]) -> None:
    """Drop LoRAs that add exactly nothing (B and deltas all 0), where the Looper can do without them:
    - the whole coda, when every coda LoRA is zero -> coda_lora_layers 0 (the coda layers then run once
      as stock layers, with the fused router and shared gate_up);
    - every core router (mlp.gate) LoRA, when all of them are zero -> lora_moe_router false,
      router_lora_rank 0 (G9 then asks for none; the Looper fills a zero router site itself);
    - every core shared-expert LoRA, when all of them are zero (optional per layer in the Looper).
    Attention and GDN core LoRAs stay even when zero: the Looper refuses a core layer without them
    (loop_qwen4exp.inc.h, 'self_attn.q_proj missing' / 'linear_attn.in_proj_qkv missing'). Each group
    is all or nothing, so a partly trained group is never split. Same tokens as the unstripped export
    (B = 0 makes every dropped site the identity); fewer LoRA launches at every pass."""
    mods = sorted({k[: -len(".lora_a")] for k in t if k.endswith(".lora_a")})

    def drop(group: List[str]) -> int:
        n = 0
        for pre in group:
            for s in _LORA_PARTS:
                n += t.pop(pre + s, None) is not None
        return n

    coda = [m for m in mods if m.startswith("coda.")]
    if coda and all(_all_zero(t, m) for m in coda) and not any(
            k.startswith("coda.") and not k.endswith(_LORA_PARTS) for k in t):
        n = drop(coda)
        notes.append(f"stripped the zero coda ({n} tensors): coda_lora_layers {lc.get('coda_lora_layers')} -> 0")
        lc.update(coda_lora_layers=0, coda_lora_rank=0, coda_router_lora_rank=0)
        lc.pop("zero_coda_routers_added", None)
    routers = [m for m in mods if _CORE_OPTIONAL.match(m) and m.endswith(".mlp.gate")]
    if routers and all(_all_zero(t, m) for m in routers):
        n = drop(routers)
        notes.append(f"stripped {len(routers)} zero core router LoRAs ({n} tensors): router_lora_rank "
                     f"{lc.get('router_lora_rank')} -> 0")
        lc.update(lora_moe_router=False, router_lora_rank=0)
    shared = [m for m in mods if _CORE_OPTIONAL.match(m) and ".shared_expert." in m]
    if shared and all(_all_zero(t, m) for m in shared):
        n = drop(shared)
        notes.append(f"stripped {len(shared)} zero core shared-expert LoRAs ({n} tensors)")


def export(src: str | Path, out: str | Path, *, geom: Optional[Geometry] = None, layout: Optional[Layout] = None,
           one_pass: Optional[bool] = None, allow_drop_loop_cd: bool = False, strip_zero: bool = True) -> Report:
    src, out = Path(src), Path(out)
    geom = geom or Geometry()
    D = geom.wide
    meta = json.loads(sidecar_path(src).read_text(encoding="utf-8"))
    lc = dict(meta.get("loop_config", meta))
    notes: List[str] = []
    if one_pass is None:
        one_pass = bool(layout.one_pass) if layout else bool(lc.get("one_pass_only", False))

    # ---- refusals: settings the Looper does not implement or never reads
    if lc.get("mode", "gated_workspace") != "gated_workspace":
        raise ExportError(f"mode {lc.get('mode')!r}: the Looper serves only gated_workspace")
    if "delta_rms_match" not in lc or not isinstance(lc["delta_rms_match"], bool):
        raise ExportError("no boolean delta_rms_match in the checkpoint: the math (v4 or alesha) is unknown")
    v4 = lc["delta_rms_match"]
    # G1 / G2 refuse at load whatever the pass count (the one-pass control too), so every export states them.
    if lc.get("mixer_source") != "core_exit":
        raise ExportError(f"mixer_source {lc.get('mixer_source')!r}: the Looper implements only core_exit "
                          "(train with --mixer-source core_exit)")
    want = "rms_match" if v4 else "mul_ref_rms"
    if lc.get("s_hat_mode") != want:
        raise ExportError(f"s_hat_mode {lc.get('s_hat_mode')!r}: the Looper's {'v4' if v4 else 'alesha'} entry "
                          f"is {want}")
    lc.update(delta_rms_match=bool(v4), mixer_source="core_exit", s_hat_mode=want)     # G3, G1, G2: explicit
    r = int(lc["lora_rank"])
    for key in ("coda_lora_rank", "router_lora_rank", "coda_router_lora_rank"):
        v = lc.get(key)
        if v not in (None, 0, r):
            raise ExportError(f"{key} = {v} != lora_rank {r}: the Looper takes every LoRA at lora_rank")
    cd = float(lc.get("loop_cd_omega", 0.0) or 0.0)
    if cd != 0.0:
        if not allow_drop_loop_cd:
            raise ExportError(f"loop_cd_omega = {cd}: the Looper refuses LoopCD (SFT never trains it; "
                              "--allow-drop-loop-cd sets it 0)")
        lc["loop_cd_omega"] = 0.0
        notes.append(f"loop_cd_omega {cd} -> 0 (inference-only LoopCD dropped)")
    mtp, top = lc.get("max_trained_passes"), meta.get("T_max")
    if mtp is not None and top is not None and int(mtp) != int(top):
        raise ExportError(f"max_trained_passes {mtp} != T_max {top}")
    trained = int(mtp if mtp is not None else top) if (mtp is not None or top is not None) else None
    if "t_max" in lc and lc["t_max"] is not None and trained is not None and int(lc["t_max"]) != trained:
        raise ExportError(f"loop_config.t_max {lc['t_max']} != trained passes {trained}")
    if trained is None and "t_max" not in lc:
        raise ExportError("neither max_trained_passes nor T_max nor t_max: the slot cap is unknown")
    cap = trained if trained is not None else lc["t_max"]
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, float))):
        raise ExportError(f"t_max {cap!r} is not a number or null")
    cap = None if cap is None else int(cap)
    # G4 refuses any disagreement among t_max, T_max and max_trained_passes (a number against null included):
    # all state the one cap (null: no cap).
    lc["t_max"] = lc["max_trained_passes"] = cap

    # ---- tensors
    st = read_st(src)
    if st.skipped:
        raise ExportError(f"non-F32 tensors in the checkpoint: {sorted(st.skipped)[:4]}")
    t: Dict[str, np.ndarray] = {}
    for name in st.shapes:
        if name.startswith("dflash_bridges."):
            notes.append(f"dropped {name}")
            continue
        t[name] = st.get(name)
    cs, ce = int(lc["core_start"]), int(lc["core_end"])
    n = ce - cs
    if not any(k.startswith("coda.") for k in t) and int(lc.get("coda_lora_layers", 0)):
        notes.append(f"no coda LoRA saved: coda_lora_layers {lc['coda_lora_layers']} -> 0")
        lc["coda_lora_layers"] = 0
    if layout and (cs, ce, int(lc.get("coda_lora_layers", 0))) != (layout.core_start, layout.core_end,
                                                                     layout.coda_layers):
        raise ExportError(f"checkpoint core [{cs}, {ce}) coda {lc.get('coda_lora_layers')} is not layout "
                          f"{layout.name}'s [{layout.core_start}, {layout.core_end}) coda {layout.coda_layers}")
    if strip_zero:
        strip_zero_loras(t, lc, notes)
    # G9: router_lora_rank > 0 makes the Looper refuse every layer site without mlp.gate, the coda's included
    # (loop_qwen4exp.inc.h). Upstream trains the coda router only with
    # --coda-gate-lora-rank (default 0), so its coda has none: write the zero LoRA the Looper used to fill in
    # itself (B = 0: the router logits are unchanged, exactly).
    rr, crr, ncoda = lc.get("router_lora_rank"), lc.get("coda_router_lora_rank"), int(lc.get("coda_lora_layers", 0))
    if _posnum(rr) and not _posnum(crr) and ncoda:
        c0 = int(lc.get("coda_start", ce))
        added = []
        for j in range(ncoda):
            pre = f"coda.{j}.mlp.gate"
            if pre + ".lora_a" in t or pre + ".lora_b" in t:
                continue
            n_in, n_out = geom.module_shapes(c0 + j)["mlp.gate"]
            t[pre + ".lora_a"] = np.zeros((r, n_in), np.float32)
            t[pre + ".lora_b"] = np.zeros((n_out, r), np.float32)
            added.append(c0 + j)
        if added:
            lc["zero_coda_routers_added"] = added
            notes.append(f"zero coda router LoRAs (identity) added at layers {added} (G9)")

    if one_pass:
        drop = [k for k in t if k.startswith("workspace_entry.") or ".mixer." in k]
        for k in drop:
            del t[k]
        if drop:
            notes.append(f"one-pass control: dropped {len(drop)} entry/mixer tensors (served with "
                         "RADIANCE_LOOP_PASSES=1 RADIANCE_LOOP_ONEPASS=1)")
        lc["one_pass_only"] = True
        lc["mixer_layers"] = []
    else:
        have = sorted({int(k.split(".")[1]) for k in t if k.startswith("core_steps.") and ".mixer." in k})
        if not have:
            raise ExportError("no cross-pass mixer in the checkpoint")
        ref = f"core_steps.{have[0]}.mixer."
        R = t[ref + "mix_a"].shape[0]
        S = t[ref + "gamma_pass"].shape[0] if ref + "gamma_pass" in t else 0
        missing = [i for i in range(n) if i not in have]
        if missing:
            verify_zero_mixer_identity(D, R, S, geom.hc)
            for i in missing:
                for k, v in zero_mixer(D, R, S).items():
                    t[f"core_steps.{i}.mixer.{k}"] = v
            lc["zero_mixers_added"] = [cs + i for i in missing]
            notes.append(f"zero mixers (identity) added at layers {[cs + i for i in missing]}")
        lc["mixer_layers"] = list(range(cs, ce))

    # ---- provenance the loader ignores
    S_all = next((v.shape[0] for k, v in t.items() if k.endswith(".g_state_pass")), None)
    lc.update({"arch": "qwen4_moe", "hidden_size": geom.hidden, "hc_mult": geom.hc, "norm_eps": geom.norm_eps,
               "slots": S_all, "T": trained})
    lc.pop("engram_rule", None)
    out_meta = {k: v for k, v in meta.items() if k not in ("loop_config", "sha256", "num_tensors", "num_parameters")}
    for d in (out_meta, lc):                     # G4 reads T_max at the top level, else in loop_config
        if "T_max" in d:
            d["T_max"] = cap
    ordered = sorted(t, key=_order)
    # Atomic: both files land under temporary names, then the sidecar and the tensors are renamed; a kill in
    # between leaves a sidecar whose sha256 does not match, which check_adapter refuses.
    tmp_st = out.with_name(out.name + ".tmp")
    tmp_js = out.with_name(out.name + ".json.tmp")
    write_st(tmp_st, [(k, t[k]) for k in ordered], metadata={"format": "alesha-v3", "looper_export": TOOL})
    out_meta.update({
        "loop_config": lc,
        "sha256": _sha256(tmp_st),
        "num_tensors": len(t),
        "num_parameters": int(sum(v.size for v in t.values())),
        "looper_export": {"tool": TOOL, "looper": LOOPER_REV, "source": src.name, "source_sha256": _sha256(src),
                          "notes": notes},
    })
    tmp_js.write_text(json.dumps(out_meta, indent=2) + "\n", encoding="utf-8")
    tmp_js.replace(sidecar_path(out))
    tmp_st.replace(out)

    rep = check(out, geom, layout=layout, onepass=True if one_pass else None, expect_math="v4" if v4 else "alesha")
    rep.config["notes"] = notes
    return rep


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--base-config", default=None)
    ap.add_argument("--one-pass", action="store_true", help="the T=1 control: drop entry/mixers")
    ap.add_argument("--allow-drop-loop-cd", action="store_true")
    ap.add_argument("--keep-zero-loras", action="store_true",
                    help="keep the all-zero coda / router / shared-expert LoRAs (the pre-strip export; same tokens, "
                         "slower: the Looper runs and unfuses every LoRA site it is given)")
    a = ap.parse_args(argv)
    try:
        rep = export(a.src, a.out, geom=Geometry.from_path(a.base_config), one_pass=True if a.one_pass else None, allow_drop_loop_cd=a.allow_drop_loop_cd,
                     strip_zero=not a.keep_zero_loras)
    except ExportError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    for note in rep.config.get("notes", []):
        print("note:", note)
    for p in rep.problems:
        print(p)
    print(f"{'OK' if rep.ok else 'FAIL'}: {a.out} ({rep.n_tensors} tensors)")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
