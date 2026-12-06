# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Adam Zhang
# Copyright (c) 2026 Jason Titus
# See LICENSE in this folder.
"""check_adapter.py: everything the Radiance Looper refuses, plus everything it accepts silently and
computes wrong, for one adapter file. Exit status 1 on any error.

Mirrors the Radiance Looper's loader (guards G1-G10, docs/LOOP.md):
  LA = arch/qwen4exp_fp8/loop/loop_adapter.cpp     (file, header, sidecar, guards G1-G9, folds)
  LH = arch/qwen4exp_fp8/loop/loop_adapter.h       (Config defaults, the math)
  LI = arch/qwen4exp_fp8/loop/loop_qwen4exp.inc.h  (loop_resolve refusals, per-site checks, G9 per layer, G10)
Each check cites the place it mirrors (line numbers as of the loader it was written against), and the guard (G1-G10) when it is one. Checks marked [contract]
are stricter than the Looper: the Looper accepts (or only warns about) what they refuse or flag:
the sidecar's sha256, the expected math, an absent mixer_source / s_hat_mode (warnings), the upstream
gate_lora_rank keys, sparse mixer_layers, and unread tensors (G10: the Looper warns, this refuses).
The Looper's RADIANCE_LOOP_V4 override (G3) is not modelled: the sidecar must state the math.

Usage:
  python3 tools/loop-export/check_adapter.py ADAPTER.safetensors [--base-config CONFIG_OR_MODEL_DIR]
      [--core START END --coda N] [--passes T] [--onepass]
      [--expect-math v4|alesha] [--json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import Geometry, Layout  # noqa: E402
from st_io import AdapterFormatError, StFile, read_st, sidecar_path  # noqa: E402

LOOPER_REV = "Radiance Looper loader, guards G1-G10"
MAX_PASSES = 8                 # LI:131, LI:178


@dataclass
class Problem:
    level: str        # "error" | "warn"
    code: str
    msg: str
    ref: str = ""

    def __str__(self) -> str:
        return f"{self.level.upper():5s} {self.code}: {self.msg}" + (f"  [{self.ref}]" if self.ref else "")


@dataclass
class Block:
    prefix: str
    core_start: int
    core_end: int
    passes: int = 0

    @property
    def n(self) -> int:
        return self.core_end - self.core_start


@dataclass
class Report:
    problems: List[Problem]
    config: Dict
    n_tensors: int

    @property
    def errors(self) -> List[Problem]:
        return [p for p in self.problems if p.level == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors


class _Ctx:
    def __init__(self) -> None:
        self.problems: List[Problem] = []

    def err(self, code: str, msg: str, ref: str = "") -> None:
        self.problems.append(Problem("error", code, msg, ref))

    def warn(self, code: str, msg: str, ref: str = "") -> None:
        self.problems.append(Problem("warn", code, msg, ref))


def _num(lc: dict, key: str, default):
    """LA:138-141: a key is read only if it is a JSON number; anything else keeps the default."""
    v = lc.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else default


def _intish(ctx: _Ctx, lc: dict, key: str) -> None:
    v = lc.get(key)
    if isinstance(v, float) and not v.is_integer():
        ctx.err("sidecar.non_integer", f"`{key}` = {v} is truncated to {int(v)} by the loader's (int) cast", "LA:142-151")


def st_has_prefix(st: StFile, pf: str) -> bool:
    """Adapter::has_prefix (LA:485-488)."""
    return any(n.startswith(pf) for n in st.shapes)


def _lora_shape(st: StFile, prefix: str) -> Optional[Tuple[int, int, int]]:
    """fold_lora's `ok` (LA:505-509): lora_a [r, in] and lora_b [out, r], both 2-D, with matching r."""
    a, b = st.shapes.get(prefix + ".lora_a"), st.shapes.get(prefix + ".lora_b")
    if a is None or b is None or len(a) != 2 or len(b) != 2 or b[1] != a[0]:
        return None
    return a[0], a[1], b[0]        # r, in, out


_SLOT_VECS = (("g_state_base", "g_state_pass", "g_state_rem"), ("g_mix_base", "g_mix_pass", "g_mix_rem"),
              ("gamma", "gamma_pass", "gamma_rem"), ("delta_kappa", "dkappa_pass", "dkappa_rem"))
_SHARED = ("mlp.shared_expert.gate_proj.lora_a", "mlp.shared_expert.up_proj.lora_a")


def _tensor_guards(ctx: "_Ctx", st: StFile, router_required: bool) -> None:
    """tensor_guards_impl (LA:276-341) over every tensor name: G6, G7, G9's file part. The Looper refuses at
    the first; this reports each pair once."""
    names = sorted(st.shapes)
    seen: Set[str] = set()
    # G6 (LoRA gates, LA:283-298): <mod>.pass_delta / .rem_delta as a pair, each [S, r] beside <mod>.lora_a.
    for n in names:
        for suf, osuf in ((".pass_delta", ".rem_delta"), (".rem_delta", ".pass_delta")):
            if not n.endswith(suf):
                continue
            base = n[: -len(suf)]
            if base in seen:
                continue
            seen.add(base)
            other, a = base + osuf, st.shapes.get(base + ".lora_a")
            if other not in st.shapes:
                ctx.err("lora.slots", f"{n} has no {other}: refused (G6)", "LA:290")
            elif a is None:
                ctx.err("lora.slots", f"{n}: no {base}.lora_a beside it: refused (G6)", "LA:291")
            else:
                s, o = st.shapes[n], st.shapes[other]
                if (len(s) != 2 or len(o) != 2 or s[0] != o[0] or s[0] < 1 or len(a) != 2
                        or s[1] != a[0] or o[1] != a[0]):
                    ctx.err("lora.slots", f"{n} {list(s)} / {other} {list(o)}: both must be "
                            f"[S, {a[0] if len(a) == 2 else 'r'}]: refused (G6)", "LA:292-296")
    # G6 (slot vectors, LA:299-319): <base> [D] with <pass> / <rem> [S, D] as a pair.
    for n in names:
        for t in _SLOT_VECS:
            for w in (1, 2):
                suf = "." + t[w]
                if not n.endswith(suf):
                    continue
                pf = n[: len(n) - len(suf) + 1]
                other, base = pf + t[3 - w], pf + t[0]
                if base in seen:
                    continue
                seen.add(base)
                if other not in st.shapes:
                    ctx.err("slots.shape", f"{n} has no {other}: refused (G6)", "LA:310")
                elif base not in st.shapes:
                    ctx.err("slots.shape", f"{n}: no {base} beside it: refused (G6)", "LA:311")
                else:
                    s, o, b = st.shapes[n], st.shapes[other], st.shapes[base]
                    if (len(b) != 1 or len(s) != 2 or len(o) != 2 or s[0] != o[0] or s[0] < 1
                            or s[1] != b[0] or o[1] != b[0]):
                        ctx.err("slots.shape", f"{n} {list(s)} / {other} {list(o)} beside {base} {list(b)}: the "
                                "slot terms must be [S, D]: refused (G6)", "LA:312-316")
    # G7 (LA:320-330): the shared expert's gate and up LoRAs feed one fused gate_up site: both or neither.
    for n in names:
        for k, pr in enumerate(_SHARED):
            if n.endswith(pr):
                other = n[: -len(pr)] + _SHARED[1 - k]
                if other not in st.shapes:
                    ctx.err("lora.shared_pair", f"{n} has no {other}: the shared gate/up LoRAs come as a pair: "
                            "refused (G7)", "LA:320-330")
    # G9 file part (LA:331-339): the sidecar says a router LoRA was trained, the file carries none.
    if router_required and not any(n.endswith("mlp.gate.lora_a") for n in names):
        ctx.err("router.missing", "the sidecar's router_lora_rank says a router LoRA was trained, but no "
                "`mlp.gate.lora_a` is in the file: refused (G9)", "LA:266-267, 331-339")


def check(st_path: str | Path, geom: Optional[Geometry] = None, *, layout: Optional[Layout] = None,
          passes: Optional[int] = None, onepass: Optional[bool] = None,
          expect_math: Optional[str] = None, check_finite: bool = True) -> Report:
    """Every refusal of the Looper's loader for this adapter on this model, and every silent misread.

    passes: RADIANCE_LOOP_PASSES (default: the layout's, else 2). onepass: RADIANCE_LOOP_ONEPASS=1 with T=1
    (default: the layout's one_pass). expect_math: "v4" / "alesha" / None (whatever the sidecar says).
    """
    geom = geom or Geometry()
    ctx = _Ctx()
    D = geom.wide
    used: Set[str] = set()

    # ---- the file (LA:352-404)
    try:
        st = read_st(st_path)
    except (AdapterFormatError, OSError) as e:
        ctx.err("file", str(e), "LA:361-404")
        return Report(ctx.problems, {}, 0)
    for name, dt in st.skipped.items():
        ctx.err("file.non_f32", f"{name} is {dt}: the adapter must be F32 throughout: refused (G5)",
                "LA:390-394")

    # ---- the sidecar (LA:406-443)
    sc = sidecar_path(st_path)
    if not sc.exists():
        ctx.err("sidecar.missing", f"{sc}: no sidecar (the loader refuses: no silent defaults)", "LA:412-413")
        return Report(ctx.problems, {}, len(st.shapes))
    try:
        root = json.loads(sc.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        ctx.err("sidecar.json", f"{sc}: not JSON ({e})", "LA:417")
        return Report(ctx.problems, {}, len(st.shapes))
    if not isinstance(root, dict):
        ctx.err("sidecar.json", f"{sc}: not a JSON object", "LA:417")
        return Report(ctx.problems, {}, len(st.shapes))
    lc = root.get("loop_config")
    if not isinstance(lc, dict):
        lc = root                                                           # LA:136-137, 418-419
    sha = root.get("sha256") if root is not lc else None
    if isinstance(sha, str):
        h = hashlib.sha256()
        with Path(st_path).open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != sha:
            ctx.err("sidecar.sha256", "the sidecar's sha256 is not this file's: a stale or mismatched sidecar "
                    "(or an interrupted write)", "[contract]")
    bl = lc.get("blocks")
    multi = isinstance(bl, list)
    for k in ("core_start", "core_end", "coda_lora_layers", "lora_rank", "lora_alpha"):
        if multi and k in ("core_start", "core_end"):
            continue
        if _num(lc, k, None) is None:
            ctx.err("sidecar.required", f"the sidecar has no number `{k}`", "LA:424-428")
    for k in ("core_start", "core_end", "coda_lora_layers", "lora_rank", "t_max", "coda_start"):
        _intish(ctx, lc, k)
    if multi:
        if not bl:
            ctx.err("sidecar.blocks", "the sidecar's `blocks` list is empty", "LA:430")
        for i, e in enumerate(bl):
            if not isinstance(e, dict):
                ctx.err("sidecar.blocks", f"blocks[{i}] is not an object", "LA:433")
                continue
            for k in ("core_start", "core_end", "passes"):
                if _num(e, k, None) is None:
                    ctx.err("sidecar.blocks", f"blocks[{i}] has no number `{k}`", "LA:434-438")
    if any(p.level == "error" and p.code in ("sidecar.required", "sidecar.blocks") for p in ctx.problems):
        return Report(ctx.problems, dict(lc), len(st.shapes))

    # ---- the Config as cfg_from_json reads it (LA:135-191; defaults LH:56-82)
    core_start = int(_num(lc, "core_start", 16))
    core_end = int(_num(lc, "core_end", 32))
    lora_rank = int(_num(lc, "lora_rank", 16))
    lora_alpha = float(_num(lc, "lora_alpha", 32.0))
    coda_layers = int(_num(lc, "coda_lora_layers", 8))
    cd_omega = float(_num(lc, "loop_cd_omega", 0.0))
    t_max = int(_num(lc, "t_max", 0))
    per_pass = lc.get("per_pass_conditioning", True) if isinstance(lc.get("per_pass_conditioning"), bool) else True
    mode = lc.get("mode") if isinstance(lc.get("mode"), str) else "gated_workspace"
    rms_match = lc.get("delta_rms_match") if isinstance(lc.get("delta_rms_match"), bool) else False
    if multi:
        blocks = [Block(f"blocks.{k}.", int(_num(e, "core_start", 0)), int(_num(e, "core_end", 0)),
                        int(_num(e, "passes", 0))) for k, e in enumerate(bl) if isinstance(e, dict)]
        if blocks:
            core_start, core_end = blocks[0].core_start, blocks[-1].core_end
    else:
        blocks = [Block("", core_start, core_end)]
    coda_start = int(_num(lc, "coda_start", blocks[-1].core_end if blocks else core_end))
    cfg = dict(core_start=core_start, core_end=core_end, lora_rank=lora_rank, lora_alpha=lora_alpha,
               coda_layers=coda_layers, coda_start=coda_start, cd_omega=cd_omega, t_max=t_max, per_pass=per_pass,
               mode=mode, v4=rms_match, blocks=[asdict(b) for b in blocks])

    for key, kind in (("per_pass_conditioning", bool), ("mode", str)):     # delta_rms_match: G3 below
        if key in lc and not isinstance(lc[key], kind):
            ctx.err("sidecar.type", f"`{key}` = {lc[key]!r} is not a JSON {kind.__name__}: the loader keeps its default",
                    "LA:152-156")

    # ---- loop_resolve's refusals (LI:124-306)
    if mode != "gated_workspace":
        ctx.err("mode", f"mode {mode!r}: only the gated_workspace loop mode is served", "LI:158")
    if cd_omega != 0.0:
        ctx.err("loop_cd_omega", f"loop_cd_omega = {cd_omega}: LoopCD-Hidden is not implemented", "LI:159")
    if not blocks:
        ctx.err("blocks", "the adapter states no loop block", "LI:160")
        return Report(ctx.problems, cfg, len(st.shapes))

    lay_onepass = bool(layout.one_pass) if layout else False
    if onepass is None:
        onepass = lay_onepass
    T_env = passes if passes is not None else (1 if onepass else (layout.passes if layout else 2))
    if not 1 <= T_env <= MAX_PASSES:
        ctx.err("passes", f"RADIANCE_LOOP_PASSES={T_env}; the passes are 1 to 8", "LI:131-134")
    if T_env == 1 and not onepass:
        ctx.warn("passes.stock", "T=1 without RADIANCE_LOOP_ONEPASS=1 is the stock graph: the adapter is not loaded",
                 "LI:137-146")
    Tk = []
    for b in blocks:
        t = 1 if onepass else (b.passes if multi else T_env)
        if not 1 <= t <= MAX_PASSES:
            ctx.err("passes", f"block {b.prefix or '0'}: passes {t} not 1 to 8", "LI:178")
        Tk.append(t)

    extra = 0
    for k, b in enumerate(blocks):
        if b.core_start < 1 or b.core_end <= b.core_start or b.core_end > geom.n_layers:
            ctx.err("layers", f"core [{b.core_start}, {b.core_end}) does not fit {geom.n_layers} layers", "LI:190-191")
        if k > 0 and b.core_start < blocks[k - 1].core_end:
            ctx.err("layers", "the loop blocks are not in layer order or overlap", "LI:192-193")
        for pl in geom.ple_layer_index:
            if b.core_start <= pl < b.core_end:
                ctx.err("layers.ple", f"PLE layer {pl} inside core [{b.core_start}, {b.core_end})", "LI:194-195")
        extra += (Tk[k] - 1) * b.n
    if coda_layers < 0 or coda_start < blocks[-1].core_end or coda_start + coda_layers > geom.n_layers:
        ctx.err("layers.coda", f"coda [{coda_start}, {coda_start + coda_layers}) does not fit", "LI:198-200")
    if extra > geom.n_layers:
        ctx.err("layers.extra", f"(passes - 1) x core = {extra} > {geom.n_layers}: refused when the model has a "
                "vision tower (Qwen4-35B-A3B does)", "LI:211-216")

    looping = []
    for k, b in enumerate(blocks):
        g = st.shapes.get(b.prefix + "workspace_entry.g_mix_base")
        w = g[0] if g else 0
        if not (Tk[k] == 1 and w == 0) and w != D:
            ctx.err("wide", f"block {k}: the adapter's wide stream ({w}) is not this model's hc x hidden ({D})"
                    + (" (no workspace entry: a LoRA-only adapter serves only with RADIANCE_LOOP_ONEPASS=1, T=1)"
                       if w == 0 else ""), "LI:202-206")
        if Tk[k] > 1:
            looping.append(b)
        elif w and onepass:
            ctx.warn("onepass.entry", f"block {k} runs one-pass: its workspace entry and mixers are not used",
                     "LI:236, LI:959-969")
    if not looping and coda_layers == 0 and not any(st.shapes.get(b.prefix + "core_steps.0.layer." + m[0] + ".lora_a")
                                                     for b in blocks for m in geom.modules(b.core_start)):
        ctx.warn("stock", "every block is one-pass with no LoRA and there is no coda: the stock graph", "LI:240-246")

    # ---- the sidecar guards (sidecar_guards, LA:196-269: G1-G4, G8, G9's flag)
    dm = lc.get("delta_rms_match")
    if not isinstance(dm, bool):
        ctx.err("math.delta_rms_match", ("no" if dm is None else f"non-boolean ({dm!r})") + " `delta_rms_match`: "
                "the Looper refuses unless RADIANCE_LOOP_V4 states the math (G3)", "LA:207-216")
    math_name = "v4" if rms_match else "alesha"
    if expect_math and expect_math != math_name:
        ctx.err("math.expected", f"sidecar math is {math_name}, expected {expect_math}", "[contract]")

    def str_key(k: str):
        """str_key (LA:199-206): loop_config first, then the top level; null counts as absent."""
        return lc[k] if k in lc else root.get(k)

    src = str_key("mixer_source")
    if src is None:
        ctx.warn("math.mixer_source", "no `mixer_source`: cannot confirm core_exit (the Looper accepts an absent "
                 "key)", "LA:221-223 [contract]")
    elif not isinstance(src, str):
        ctx.err("math.mixer_source", f"mixer_source {src!r} is not a string: refused (G1)", "LA:222")
    elif src != "core_exit":
        ctx.err("math.mixer_source", f"mixer_source {src!r}: the Looper implements only core_exit: refused (G1)",
                "LA:223-225")
    shm = str_key("s_hat_mode")
    want_shm = "rms_match" if rms_match else "mul_ref_rms"
    if shm is None:
        ctx.warn("math.s_hat_mode", f"no `s_hat_mode`: the Looper uses {want_shm} under {math_name} math (it "
                 "accepts an absent key)", "LA:227-229 [contract]")
    elif not isinstance(shm, str):
        ctx.err("math.s_hat_mode", f"s_hat_mode {shm!r} is not a string: refused (G2)", "LA:228")
    elif shm != want_shm:
        ctx.err("math.s_hat_mode", f"s_hat_mode {shm!r} does not fit the {math_name} math, which computes "
                f"{want_shm}: refused (G2)", "LA:229-234")
    # G4 (LA:235-257): t_max / T_max (top level, else loop_config) / max_trained_passes agree; null = no cap.
    have, first = None, None
    for name, d in (("t_max", lc), ("T_max", root if "T_max" in root else lc), ("max_trained_passes", lc)):
        if name not in d:
            continue
        v = d[name]
        if v is None:
            val = -1
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            val = int(v)
        else:
            ctx.err("t_max", f"`{name}` = {v!r} is not a number or null: refused (G4)", "LA:249")
            break
        if have is not None and val != have:
            def fmt(x: int) -> str:
                return "null" if x < 0 else str(x)
            ctx.err("t_max", f"`{first}` and `{name}` disagree ({fmt(have)} vs {fmt(val)}): refused (G4)",
                    "LA:250-253")
            break
        if have is None:
            have, first = val, name
    if have is None:
        ctx.warn("t_max", "no t_max / T_max / max_trained_passes: no slot cap is applied", "LA:235-257, LH:76")
    elif "t_max" not in lc and have >= 0:
        t_max = cfg["t_max"] = have                                                          # LA:256
    # G8 (LA:258-265): the sidecar's other ranks, when > 0, are lora_rank.
    for key in ("coda_lora_rank", "router_lora_rank", "coda_router_lora_rank"):
        v = _num(lc, key, None)
        if v is not None and v > 0 and int(v) != lora_rank:
            ctx.err("rank.sidecar", f"`{key}` = {v} differs from lora_rank {lora_rank}; the Looper serves one "
                    "rank: refused (G8)", "LA:260-264")
    for key in ("gate_lora_rank", "coda_gate_lora_rank"):          # upstream's names; the Looper reads neither
        v = _num(lc, key, None)
        if v is not None and v not in (0, lora_rank):
            ctx.err("rank.sidecar", f"`{key}` = {v} != lora_rank {lora_rank}: the Looper requires every LoRA at "
                    "lora_rank", "LI:548, 577, 612-613, 652 [contract]")
    rr = _num(lc, "router_lora_rank", None)
    router_required = rr is not None and rr > 0                                           # G9: LA:266-267, LH:76-79
    cfg["router_required"] = router_required
    ml = lc.get("mixer_layers")
    if isinstance(ml, list) and looping and not multi and sorted(int(x) for x in ml) != list(range(core_start, core_end)):
        ctx.err("mixers.sparse", f"mixer_layers {ml} do not cover the core: run export_looper.py (zero-pads them)",
                "LA:618-625 [contract]")
    _tensor_guards(ctx, st, router_required)
    if per_pass is False:
        has_slot = any(n.endswith(("_pass", "_rem", ".pass_delta", ".rem_delta")) for n in st.shapes)
        (ctx.err if has_slot else ctx.warn)("per_pass", "per_pass_conditioning false: every slot term is ignored",
                                             "LA:515, LA:595")
    if lora_alpha <= 0:
        ctx.warn("lora_alpha", f"lora_alpha {lora_alpha} <= 0: the loader uses scale 1", "LA:512-513")

    # ---- entry and mixers of the looping blocks (LI:761-783, LI:933-953, LI:984-989; LA:565-659)
    R_ent = R_mix = None
    S_seen: Set[int] = set()

    def need(name: str, shape: Tuple[int, ...], code: str, ref: str) -> bool:
        used.add(name)
        got = st.shapes.get(name)
        if got != shape:
            ctx.err(code, f"{name}: {'missing' if got is None else f'shape {list(got)}'}, need {list(shape)}", ref)
            return False
        return True

    def slot_pair(base: str, a: str, b: str, ref: str) -> None:
        used.update((a, b))
        sa, sb = st.shapes.get(a), st.shapes.get(b)
        if sa is None and sb is None:
            ctx.warn("slots.none", f"{base}: no {a.rsplit('.', 1)[-1]}/{b.rsplit('.', 1)[-1]} (no slot terms)", ref)
            return
        if sa is not None and sb is not None and len(sa) == 2 and len(sb) == 2 and sa[1] == sb[1] == D:
            S_seen.update((sa[0], sb[0]))       # else: G6 refused the pair (_tensor_guards)

    for b in looping:
        pf = b.prefix
        we = pf + "workspace_entry."
        ea, ma = st.shapes.get(we + "entry_a"), st.shapes.get(pf + "core_steps.0.mixer.mix_a")
        if not ea or not ma or ea[1] != 2 * D or ma[1] != D:
            ctx.err("entry.missing", "the adapter has no workspace entry or mixers of this width", "LI:767-770")
            used.update(x for x in st.shapes if x.startswith(we) or (x.startswith(pf + "core_steps.") and ".mixer." in x))
            continue
        if R_ent is None:
            R_ent, R_mix = ea[0], ma[0]
        elif (ea[0], ma[0]) != (R_ent, R_mix):
            ctx.err("entry.rank", "every block takes the same entry and mixer ranks", "LI:776-780")
        need(we + "entry_a", (R_ent, 2 * D), "entry.shape", "LA:572-573, LI:935")
        need(we + "entry_b", (D, R_ent), "entry.shape", "LA:572-573, LI:935")
        need(we + "norm_s.weight", (D,), "entry.shape", "LA:571-573, LI:935")
        need(we + "norm_a.weight", (D,), "entry.shape", "LA:571-573, LI:935")
        for g in ("g_state", "g_mix"):
            # slot_vec takes D from dim 0 of the base: a [hc, hidden] base reads hc floats (LA:590-593).
            need(we + g + "_base", (D,), "entry.gate", "LA:588-593, LI:951")
            slot_pair(we + g + "_base", we + g + "_pass", we + g + "_rem", "LA:594-595")
        for i in range(b.n):
            mp = f"{pf}core_steps.{i}.mixer."
            if not st.shapes.get(mp + "mix_a"):
                ctx.err("mixers.missing", f"{mp}*: the Looper needs a mixer in front of every core layer (layer "
                        f"{b.core_start + i}); export_looper.py zero-pads a sparse layout", "LA:618-625, LI:935-939")
                used.update(mp + s for s in ("mix_a", "mix_b", "norm.weight", "gamma", "delta_kappa", "gamma_pass",
                                             "gamma_rem", "dkappa_pass", "dkappa_rem"))
                continue
            need(mp + "mix_a", (R_mix, D), "mixers.shape", "LA:626-634")
            need(mp + "mix_b", (D, R_mix), "mixers.shape", "LA:626-627")
            need(mp + "norm.weight", (D,), "mixers.shape", "LA:624-627")
            for g, gp, gr in (("gamma", "gamma_pass", "gamma_rem"), ("delta_kappa", "dkappa_pass", "dkappa_rem")):
                need(mp + g, (D,), "mixers.gate", "LA:588-593, LI:984-985")
                slot_pair(mp + g, mp + gp, mp + gr, "LA:594-595")
    if len(S_seen) > 1:
        ctx.warn("slots.count", f"slot tensors disagree on S: {sorted(S_seen)} (each clamps on its own)", "LA:495-503")
    if passes and passes > 2 and looping and S_seen and t_max == 0 and max(S_seen) < passes - 1:
        ctx.warn("slots.cap", f"T={passes} reaches slot {passes - 2} > S-1", "LA:495-503")

    # ---- LoRA sites (LI:539-702), every core layer of every block with LoRAs, then the coda
    zero_ab = zero_rt = 0
    router_lost: List[int] = []

    def site_layer(prefix_of, layer: int, core: bool, where: str) -> None:
        nonlocal zero_ab, zero_rt
        shapes = geom.module_shapes(layer)
        got: Dict[str, Optional[Tuple[int, int, int]]] = {}
        for mod, (n_in, n_out) in shapes.items():
            pre = prefix_of(mod)
            used.update(pre + s for s in (".lora_a", ".lora_b", ".pass_delta", ".rem_delta"))
            got[mod] = _lora_shape(st, pre)
            half = (pre + ".lora_a" in st.shapes) != (pre + ".lora_b" in st.shapes)
            if got[mod] is None and (half or pre + ".lora_a" in st.shapes):
                ctx.err("lora.pair", f"{pre}: lora_a {st.shapes.get(pre + '.lora_a')} / lora_b "
                        f"{st.shapes.get(pre + '.lora_b')} are not a [r, in] / [out, r] pair: read as missing", "LA:505-509")
            if got[mod] is not None:
                r, i_, o = got[mod]
                if r != lora_rank:
                    ctx.err("lora.rank", f"{pre}: rank {r} != lora_rank {lora_rank}", "LI:577, 612-613, 652, 663, 671")
                if (i_, o) != (n_in, n_out):
                    ctx.err("lora.shape", f"{pre}: [in {i_}, out {o}], need [in {n_in}, out {n_out}]",
                            "LI:578-581, 614-618, 652, 663-665, 671-672")
                pd, rd = st.shapes.get(pre + ".pass_delta"), st.shapes.get(pre + ".rem_delta")
                if core and per_pass:
                    if pd is None and rd is None:
                        ctx.warn("lora.slots", f"{pre}: no pass_delta/rem_delta (gate 1)", "LA:515-523")
                    elif pd is not None and rd is not None and len(pd) == 2 and len(rd) == 2 and pd[1] == rd[1] == r:
                        S_seen.update((pd[0], rd[0]))       # else: G6 refused the pair (_tensor_guards)
                elif not core and (pd is not None or rd is not None):
                    ctx.warn("lora.coda_slots", f"{pre}: coda pass terms are never read (gate 1)", "LA:515, LI:1005-1012")
        if geom.is_full(layer):
            if any(got[m] is None for m in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")):
                ctx.err("lora.missing", f"{where} (layer {layer}): self_attn q/k/v/o LoRA missing", "LI:570")
        else:
            a, bb = got["linear_attn.in_proj_a"], got["linear_attn.in_proj_b"]
            if a is None and bb is None:
                zero_ab += 1
            for m in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj") + (
                    () if a is None and bb is None else ("linear_attn.in_proj_a", "linear_attn.in_proj_b")):
                if got[m] is None:
                    ctx.err("lora.missing", f"{where} (layer {layer}): {m} LoRA missing", "LI:600-606")
        if got["mlp.gate"] is None:
            if router_required:
                router_lost.append(layer)
            else:
                zero_rt += 1
        if geom.shared_ff <= 0:         # with a shared expert, gate/up come both or neither: G7 (_tensor_guards)
            for m in ("gate_proj", "up_proj", "down_proj"):
                if any(n.startswith(prefix_of("mlp.shared_expert." + m)) for n in st.shapes):
                    ctx.err("lora.shared", f"{where}: a shared-expert LoRA but the model has no shared expert", "LI:654-655")

    for k, b in enumerate(blocks):
        if Tk[k] == 1 and not (onepass and st_has_prefix(st, b.prefix + "core_steps.")):
            continue        # T=1 without one-pass, or a one-pass block with no LoRA: stock (LI:137-146, LI:236)
        for i in range(b.n):
            site_layer(lambda mod, i=i, pf=b.prefix: f"{pf}core_steps.{i}.layer.{mod}", b.core_start + i, True,
                       f"{b.prefix}core_steps.{i}")
    for j in range(coda_layers):
        if coda_start + j < geom.n_layers:
            site_layer(lambda mod, j=j: f"coda.{j}.{mod}", coda_start + j, False, f"coda.{j}")
    if zero_ab:
        ctx.warn("lora.zero_ab", f"{zero_ab} GDN layer-pass(es) have no in_proj_a/b LoRA: zero LoRAs there",
                 "LI:600-604, 1050-1054")
    if zero_rt:
        ctx.warn("lora.zero_router", f"{zero_rt} layer(s) have no router (mlp.gate) LoRA: zero LoRAs there",
                 "LI:641-647, 1050-1054")
    if router_lost:
        ctx.err("router.missing", f"{len(router_lost)} layer site(s) (layers {sorted(set(router_lost))[:6]}) have no "
                "router (mlp.gate) LoRA, and the sidecar's router_lora_rank says one was trained: refused (G9)",
                "LI:641-643")

    # ---- names the Looper never reads (G10: it warns; this refuses)
    unread = sorted(set(st.shapes) - used)
    dfl = [n for n in unread if n.startswith("dflash_bridges.")]
    if dfl:
        ctx.warn("unread.dflash", f"{len(dfl)} dflash_bridges.* tensors are never read", "contract §1")
    other = [n for n in unread if not n.startswith("dflash_bridges.")]
    if other:
        ctx.err("unread", f"{len(other)} tensor(s) the Looper never reads (misnamed or out of layout), e.g. "
                + ", ".join(other[:4]) + " (the Looper only warns, G10)", "LI:1055-1065, LA:453-460, 477-483 [contract]")

    # ---- values
    if check_finite:
        bad = [n for n in st.shapes if not np.isfinite(st.get(n)).all()]
        if bad:
            ctx.err("values.nonfinite", f"{len(bad)} tensor(s) with NaN/Inf, e.g. {bad[:3]}")
    rep = Report(ctx.problems, cfg, len(st.shapes))
    rep.problems += compare_layout(rep, layout)
    return rep


def _layout_from_args(a) -> Optional[Layout]:
    if a.core:
        return Layout("custom", a.core[0], a.core[1], a.coda if a.coda is not None else 8)
    return None


def compare_layout(report: Report, layout: Optional[Layout]) -> List[Problem]:
    if layout is None or not report.config:
        return []
    c = report.config
    out = []
    want = (layout.core_start, layout.core_end, layout.coda_layers)
    got = (c["core_start"], c["core_end"], c["coda_layers"])
    if got != want:
        out.append(Problem("error", "layout", f"core [{got[0]}, {got[1]}) coda {got[2]} != {layout.name}'s "
                           f"[{want[0]}, {want[1]}) coda {want[2]}"))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("adapter")
    ap.add_argument("--base-config", default=None, help="config.json or model folder (default: Qwen4-35B-A3B geometry)")
    ap.add_argument("--core", type=int, nargs=2, metavar=("START", "END"))
    ap.add_argument("--coda", type=int, default=None)
    ap.add_argument("--passes", type=int, default=None, help="RADIANCE_LOOP_PASSES (default 2)")
    ap.add_argument("--onepass", action="store_true", help="RADIANCE_LOOP_ONEPASS=1 (the T=1 control)")
    ap.add_argument("--expect-math", choices=["v4", "alesha"], default=None)
    ap.add_argument("--no-finite", action="store_true", help="skip the NaN/Inf scan")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    geom = Geometry.from_path(a.base_config)
    layout = _layout_from_args(a)
    rep = check(a.adapter, geom, layout=layout, passes=a.passes, onepass=True if a.onepass else None,
                expect_math=a.expect_math, check_finite=not a.no_finite)
    if a.json:
        print(json.dumps({"ok": rep.ok, "looper": LOOPER_REV, "config": rep.config, "n_tensors": rep.n_tensors,
                          "problems": [asdict(p) for p in rep.problems]}, indent=1))
    else:
        for p in rep.problems:
            print(p)
        n_err, n_warn = len(rep.errors), len(rep.problems) - len(rep.errors)
        print(f"{'OK' if rep.ok else 'FAIL'}: {a.adapter}: {rep.n_tensors} tensors, {n_err} error(s), {n_warn} "
              f"warning(s) vs {LOOPER_REV}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
