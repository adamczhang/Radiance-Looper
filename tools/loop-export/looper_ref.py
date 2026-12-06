# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Adam Zhang
# Copyright (c) 2026 Jason Titus
# See LICENSE in this folder.
"""The Radiance Looper's host folds and loop math in numpy (f32), read off loop_adapter.{h,cpp}.

For checks only: the zero-mixer identity the exporter relies on. Line refs (as of the loader it was written
against): LA = arch/qwen4exp_fp8/loop/loop_adapter.cpp, LH = loop_adapter.h.

Shapes: rows [N, D] with D = hc * hidden; per-stream ops act on each `hidden`-wide quarter of a row.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

EPS = 1e-6


@dataclass
class RefConfig:
    hc: int
    hidden: int
    lora_alpha: float = 32.0
    t_max: int = 0               # 0 / null: no cap (LH:75-77)
    per_pass: bool = True
    v4: bool = True              # delta_rms_match

    @classmethod
    def from_sidecar(cls, lc: dict, hc: int, hidden: int) -> "RefConfig":
        tm = lc.get("t_max")
        return cls(hc=hc, hidden=hidden, lora_alpha=float(lc.get("lora_alpha", 32.0)),
                   t_max=int(tm) if isinstance(tm, (int, float)) and not isinstance(tm, bool) else 0,
                   per_pass=bool(lc.get("per_pass_conditioning", True)), v4=bool(lc.get("delta_rms_match", False)))


def slot_idx(c: RefConfig, T: int, p: int, n_slots: int) -> Tuple[int, int]:
    """LA:317-325."""
    cap = n_slots - 1
    ms = c.t_max - 2 if c.t_max >= 2 else -1
    if 0 <= ms < cap:
        cap = ms
    cap = max(cap, 0)
    clamp = lambda v: int(min(max(v, 0), cap))  # noqa: E731
    return clamp(p - 1), clamp(T - 1 - p)


def fold_lora(t: Dict[str, np.ndarray], prefix: str, c: RefConfig, T: int, p: int
              ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """LA:327-353: (A [r, in], B_eff [out, r]); p <= 0 folds no pass terms (the coda)."""
    a, b = t.get(prefix + ".lora_a"), t.get(prefix + ".lora_b")
    if a is None or b is None or a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]:
        return None
    r = a.shape[0]
    scale = np.float32(c.lora_alpha / r) if (r > 0 and c.lora_alpha > 0) else np.float32(1.0)
    gate = np.ones(r, np.float32)
    if c.per_pass and p > 0:
        pd, rd = t.get(prefix + ".pass_delta"), t.get(prefix + ".rem_delta")
        if pd is not None and rd is not None and pd.shape[1] == r and rd.shape[1] == r:
            pi, ri = slot_idx(c, T, p, pd.shape[0])
            gate = gate + pd[pi] + rd[ri]
    return a.astype(np.float32), (b * (gate * scale)[None, :]).astype(np.float32)


def _slot_vec(t, base, pas, rem, c: RefConfig, T: int, p: int) -> np.ndarray:
    """LA:410-424."""
    out = t[base].astype(np.float32).copy()
    ps, rs = t.get(pas), t.get(rem)
    D = out.shape[0]
    if c.per_pass and ps is not None and rs is not None and ps.shape[1] == D and rs.shape[1] == D:
        pi, ri = slot_idx(c, T, p, ps.shape[0])
        out = out + ps[pi] + rs[ri]
    return out


def entry_gates(t, c: RefConfig, T: int, p: int, pf: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """LA:426-438: gs = tanh(g_state...), gm = g_mix... (tanh under v4)."""
    we = pf + "workspace_entry."
    gs = np.tanh(_slot_vec(t, we + "g_state_base", we + "g_state_pass", we + "g_state_rem", c, T, p))
    gm = _slot_vec(t, we + "g_mix_base", we + "g_mix_pass", we + "g_mix_rem", c, T, p)
    return gs, (np.tanh(gm) if c.v4 else gm)


def mixer_gates(t, i: int, c: RefConfig, T: int, p: int, pf: str = "") -> Tuple[np.ndarray, np.ndarray]:
    """LA:466-481: (g, k1 = 1 + dk), tanh on both under v4."""
    mp = f"{pf}core_steps.{i}.mixer."
    g = _slot_vec(t, mp + "gamma", mp + "gamma_pass", mp + "gamma_rem", c, T, p)
    dk = _slot_vec(t, mp + "delta_kappa", mp + "dkappa_pass", mp + "dkappa_rem", c, T, p)
    if c.v4:
        return np.tanh(g), 1.0 + np.tanh(dk)
    return g, 1.0 + dk


def _streams(x: np.ndarray, c: RefConfig) -> np.ndarray:
    return x.reshape(x.shape[0], c.hc, c.hidden)


def rms(x: np.ndarray, c: RefConfig) -> np.ndarray:
    """Per row and stream: sqrt(mean(v^2) + eps), shaped [N, hc, 1]."""
    s = _streams(x, c).astype(np.float32)
    return np.sqrt(np.mean(s * s, axis=-1, keepdims=True) + np.float32(EPS))


def gn(x: np.ndarray, w: np.ndarray, c: RefConfig) -> np.ndarray:
    """Per-stream RMS norm with a plain gain w [D] (the exported 1 + w)."""
    s = _streams(x, c).astype(np.float32)
    return (s / rms(x, c) * w.reshape(c.hc, c.hidden)).reshape(x.shape[0], -1)


def rms_match(x: np.ndarray, ref: np.ndarray, c: RefConfig) -> np.ndarray:
    """LH:19-22: x * rms(ref) / rms(x), per row and stream."""
    return (_streams(x, c) * (rms(ref, c) / rms(x, c))).reshape(x.shape[0], -1)


def entry(t, anchor: np.ndarray, m: np.ndarray, c: RefConfig, T: int, p: int, pf: str = "") -> np.ndarray:
    """LH:12-23 (alesha) / LH:19-23 (v4). anchor, m: [N, D] f32."""
    we = pf + "workspace_entry."
    gs, gm = entry_gates(t, c, T, p, pf)
    ns, na = gn(m, t[we + "norm_s.weight"], c), gn(anchor, t[we + "norm_a.weight"], c)
    delta = np.concatenate([ns, na], axis=1) @ t[we + "entry_a"].T @ t[we + "entry_b"].T
    if c.v4:
        s_hat = rms_match(ns, anchor, c)
        return anchor + gs * (s_hat - anchor) + gm * rms_match(delta, anchor, c)
    s_hat = (_streams(ns, c) * rms(anchor, c)).reshape(anchor.shape[0], -1)
    return anchor + gs * (s_hat - anchor) + gm * delta


def mixer(t, i: int, x: np.ndarray, m: np.ndarray, c: RefConfig, T: int, p: int, pf: str = "") -> np.ndarray:
    """LH:16 / LH:23: x * k1 + g * d, d = Mb Ma gn(m; w) (RMS-matched to x under v4)."""
    mp = f"{pf}core_steps.{i}.mixer."
    g, k1 = mixer_gates(t, i, c, T, p, pf)
    d = gn(m, t[mp + "norm.weight"], c) @ t[mp + "mix_a"].T @ t[mp + "mix_b"].T
    if c.v4:
        d = rms_match(d, x, c)
    return x * k1 + g * d


def lora_delta(t, prefix: str, x: np.ndarray, c: RefConfig, T: int, p: int) -> Optional[np.ndarray]:
    """y_delta = (x @ A^T) @ B_eff^T in f32 (the Looper rounds A and B_eff to bf16 first: LA:355-385)."""
    f = fold_lora(t, prefix, c, T, p)
    if f is None:
        return None
    A, B = f
    return (x @ A.T) @ B.T


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even to bf16 and back to f32 (rad_f32_to_bf16's rounding)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) & np.uint32(0xFFFF0000)).astype(np.uint32)
    return r.view(np.float32)
