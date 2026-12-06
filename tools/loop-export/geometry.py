# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Adam Zhang
# Copyright (c) 2026 Jason Titus
# See LICENSE in this folder.
"""Layer geometry of a Qwen4 (qwen4_exp / qwen4_moe) text model and the shapes of its loop LoRA sites.

The defaults are Qwen4-35B-A3B (Qwen/Qwen4-35B-A3B, config.json):
40 layers of 10 x [GDN, GDN, GDN, QSA], hidden 2048, hc 4, PLE on layer 2. The site table follows
the Looper's arch/qwen4exp_fp8/loop/tests/make_random_adapter.py `modules()`.
`from_hf_config` reads any config so the tiny CPU test model gets the same treatment.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


@dataclass(frozen=True)
class Geometry:
    hidden: int = 2048
    hc: int = 4
    n_layers: int = 40
    full_layers: Tuple[int, ...] = tuple(range(3, 40, 4))   # QSA (indexed/full attention) layers
    q_heads: int = 16
    kv_heads: int = 2
    head_dim: int = 256
    lin_k_heads: int = 16
    lin_v_heads: int = 32
    lin_k_dim: int = 128
    lin_v_dim: int = 128
    n_expert: int = 256
    shared_ff: int = 512           # 0: no shared expert
    ple_layers: Tuple[int, ...] = (2,)   # HF `ple_layer_ids` as written (1-based; see ple_layer_index)
    norm_eps: float = 1e-6
    vocab_size: int = 248320

    @property
    def wide(self) -> int:
        """The wide (hyper-connection) stream: hc x hidden = 8192 on Qwen4-35B."""
        return self.hc * self.hidden

    @property
    def ple_layer_index(self) -> Tuple[int, ...]:
        """The 0-based layer whose input the PLE feeds: id - 1 (Looper qwen4exp_fp8.cpp:863; upstream
        train_fp8_sft.py asserts `pid - 1 < core_start`)."""
        return tuple(i - 1 for i in self.ple_layers)

    def is_full(self, layer: int) -> bool:
        return layer in self.full_layers

    def modules(self, layer: int) -> List[Tuple[str, int, int]]:
        """(HF module path, in, out) of every LoRA target the Looper reads on `layer`."""
        h = self.hidden
        m: List[Tuple[str, int, int]] = []
        if self.is_full(layer):
            m += [("self_attn.q_proj", h, 2 * self.q_heads * self.head_dim),   # [q | gate] per head
                  ("self_attn.k_proj", h, self.kv_heads * self.head_dim),
                  ("self_attn.v_proj", h, self.kv_heads * self.head_dim),
                  ("self_attn.o_proj", self.q_heads * self.head_dim, h)]
        else:
            qk = self.lin_k_heads * self.lin_k_dim
            v = self.lin_v_heads * self.lin_v_dim
            m += [("linear_attn.in_proj_qkv", h, 2 * qk + v),
                  ("linear_attn.in_proj_z", h, v),
                  ("linear_attn.in_proj_a", h, self.lin_v_heads),
                  ("linear_attn.in_proj_b", h, self.lin_v_heads),
                  ("linear_attn.out_proj", v, h)]
        m.append(("mlp.gate", h, self.n_expert))
        if self.shared_ff > 0:
            m += [("mlp.shared_expert.gate_proj", h, self.shared_ff),
                  ("mlp.shared_expert.up_proj", h, self.shared_ff),
                  ("mlp.shared_expert.down_proj", self.shared_ff, h)]
        return m

    def module_shapes(self, layer: int) -> dict:
        return {name: (n_in, n_out) for name, n_in, n_out in self.modules(layer)}

    @classmethod
    def from_hf_config(cls, cfg: dict) -> "Geometry":
        t = cfg.get("text_config", cfg)
        n = int(t["num_hidden_layers"])
        types = t.get("layer_types")
        if types:
            full = tuple(i for i, x in enumerate(types) if x != "linear_attention")
        else:
            iv = int(t.get("full_attention_interval", 4))
            full = tuple(i for i in range(n) if (i + 1) % iv == 0)
        head_dim = int(t.get("head_dim") or int(t["hidden_size"]) // int(t["num_attention_heads"]))
        return cls(
            hidden=int(t["hidden_size"]), hc=int(t.get("hc_count", 4)), n_layers=n, full_layers=full,
            q_heads=int(t["num_attention_heads"]), kv_heads=int(t["num_key_value_heads"]), head_dim=head_dim,
            lin_k_heads=int(t["linear_num_key_heads"]), lin_v_heads=int(t["linear_num_value_heads"]),
            lin_k_dim=int(t["linear_key_head_dim"]), lin_v_dim=int(t["linear_value_head_dim"]),
            n_expert=int(t["num_experts"]), shared_ff=int(t.get("shared_expert_intermediate_size") or 0),
            ple_layers=tuple(int(x) for x in (t.get("ple_layer_ids") or ())),
            norm_eps=float(t.get("rms_norm_eps", 1e-6)), vocab_size=int(t.get("vocab_size", 0)),
        )

    @classmethod
    def from_path(cls, path: Optional[str | Path]) -> "Geometry":
        """A config.json (or a model folder holding one); None: the Qwen4-35B-A3B defaults."""
        if path is None:
            return cls()
        p = Path(path)
        if p.is_dir():
            p = p / "config.json"
        return cls.from_hf_config(json.loads(p.read_text(encoding="utf-8")))

    @classmethod
    def from_model(cls, causal_lm) -> "Geometry":
        """Read the geometry off a live HF model (its config), for the tiny test model."""
        return cls.from_hf_config(causal_lm.config.to_dict())


@dataclass(frozen=True)
class Layout:
    """A loop layout: core [core_start, core_end), coda LoRAs on [core_end, core_end + coda_layers)."""
    name: str
    core_start: int
    core_end: int
    coda_layers: int
    passes: int = 2
    one_pass: bool = False          # a separately trained T=1 (one-pass) control

    @property
    def n_core(self) -> int:
        return self.core_end - self.core_start

    @property
    def coda_end(self) -> int:
        return self.core_end + self.coda_layers




__all__ = ["Geometry", "Layout"]
