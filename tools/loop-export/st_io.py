# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Adam Zhang
# Copyright (c) 2026 Jason Titus
# See LICENSE in this folder.
"""Safetensors read/write for Looper adapters, numpy only, following the Looper loader's own rules.

Reading mirrors Adapter::open in `arch/qwen4exp_fp8/loop/loop_adapter.cpp` (line numbers as of the loader it
was written against):
  :226-229  8-byte LE header length; 0, past the file, or > 2^28 is "not a safetensors file"
  :233-235  the header must be a JSON object
  :241      each entry needs dtype, shape and a 2-element data_offsets ("bad entry")
  :242      a non-F32 tensor is SKIPPED silently (we record it in `skipped` so callers can refuse it)
  :248      hi < lo, hi past the data, (hi - lo) != numel * 4, or lo not 4-aligned is refused
  :252      no F32 tensor at all is refused
Writing matches the Looper's tests/make_random_adapter.py `write_safetensors` byte for byte (header
JSON with compact separators, space-padded to 8 bytes, tensors in the given order, little-endian F32).
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np


class AdapterFormatError(ValueError):
    pass


@dataclass
class StFile:
    path: Path
    shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)      # F32 tensors only
    skipped: Dict[str, str] = field(default_factory=dict)                 # name -> dtype (non-F32)
    metadata: Dict[str, str] = field(default_factory=dict)
    _offsets: Dict[str, Tuple[int, int]] = field(default_factory=dict)
    _data0: int = 0

    def get(self, name: str) -> np.ndarray:
        lo, hi = self._offsets[name]
        arr = np.fromfile(self.path, dtype="<f4", count=(hi - lo) // 4, offset=self._data0 + lo)
        return arr.reshape(self.shapes[name])

    def tensors(self) -> Dict[str, np.ndarray]:
        return {k: self.get(k) for k in self.shapes}


def read_st(path: str | Path) -> StFile:
    p = Path(path)
    size = p.stat().st_size
    if size < 16:
        raise AdapterFormatError(f"{p}: cannot stat or too small")           # adapter.cpp:216
    with p.open("rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        if hlen == 0 or hlen > size - 8 or hlen > (1 << 28):
            raise AdapterFormatError(f"{p}: not a safetensors file (header length)")   # :228-229
        raw = f.read(hlen)
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise AdapterFormatError(f"{p}: the header is not JSON ({e})") from e         # :235
    if not isinstance(header, dict):
        raise AdapterFormatError(f"{p}: the header is not JSON")
    out = StFile(path=p, _data0=8 + hlen)
    data_len = size - 8 - hlen
    for name, ent in header.items():
        if name == "__metadata__":
            out.metadata = dict(ent or {})
            continue
        if not isinstance(ent, dict) or "dtype" not in ent or "shape" not in ent or \
                not isinstance(ent.get("data_offsets"), list) or len(ent["data_offsets"]) != 2:
            raise AdapterFormatError(f"{p}: bad entry {name}")                        # :241
        if ent["dtype"] != "F32":
            out.skipped[name] = str(ent["dtype"])                                      # :242 (silent there)
            continue
        shape = tuple(int(d) for d in ent["shape"])
        n = int(np.prod(shape)) if shape else 1
        lo, hi = (int(x) for x in ent["data_offsets"])
        if hi < lo or hi > data_len or (hi - lo) != n * 4 or (lo & 3):
            raise AdapterFormatError(f"{p}: tensor {name} has offsets that do not match its shape")  # :248
        out.shapes[name] = shape
        out._offsets[name] = (lo, hi)
    if not out.shapes:
        raise AdapterFormatError(f"{p}: no F32 tensors")                               # :252
    return out


def write_st(path: str | Path, tensors: Iterable[Tuple[str, np.ndarray]] | Dict[str, np.ndarray],
             metadata: Dict[str, str] | None = None) -> Path:
    """Every tensor as C-contiguous little-endian F32, in the order given (a dict keeps its order)."""
    items: List[Tuple[str, np.ndarray]] = list(tensors.items()) if isinstance(tensors, dict) else list(tensors)
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    off = 0
    blobs = []
    for name, arr in items:
        a = np.ascontiguousarray(arr, dtype="<f4")
        header[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        blobs.append(a)
        off += a.nbytes
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * ((8 - len(hb) % 8) % 8)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for a in blobs:
            f.write(a.tobytes())
    return p


def sidecar_path(st_path: str | Path) -> Path:
    """`<stem>.json` beside the safetensors file (adapter.cpp:255-258: the last '.' is cut, '.json' added)."""
    s = str(st_path)
    dot = s.rfind(".")
    return Path((s[:dot] if dot >= 0 else s) + ".json")
