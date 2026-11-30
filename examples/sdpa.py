# SPDX-License-Identifier: GPL-3.0-or-later
"""Causal scaled dot-product attention built from NPU matmuls and NPU exp."""
import numpy as np
from _common import err

from rknpu import Device, sdpa_f32

rng = np.random.default_rng(0)
H, S, D = 8, 128, 64
Q, K, V = (rng.standard_normal((H, S, D), dtype=np.float32) for _ in range(3))

s = Q @ K.transpose(0, 2, 1) / np.sqrt(D)
s = np.where(np.triu(np.ones((S, S), bool), 1), -np.inf, s)
p = np.exp(s - s.max(-1, keepdims=True))
ref = (p / p.sum(-1, keepdims=True)) @ V

with Device() as dev:
    err(f"sdpa causal {H} heads", sdpa_f32(dev, Q, K, V, causal=True), ref)
