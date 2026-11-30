# SPDX-License-Identifier: GPL-3.0-or-later
"""Activations that run on the NPU through its lookup-table unit."""
import numpy as np
from _common import err

from rknpu import Device, sigmoid_f32, silu_f32, gelu_npu_f32, exp_f32, softmax_npu_f32

rng = np.random.default_rng(0)
x = rng.uniform(-6, 6, (128, 512)).astype(np.float32)
sig = lambda v: 1 / (1 + np.exp(-v))

with Device() as dev:
    err("sigmoid  (LUT)", sigmoid_f32(dev, x), sig(x))
    err("silu     (LUT + EW mul)", silu_f32(dev, x), x * sig(x))
    err("gelu     (LUT + EW mul)", gelu_npu_f32(dev, x), x * sig(1.702 * x))
    xn = -np.abs(x)
    err("exp      (LUT, x <= 0)", exp_f32(dev, xn), np.exp(xn))
    e = np.exp(x - x.max(-1, keepdims=True))
    err("softmax  (exp on NPU)", softmax_npu_f32(dev, x), e / e.sum(-1, keepdims=True))
