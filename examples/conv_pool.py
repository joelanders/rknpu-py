# SPDX-License-Identifier: GPL-3.0-or-later
"""Conv2d (+ fused ReLU) and max pooling on the NPU, checked against numpy.

conv2d_f32 does not tile, so the whole feature map has to fit in the
convolution buffer; it has only been tested up to about 30x30x64.
"""
import numpy as np
from _common import err

from rknpu import Device, conv2d_f32, prepare_conv2d_weights_fp16, pool_f32

rng = np.random.default_rng(0)


def conv_ref(x, w, stride, pad, relu):
    H, W, C = x.shape
    kH, kW, _, N = w.shape
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    Ho, Wo = (H + 2 * pad - kH) // stride + 1, (W + 2 * pad - kW) // stride + 1
    out = np.zeros((Ho, Wo, N), np.float32)
    for i in range(kH):
        for j in range(kW):
            patch = xp[i:i + stride * Ho:stride, j:j + stride * Wo:stride, :]
            out += patch @ w[i, j]
    return np.maximum(out, 0) if relu else out


def pool_ref(x, k, s):
    H, W, C = x.shape
    Ho, Wo = (H - k) // s + 1, (W - k) // s + 1
    return np.stack([x[i * s:i * s + k, j * s:j * s + k].max(axis=(0, 1))
                     for i in range(Ho) for j in range(Wo)]).reshape(Ho, Wo, C)


with Device() as dev:
    H, W, C, N = 16, 16, 32, 32
    x = rng.standard_normal((H, W, C), dtype=np.float32)
    w = rng.standard_normal((3, 3, C, N), dtype=np.float32) / np.sqrt(9 * C)
    # weights are passed as [N, C, kH, kW] (ONNX layout)
    wbuf = prepare_conv2d_weights_fp16(dev, w.transpose(3, 2, 0, 1).copy(), C, 3, 3, N)
    y = conv2d_f32(dev, x, H, W, C, wbuf, N, 3, 3, 1, 1, 1, 1, relu=True)
    err("conv2d 3x3 s1 p1 +relu", y, conv_ref(x, w, 1, 1, True))

    p = pool_f32(dev, y, H, W, N, 2, 2, 2, 2, 0, 0, method=1)
    err("maxpool 2x2 s2", p, pool_ref(y, 2, 2))
    dev.free(wbuf)
